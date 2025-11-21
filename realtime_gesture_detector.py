#!/usr/bin/env python3
"""
Detector de gestos en tiempo real usando OAK-D Pro
Soporta clasificación multi-clase de gestos
"""

import cv2
import depthai as dai
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp
from pathlib import Path
import json
from collections import deque
from train_gesture_detector import GestureDetectorLSTM

# Estados disponibles (debe coincidir con el entrenamiento)
STATES = [
    "no_person",
    "wave",
    "handshake_right",
    "handshake_left",
    "hug",
    "dance",
    "fall",
    "high_five",
    "yes",
    "no",
    "default"
]


class RealtimeGestureDetector:
    """Detector de gestos en tiempo real con OAK-D Pro"""

    def __init__(self, model_path='models/best_gesture_detector.pth',
                 config_path='models/model_config.json',
                 window_size=20):
        """
        Args:
            model_path: Ruta al modelo entrenado
            config_path: Ruta a la configuración
            window_size: Tamaño de ventana deslizante (frames)
        """
        # Verificar que el modelo existe
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Modelo no encontrado: {model_path}\n"
                                  "Entrena el modelo primero: python train_gesture_detector.py")

        # Cargar configuración del modelo
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        # Cargar clases del modelo
        self.classes = self.config.get('classes', STATES)
        self.num_classes = len(self.classes)

        # Crear y cargar modelo
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = GestureDetectorLSTM(
            input_size=self.config['input_size'],
            hidden_size=self.config['hidden_size'],
            num_layers=self.config['num_layers'],
            dropout=self.config['dropout'],
            num_classes=self.num_classes
        )

        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()

        self.device = device
        self.max_frames = self.config['max_frames']

        # MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )

        # Upper body landmarks
        self.upper_body_landmarks = list(range(0, 9)) + list(range(11, 25))

        # Buffer de frames (ventana deslizante)
        self.window_size = window_size
        self.frame_buffer = deque(maxlen=window_size)

        # Estado de detección
        self.current_prediction = "ESPERANDO..."
        self.current_probabilities = np.zeros(self.num_classes)
        self.detection_count = 0

        print(f"✓ Modelo cargado desde {model_path}")
        print(f"✓ Dispositivo: {device}")
        print(f"✓ Clases: {self.num_classes} ({', '.join(self.classes)})")
        print(f"✓ Ventana deslizante: {window_size} frames")

    def extract_skeleton(self, frame):
        """
        Extrae el tensor de esqueleto de un frame

        Args:
            frame: Frame BGR de OpenCV

        Returns:
            tensor: numpy array [25, 3] o None si no se detecta persona
        """
        # Convertir a RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Procesar con MediaPipe
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            return None

        # Extraer landmarks
        tensor = np.full((25, 3), np.nan, dtype=np.float32)

        for idx in self.upper_body_landmarks:
            landmark = results.pose_landmarks.landmark[idx]

            if landmark.visibility > 0.4:
                tensor[idx] = [landmark.x, landmark.y, landmark.z]

        # Dibujar esqueleto en el frame
        self.mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
        )

        return tensor

    def predict_gesture(self):
        """
        Predice el gesto en el buffer actual

        Returns:
            probabilities: Array con probabilidades de cada clase
        """
        if len(self.frame_buffer) < 10:  # Mínimo 10 frames
            return np.zeros(self.num_classes)

        # Convertir buffer a tensor [frames, 25, 3]
        sequence = list(self.frame_buffer)
        seq_array = np.stack(sequence, axis=0)

        # Aplanar: [frames, 75]
        seq_flat = seq_array.reshape(seq_array.shape[0], -1)

        # Reemplazar NaN con 0
        seq_flat = np.nan_to_num(seq_flat, nan=0.0)

        # Padding o truncate
        if seq_flat.shape[0] < self.max_frames:
            padding = np.zeros((self.max_frames - seq_flat.shape[0], 75))
            seq_padded = np.vstack([seq_flat, padding])
        else:
            seq_padded = seq_flat[:self.max_frames]

        # Convertir a tensor de PyTorch [1, max_frames, 75]
        x = torch.FloatTensor(seq_padded).unsqueeze(0).to(self.device)

        # Inferencia
        with torch.no_grad():
            output = self.model(x)
            probabilities = F.softmax(output, dim=1)[0]

        return probabilities.cpu().numpy()

    def draw_status(self, frame):
        """
        Dibuja el estado de detección en la esquina superior derecha

        Args:
            frame: Frame para dibujar
        """
        height, width = frame.shape[:2]

        # Configuración de texto
        status_text = self.current_prediction
        predicted_class_idx = np.argmax(self.current_probabilities)
        predicted_class = self.classes[predicted_class_idx] if self.current_prediction != "ESPERANDO..." else ""
        confidence = self.current_probabilities[predicted_class_idx]

        # Colores según estado
        if "ESPERANDO" in status_text:
            bg_color = (100, 100, 100)  # Gris
            text_color = (255, 255, 255)
        elif "Sin persona" in status_text:
            bg_color = (80, 80, 80)  # Gris oscuro
            text_color = (200, 200, 200)
        else:
            # Color según confianza
            if confidence > 0.7:
                bg_color = (0, 200, 0)  # Verde
            elif confidence > 0.4:
                bg_color = (0, 150, 200)  # Naranja
            else:
                bg_color = (0, 0, 200)  # Rojo
            text_color = (255, 255, 255)

        # Posición (esquina superior derecha)
        box_width = 350
        box_height = 200
        x_pos = width - box_width - 20
        y_pos = 20

        # Fondo semitransparente
        overlay = frame.copy()
        cv2.rectangle(overlay, (x_pos, y_pos), (x_pos + box_width, y_pos + box_height),
                     bg_color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Borde
        cv2.rectangle(frame, (x_pos, y_pos), (x_pos + box_width, y_pos + box_height),
                     bg_color, 3)

        # Texto de estado
        if predicted_class:
            cv2.putText(frame, predicted_class.upper(), (x_pos + 15, y_pos + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, status_text, (x_pos + 15, y_pos + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2, cv2.LINE_AA)

        # Confianza
        if predicted_class:
            cv2.putText(frame, f"Conf: {confidence:.1%}", (x_pos + 15, y_pos + 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA)

        # Top 3 predicciones
        if predicted_class:
            top3_indices = np.argsort(self.current_probabilities)[-3:][::-1]
            y_offset = 105
            for i, idx in enumerate(top3_indices):
                class_name = self.classes[idx]
                prob = self.current_probabilities[idx]
                text = f"{i+1}. {class_name}: {prob:.1%}"
                cv2.putText(frame, text, (x_pos + 15, y_pos + y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_color, 1, cv2.LINE_AA)
                y_offset += 25

        # Indicador de buffer
        buffer_status = f"Buffer: {len(self.frame_buffer)}/{self.window_size}"
        cv2.putText(frame, buffer_status, (x_pos + 15, y_pos + 185),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1, cv2.LINE_AA)

    def run(self):
        """Ejecuta el detector en tiempo real"""

        print("\n" + "=" * 60)
        print("DETECTOR DE GESTOS EN TIEMPO REAL")
        print("=" * 60)
        print("\nControles:")
        print("  [Q] - Salir")
        print("  [R] - Reiniciar buffer")
        print("\nIniciando cámara OAK-D Pro...")

        # Crear pipeline de DepthAI
        device = dai.Device()

        with dai.Pipeline(device) as pipeline:
            # Crear cámara
            cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)

            # Solicitar output
            output = cam.requestOutput(size=(1920, 1080), type=dai.ImgFrame.Type.BGR888p, fps=30)

            # Crear cola de output
            video_queue = output.createOutputQueue()

            # Iniciar pipeline
            pipeline.start()

            print("✓ Cámara iniciada")
            print("\nDetectando gestos...")

            frame_count = 0

            try:
                while pipeline.isRunning():
                    # Obtener frame
                    frame_msg = video_queue.get()
                    frame = frame_msg.getCvFrame()

                    # Extraer esqueleto
                    skeleton = self.extract_skeleton(frame)

                    if skeleton is not None:
                        # Agregar a buffer
                        self.frame_buffer.append(skeleton)

                        # Predecir cada frame para mayor responsividad
                        if len(self.frame_buffer) >= 10:
                            probabilities = self.predict_gesture()
                            self.current_probabilities = probabilities

                            # Actualizar estado
                            predicted_idx = np.argmax(probabilities)
                            predicted_class = self.classes[predicted_idx]
                            self.current_prediction = predicted_class
                    else:
                        # No se detectó persona
                        self.current_prediction = "Sin persona"
                        self.current_probabilities = np.zeros(self.num_classes)

                    # Dibujar estado
                    self.draw_status(frame)

                    # Información adicional
                    height, width = frame.shape[:2]
                    info_text = f"FPS: 30 | Frame: {frame_count}"
                    cv2.putText(frame, info_text, (20, height - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    # Mostrar frame
                    cv2.imshow("Gesture Detector - OAK-D Pro", frame)

                    # Capturar tecla
                    key = cv2.waitKey(1) & 0xFF

                    if key == ord('q'):
                        print("\nSaliendo...")
                        break
                    elif key == ord('r'):
                        # Reiniciar buffer
                        self.frame_buffer.clear()
                        self.current_prediction = "ESPERANDO..."
                        self.current_probabilities = np.zeros(self.num_classes)
                        print("Buffer reiniciado")

                    frame_count += 1

            except KeyboardInterrupt:
                print("\n\nInterrumpido por usuario (Ctrl+C)")

            finally:
                cv2.destroyAllWindows()
                self.pose.close()
                print("\n✓ Detector detenido")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Detector de gestos en tiempo real')
    parser.add_argument('--model', type=str, default='models/best_gesture_detector.pth',
                       help='Ruta al modelo')
    parser.add_argument('--config', type=str, default='models/model_config.json',
                       help='Ruta a configuración')
    parser.add_argument('--window', type=int, default=10,
                       help='Tamaño de ventana deslizante (frames)')

    args = parser.parse_args()

    # Crear y ejecutar detector
    detector = RealtimeGestureDetector(
        model_path=args.model,
        config_path=args.config,
        window_size=args.window
    )

    detector.run()


if __name__ == '__main__':
    main()
