#!/usr/bin/env python3
"""
Detector de gestos en tiempo real usando OAK-D Pro
Soporta clasificación multi-clase de gestos

OPTIMIZADO PARA 30 FPS:
- Threading para paralelizar Face Mesh y Pose
- Resolución reducida para MediaPipe
- Procesamiento asíncrono
- Cache de resultados

ESTRUCTURA DE FEATURES:
- Cabeza: nose_x, nose_y, yaw, pitch, roll (5 valores)
- Brazos: codo, muñeca, index de cada brazo = 6 joints x 3 coords = 18 valores
- Total: 23 features por frame
"""

import math
import cv2
import depthai as dai
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp
from pathlib import Path
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from train_gesture_detector import GestureDetectorLSTM, INPUT_SIZE
from process_videos import (
    NUM_FEATURES, NUM_ARM_JOINTS, ARM_LANDMARKS, HEAD_POSE_MULTIPLIER,
    FACE_LANDMARK_INDICES, FACE_3D_MODEL
)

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
    """Detector de gestos en tiempo real con OAK-D Pro - OPTIMIZADO"""

    def __init__(self, model_path='models/best_gesture_detector.pth',
                 config_path='models/model_config.json',
                 window_size=30,
                 processing_scale=0.5):  # Escala para procesamiento
        """
        Args:
            model_path: Ruta al modelo entrenado
            config_path: Ruta a la configuración
            window_size: Tamaño de ventana deslizante (frames)
            processing_scale: Escala de reducción para MediaPipe (0.5 = mitad resolución)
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

        num_attention_heads = self.config.get('num_attention_heads', 8)
        fc_hidden_sizes = self.config.get('fc_hidden_sizes', [512, 256, 128])

        self.model = GestureDetectorLSTM(
            input_size=self.config['input_size'],
            hidden_size=self.config['hidden_size'],
            num_layers=self.config['num_layers'],
            dropout=self.config['dropout'],
            num_classes=self.num_classes,
            num_attention_heads=num_attention_heads,
            fc_hidden_sizes=fc_hidden_sizes
        )

        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()

        self.device = device
        self.max_frames = self.config['max_frames']
        self.processing_scale = processing_scale

        # MediaPipe Pose - OPTIMIZADO
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,  # Modelo más ligero
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # MediaPipe Face Mesh - OPTIMIZADO
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,  # Desactivar refinamiento
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Coeficientes de distorsión
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Historial para suavizado
        self.head_pose_history = []
        self.smoothing_window = 3

        # Buffer de frames
        self.window_size = window_size
        self.frame_buffer = deque(maxlen=window_size)

        # Estado de detección
        self.current_prediction = "ESPERANDO..."
        self.current_probabilities = np.zeros(self.num_classes)
        self.current_head_pose = None

        # Cache de resultados para threading
        self.last_face_landmarks = None
        self.last_pose_landmarks = None
        self.last_features = None
        self.results_lock = threading.Lock()

        # Thread pool para procesamiento paralelo
        self.executor = ThreadPoolExecutor(max_workers=2)

        # FPS tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0

        print(f"✓ Modelo cargado desde {model_path}")
        print(f"✓ Dispositivo: {device}")
        print(f"✓ Clases: {self.num_classes}")
        print(f"✓ Escala de procesamiento: {processing_scale} ({int(1920*processing_scale)}x{int(1080*processing_scale)})")

    @staticmethod
    def rotation_matrix_to_angles(rotation_matrix):
        """Convierte matriz de rotación a ángulos de Euler"""
        x = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        y = math.atan2(-rotation_matrix[2, 0],
                       math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2))
        z = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        return np.array([x, y, z]) * 180.0 / math.pi

    def _process_pose(self, image_rgb_small):
        """Procesa pose en thread separado"""
        return self.pose.process(image_rgb_small)

    def _process_face(self, image_rgb_small):
        """Procesa face mesh en thread separado"""
        return self.face_mesh.process(image_rgb_small)

    def extract_features_fast(self, frame):
        """
        Extrae features de forma optimizada usando threading.
        """
        h, w = frame.shape[:2]

        # Reducir resolución para MediaPipe
        small_h = int(h * self.processing_scale)
        small_w = int(w * self.processing_scale)
        frame_small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        image_rgb_small = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)

        # Procesar face y pose en paralelo
        face_future = self.executor.submit(self._process_face, image_rgb_small)
        pose_future = self.executor.submit(self._process_pose, image_rgb_small)

        # Esperar resultados
        face_results = face_future.result()
        pose_results = pose_future.result()

        # Inicializar features
        features = np.full(NUM_FEATURES, np.nan, dtype=np.float32)
        face_landmarks = None
        pose_landmarks = None

        # Procesar face landmarks
        if face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0]
            head_features = self._compute_head_features_fast(small_w, small_h, face_landmarks)
            if head_features is not None:
                features[0:5] = head_features
                self.current_head_pose = head_features[2:5] / HEAD_POSE_MULTIPLIER

        # Procesar pose landmarks
        if pose_results.pose_landmarks:
            pose_landmarks = pose_results.pose_landmarks
            arm_coords = np.full((NUM_ARM_JOINTS, 3), np.nan, dtype=np.float32)

            for new_idx, mp_idx in enumerate(ARM_LANDMARKS):
                landmark = pose_landmarks.landmark[mp_idx]
                if landmark.visibility > 0.4:
                    arm_coords[new_idx] = [landmark.x, landmark.y, landmark.z]

            features[5:] = arm_coords.flatten()

        # Guardar cache
        with self.results_lock:
            self.last_face_landmarks = face_landmarks
            self.last_pose_landmarks = pose_landmarks
            self.last_features = features

        if face_landmarks is None and pose_landmarks is None:
            self.head_pose_history.clear()
            self.current_head_pose = None
            return None, None, None

        return features, face_landmarks, pose_landmarks

    def _compute_head_features_fast(self, w, h, face_landmarks):
        """Calcula features de cabeza de forma optimizada."""
        nose = face_landmarks.landmark[1]
        nose_x = nose.x
        nose_y = nose.y

        # Extraer coordenadas 2D
        face_2d_coords = np.array([
            [int(face_landmarks.landmark[idx].x * w),
             int(face_landmarks.landmark[idx].y * h)]
            for idx in FACE_LANDMARK_INDICES
        ], dtype=np.float64)

        # Matriz de cámara
        focal_length = w
        cam_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        # Resolver PnP
        success, rotation_vec, _ = cv2.solvePnP(
            FACE_3D_MODEL,
            face_2d_coords,
            cam_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return np.array([nose_x, nose_y, np.nan, np.nan, np.nan], dtype=np.float32)

        rotation_matrix, _ = cv2.Rodrigues(rotation_vec)
        angles = self.rotation_matrix_to_angles(rotation_matrix)

        # Suavizar
        self.head_pose_history.append(angles)
        if len(self.head_pose_history) > self.smoothing_window:
            self.head_pose_history.pop(0)

        smoothed = np.mean(self.head_pose_history, axis=0)
        amplified = smoothed * HEAD_POSE_MULTIPLIER

        return np.array([nose_x, nose_y, amplified[1], amplified[0], amplified[2]], dtype=np.float32)

    def draw_visualization(self, frame, face_landmarks, pose_landmarks):
        """Dibuja visualización en el frame."""
        h, w = frame.shape[:2]

        # Dibujar brazos
        if pose_landmarks is not None:
            ARM_CONNECTIONS = [
                (11, 13), (13, 15), (12, 14), (14, 16),
                (15, 17), (15, 19), (15, 21),
                (16, 18), (16, 20), (16, 22),
            ]

            for connection in ARM_CONNECTIONS:
                start_idx, end_idx = connection
                start_lm = pose_landmarks.landmark[start_idx]
                end_lm = pose_landmarks.landmark[end_idx]

                if start_lm.visibility > 0.4 and end_lm.visibility > 0.4:
                    start_point = (int(start_lm.x * w), int(start_lm.y * h))
                    end_point = (int(end_lm.x * w), int(end_lm.y * h))
                    cv2.line(frame, start_point, end_point, (0, 255, 0), 2)

            for mp_idx in ARM_LANDMARKS:
                landmark = pose_landmarks.landmark[mp_idx]
                if landmark.visibility > 0.4:
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    cv2.circle(frame, (x, y), 5, (0, 255, 255), -1)

        # Dibujar cara
        if face_landmarks is not None:
            # Puntos PnP
            for idx in FACE_LANDMARK_INDICES:
                lm = face_landmarks.landmark[idx]
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

            # Nariz
            nose = face_landmarks.landmark[1]
            nose_x, nose_y = int(nose.x * w), int(nose.y * h)
            cv2.circle(frame, (nose_x, nose_y), 6, (255, 0, 255), -1)

            # Ejes de head pose
            if self.current_head_pose is not None:
                yaw, pitch, roll = self.current_head_pose
                axis_length = 80

                yaw_rad = np.radians(yaw)
                pitch_rad = np.radians(pitch)

                # Eje Z (azul) - dirección de mirada
                x_end = int(nose_x + axis_length * np.sin(yaw_rad))
                y_end = int(nose_y - axis_length * np.sin(pitch_rad))
                cv2.line(frame, (nose_x, nose_y), (x_end, y_end), (255, 0, 0), 3)

                # Eje X (rojo)
                x_end = int(nose_x + axis_length * np.cos(yaw_rad))
                y_end = int(nose_y)
                cv2.line(frame, (nose_x, nose_y), (x_end, y_end), (0, 0, 255), 2)

                # Eje Y (verde)
                x_end = int(nose_x)
                y_end = int(nose_y - axis_length * np.cos(pitch_rad))
                cv2.line(frame, (nose_x, nose_y), (x_end, y_end), (0, 255, 0), 2)

    def predict_gesture(self):
        """Predice el gesto en el buffer actual."""
        if len(self.frame_buffer) < 10:
            return np.zeros(self.num_classes)

        sequence = list(self.frame_buffer)
        seq_array = np.stack(sequence, axis=0)
        seq_clean = np.nan_to_num(seq_array, nan=0.0)

        if seq_clean.shape[0] < self.max_frames:
            padding = np.zeros((self.max_frames - seq_clean.shape[0], INPUT_SIZE))
            seq_padded = np.vstack([seq_clean, padding])
        else:
            seq_padded = seq_clean[:self.max_frames]

        x = torch.FloatTensor(seq_padded).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(x)
            probabilities = F.softmax(output, dim=1)[0]

        return probabilities.cpu().numpy()

    def draw_status(self, frame):
        """Dibuja el estado de detección."""
        h, w = frame.shape[:2]

        predicted_class_idx = np.argmax(self.current_probabilities)
        predicted_class = self.classes[predicted_class_idx] if self.current_prediction != "ESPERANDO..." else ""
        confidence = self.current_probabilities[predicted_class_idx]

        # Color según confianza
        if "ESPERANDO" in self.current_prediction or "Sin persona" in self.current_prediction:
            bg_color = (80, 80, 80)
        elif confidence > 0.7:
            bg_color = (0, 180, 0)
        elif confidence > 0.4:
            bg_color = (0, 140, 180)
        else:
            bg_color = (0, 0, 180)

        # Panel
        box_width = 320
        box_height = 180
        x_pos = w - box_width - 20
        y_pos = 20

        overlay = frame.copy()
        cv2.rectangle(overlay, (x_pos, y_pos), (x_pos + box_width, y_pos + box_height), bg_color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Texto
        if predicted_class:
            cv2.putText(frame, predicted_class.upper(), (x_pos + 15, y_pos + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, f"Conf: {confidence:.1%}", (x_pos + 15, y_pos + 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Top 3
            top3_indices = np.argsort(self.current_probabilities)[-3:][::-1]
            y_offset = 100
            for i, idx in enumerate(top3_indices):
                text = f"{i+1}. {self.classes[idx]}: {self.current_probabilities[idx]:.0%}"
                cv2.putText(frame, text, (x_pos + 15, y_pos + y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                y_offset += 20
        else:
            cv2.putText(frame, self.current_prediction, (x_pos + 15, y_pos + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Head pose
        if self.current_head_pose is not None:
            yaw, pitch, roll = self.current_head_pose
            cv2.putText(frame, f"Y:{yaw:+.0f} P:{pitch:+.0f} R:{roll:+.0f}",
                       (x_pos + 15, y_pos + 165),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    def run(self):
        """Ejecuta el detector en tiempo real - OPTIMIZADO"""

        print("\n" + "=" * 60)
        print("DETECTOR DE GESTOS - MODO OPTIMIZADO 30 FPS")
        print("=" * 60)
        print("\nControles:")
        print("  [Q] - Salir")
        print("  [R] - Reiniciar buffer")
        print("  [V] - Toggle visualización")
        print("\nIniciando cámara OAK-D Pro...")

        device = dai.Device()
        show_visualization = True

        with dai.Pipeline(device) as pipeline:
            cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
            output = cam.requestOutput(size=(1920, 1080), type=dai.ImgFrame.Type.BGR888p, fps=30)
            video_queue = output.createOutputQueue(maxSize=2, blocking=False)

            pipeline.start()

            print("✓ Cámara iniciada")
            print(f"✓ Escala de procesamiento: {self.processing_scale}")

            frame_count = 0
            self.fps_start_time = time.time()

            try:
                while pipeline.isRunning():
                    # Obtener frame (no bloqueante)
                    frame_msg = video_queue.tryGet()
                    if frame_msg is None:
                        time.sleep(0.001)
                        continue

                    frame = frame_msg.getCvFrame()

                    # Extraer features (optimizado con threading)
                    result = self.extract_features_fast(frame)

                    if result[0] is not None:
                        features, face_landmarks, pose_landmarks = result
                        self.frame_buffer.append(features)

                        if len(self.frame_buffer) >= 10:
                            probabilities = self.predict_gesture()
                            self.current_probabilities = probabilities
                            predicted_idx = np.argmax(probabilities)
                            self.current_prediction = self.classes[predicted_idx]

                        # Dibujar visualización
                        if show_visualization:
                            self.draw_visualization(frame, face_landmarks, pose_landmarks)
                    else:
                        self.current_prediction = "Sin persona"
                        self.current_probabilities = np.zeros(self.num_classes)

                    # Calcular FPS
                    self.fps_counter += 1
                    elapsed = time.time() - self.fps_start_time
                    if elapsed >= 1.0:
                        self.current_fps = self.fps_counter / elapsed
                        self.fps_counter = 0
                        self.fps_start_time = time.time()

                    # Dibujar estado
                    self.draw_status(frame)

                    # Info
                    h = frame.shape[0]
                    viz_status = "VIZ:ON" if show_visualization else "VIZ:OFF"
                    cv2.putText(frame, f"FPS: {self.current_fps:.1f} | {viz_status} | Buffer: {len(self.frame_buffer)}/{self.window_size}",
                               (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    cv2.imshow("Gesture Detector - OAK-D Pro", frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('r'):
                        self.frame_buffer.clear()
                        self.head_pose_history.clear()
                        self.current_head_pose = None
                        self.current_prediction = "ESPERANDO..."
                        print("Buffer reiniciado")
                    elif key == ord('v'):
                        show_visualization = not show_visualization
                        print(f"Visualización: {'ON' if show_visualization else 'OFF'}")

                    frame_count += 1

            except KeyboardInterrupt:
                print("\n\nInterrumpido")

            finally:
                self.executor.shutdown(wait=False)
                cv2.destroyAllWindows()
                self.pose.close()
                self.face_mesh.close()
                print("\n✓ Detector detenido")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Detector de gestos en tiempo real (OPTIMIZADO)')
    parser.add_argument('--model', type=str, default='models/best_gesture_detector.pth')
    parser.add_argument('--config', type=str, default='models/model_config.json')
    parser.add_argument('--window', type=int, default=30)
    parser.add_argument('--scale', type=float, default=0.5,
                       help='Escala de procesamiento (0.5 = mitad resolución, más rápido)')

    args = parser.parse_args()

    detector = RealtimeGestureDetector(
        model_path=args.model,
        config_path=args.config,
        window_size=args.window,
        processing_scale=args.scale
    )

    detector.run()


if __name__ == '__main__':
    main()
