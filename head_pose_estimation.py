#!/usr/bin/env python3
"""
Estimación de pose de cabeza en tiempo real usando OAK-D Pro
Basado en MediaPipe Face Mesh y solvePnP de OpenCV

Detecta la orientación de la cabeza (pitch, yaw, roll) y muestra
la dirección hacia donde mira la persona.

Referencias:
- https://github.com/shenasa-ai/head-pose-estimation
- MediaPipe Face Mesh documentation
"""

import math
import cv2
import depthai as dai
import mediapipe as mp
import numpy as np
from typing import Tuple, Optional


class HeadPoseEstimator:
    """Estimador de pose de cabeza usando MediaPipe Face Mesh y solvePnP"""

    # Índices de landmarks faciales para la estimación de pose
    # Estos puntos corresponden a: nariz, mentón, ojo izquierdo, ojo derecho,
    # comisura izquierda boca, comisura derecha boca
    FACE_LANDMARK_INDICES = [1, 9, 57, 130, 287, 359]

    # Coordenadas 3D del modelo facial en el mundo real (en mm aproximadamente)
    # Representan la geometría típica de un rostro humano
    FACE_3D_MODEL = np.array([
        [285, 528, 200],   # Punta de nariz (índice 1)
        [285, 371, 152],   # Mentón (índice 9)
        [197, 574, 128],   # Ojo izquierdo externo (índice 57)
        [173, 425, 108],   # Comisura izquierda (índice 130)
        [360, 574, 128],   # Ojo derecho externo (índice 287)
        [391, 425, 108]    # Comisura derecha (índice 359)
    ], dtype=np.float64)

    def __init__(self,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        Args:
            min_detection_confidence: Confianza mínima para detección facial
            min_tracking_confidence: Confianza mínima para seguimiento
        """
        # Inicializar MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # Coeficientes de distorsión (asumimos sin distorsión)
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Variables para suavizado de ángulos
        self.angle_history = []
        self.smoothing_window = 5

        print("HeadPoseEstimator inicializado")

    @staticmethod
    def rotation_matrix_to_angles(rotation_matrix: np.ndarray) -> np.ndarray:
        """
        Convierte una matriz de rotación a ángulos de Euler (pitch, yaw, roll).

        Args:
            rotation_matrix: Matriz de rotación 3x3

        Returns:
            Array con ángulos [pitch, yaw, roll] en grados
        """
        # Extraer ángulos de Euler de la matriz de rotación
        # x = pitch (arriba/abajo)
        # y = yaw (izquierda/derecha)
        # z = roll (inclinación lateral)

        x = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        y = math.atan2(-rotation_matrix[2, 0],
                       math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2))
        z = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])

        # Convertir a grados
        return np.array([x, y, z]) * 180.0 / math.pi

    def get_head_direction(self, pitch: float, yaw: float) -> str:
        """
        Determina la dirección hacia donde mira la cabeza.

        Args:
            pitch: Ángulo de pitch (arriba/abajo)
            yaw: Ángulo de yaw (izquierda/derecha)

        Returns:
            String describiendo la dirección
        """
        directions = []

        # Umbral para considerar movimiento significativo
        threshold = 10

        if pitch < -threshold:
            directions.append("Arriba")
        elif pitch > threshold:
            directions.append("Abajo")

        if yaw < -threshold:
            directions.append("Derecha")
        elif yaw > threshold:
            directions.append("Izquierda")

        if not directions:
            return "Frente"

        return " + ".join(directions)

    def smooth_angles(self, angles: np.ndarray) -> np.ndarray:
        """
        Aplica suavizado a los ángulos para reducir ruido.

        Args:
            angles: Ángulos actuales [pitch, yaw, roll]

        Returns:
            Ángulos suavizados
        """
        self.angle_history.append(angles)

        if len(self.angle_history) > self.smoothing_window:
            self.angle_history.pop(0)

        # Promedio de los últimos N ángulos
        return np.mean(self.angle_history, axis=0)

    def estimate_pose(self,
                      frame: np.ndarray,
                      draw_landmarks: bool = True,
                      draw_axes: bool = True) -> Tuple[Optional[np.ndarray], np.ndarray, str]:
        """
        Estima la pose de la cabeza en un frame.

        Args:
            frame: Frame BGR de OpenCV
            draw_landmarks: Si dibujar los landmarks faciales
            draw_axes: Si dibujar los ejes de orientación

        Returns:
            Tuple con:
                - angles: Array [pitch, yaw, roll] en grados (None si no se detecta)
                - frame: Frame con visualizaciones
                - direction: String con la dirección de la mirada
        """
        h, w, _ = frame.shape

        # Convertir a RGB para MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)

        if not results.multi_face_landmarks:
            self.angle_history.clear()
            return None, frame, "Sin rostro"

        face_landmarks = results.multi_face_landmarks[0]

        # Extraer coordenadas 2D de los landmarks seleccionados
        face_2d_coords = []
        for idx in self.FACE_LANDMARK_INDICES:
            lm = face_landmarks.landmark[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            face_2d_coords.append([x, y])

        face_2d_coords = np.array(face_2d_coords, dtype=np.float64)

        # Matriz de cámara (aproximación basada en dimensiones de imagen)
        focal_length = w
        cam_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        # Resolver PnP para obtener rotación y traslación
        success, rotation_vec, translation_vec = cv2.solvePnP(
            self.FACE_3D_MODEL,
            face_2d_coords,
            cam_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None, frame, "Error PnP"

        # Convertir vector de rotación a matriz
        rotation_matrix, _ = cv2.Rodrigues(rotation_vec)

        # Obtener ángulos de Euler
        angles = self.rotation_matrix_to_angles(rotation_matrix)

        # Suavizar ángulos
        smoothed_angles = self.smooth_angles(angles)
        pitch, yaw, roll = smoothed_angles

        # Determinar dirección
        direction = self.get_head_direction(pitch, yaw)

        # Dibujar landmarks si está habilitado
        if draw_landmarks:
            self.mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )

            # Dibujar contorno facial
            self.mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
            )

        # Dibujar ejes de orientación si está habilitado
        if draw_axes:
            self._draw_axes(frame, rotation_vec, translation_vec, cam_matrix, face_2d_coords)

        # Marcar los puntos de referencia usados para PnP
        for i, (x, y) in enumerate(face_2d_coords.astype(int)):
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        return smoothed_angles, frame, direction

    def _draw_axes(self,
                   frame: np.ndarray,
                   rotation_vec: np.ndarray,
                   translation_vec: np.ndarray,
                   cam_matrix: np.ndarray,
                   face_2d_coords: np.ndarray):
        """
        Dibuja los ejes de orientación 3D sobre el rostro.

        Args:
            frame: Frame donde dibujar
            rotation_vec: Vector de rotación
            translation_vec: Vector de traslación
            cam_matrix: Matriz de cámara
            face_2d_coords: Coordenadas 2D de los puntos faciales
        """
        # Punto central (nariz)
        nose_2d = face_2d_coords[0].astype(int)

        # Longitud de los ejes
        axis_length = 100

        # Definir puntos de los ejes en 3D (origen + dirección)
        axis_points_3d = np.array([
            [0, 0, 0],              # Origen
            [axis_length, 0, 0],    # Eje X (rojo)
            [0, axis_length, 0],    # Eje Y (verde)
            [0, 0, axis_length]     # Eje Z (azul)
        ], dtype=np.float64)

        # Offset para centrar en la nariz
        axis_points_3d[:, 0] += self.FACE_3D_MODEL[0, 0]
        axis_points_3d[:, 1] += self.FACE_3D_MODEL[0, 1]
        axis_points_3d[:, 2] += self.FACE_3D_MODEL[0, 2]

        # Proyectar puntos 3D a 2D
        axis_points_2d, _ = cv2.projectPoints(
            axis_points_3d,
            rotation_vec,
            translation_vec,
            cam_matrix,
            self.dist_coeffs
        )

        axis_points_2d = axis_points_2d.reshape(-1, 2).astype(int)
        origin = tuple(axis_points_2d[0])

        # Dibujar ejes
        # X - Rojo
        cv2.line(frame, origin, tuple(axis_points_2d[1]), (0, 0, 255), 3)
        # Y - Verde
        cv2.line(frame, origin, tuple(axis_points_2d[2]), (0, 255, 0), 3)
        # Z - Azul (dirección de la mirada)
        cv2.line(frame, origin, tuple(axis_points_2d[3]), (255, 0, 0), 3)

        # También dibujar una línea de dirección más larga
        # Calcular punto en dirección de la mirada
        nose_3d = np.array([[
            self.FACE_3D_MODEL[0, 0],
            self.FACE_3D_MODEL[0, 1],
            self.FACE_3D_MODEL[0, 2] + 500  # Proyectar hacia adelante
        ]], dtype=np.float64)

        nose_end_2d, _ = cv2.projectPoints(
            nose_3d,
            rotation_vec,
            translation_vec,
            cam_matrix,
            self.dist_coeffs
        )

        p1 = nose_2d
        p2 = (int(nose_end_2d[0, 0, 0]), int(nose_end_2d[0, 0, 1]))

        cv2.line(frame, tuple(p1), p2, (255, 255, 0), 2)

    def close(self):
        """Libera recursos"""
        self.face_mesh.close()


def draw_info_panel(frame: np.ndarray,
                    angles: Optional[np.ndarray],
                    direction: str,
                    fps: float):
    """
    Dibuja el panel de información en el frame.

    Args:
        frame: Frame donde dibujar
        angles: Ángulos [pitch, yaw, roll] o None
        direction: Dirección de la mirada
        fps: FPS actual
    """
    h, w = frame.shape[:2]

    # Panel de información
    panel_width = 300
    panel_height = 180
    x_pos = 20
    y_pos = 20

    # Fondo semitransparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (x_pos, y_pos),
                 (x_pos + panel_width, y_pos + panel_height),
                 (50, 50, 50), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Borde
    cv2.rectangle(frame, (x_pos, y_pos),
                 (x_pos + panel_width, y_pos + panel_height),
                 (100, 100, 100), 2)

    # Título
    cv2.putText(frame, "HEAD POSE ESTIMATION", (x_pos + 15, y_pos + 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Línea separadora
    cv2.line(frame, (x_pos + 10, y_pos + 45),
            (x_pos + panel_width - 10, y_pos + 45), (100, 100, 100), 1)

    if angles is not None:
        pitch, yaw, roll = angles

        # Mostrar ángulos
        cv2.putText(frame, f"Pitch: {pitch:+.1f}", (x_pos + 15, y_pos + 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        cv2.putText(frame, f"Yaw:   {yaw:+.1f}", (x_pos + 15, y_pos + 95),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1)
        cv2.putText(frame, f"Roll:  {roll:+.1f}", (x_pos + 15, y_pos + 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1)

        # Dirección
        color = (0, 255, 0) if direction == "Frente" else (0, 255, 255)
        cv2.putText(frame, f"Dir: {direction}", (x_pos + 15, y_pos + 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    else:
        cv2.putText(frame, direction, (x_pos + 15, y_pos + 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 100, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    """Función principal"""
    import argparse
    import time

    parser = argparse.ArgumentParser(description='Head Pose Estimation con OAK-D Pro')
    parser.add_argument('--no-landmarks', action='store_true',
                       help='No dibujar landmarks faciales')
    parser.add_argument('--no-axes', action='store_true',
                       help='No dibujar ejes de orientación')
    parser.add_argument('--resolution', type=str, default='1080p',
                       choices=['720p', '1080p', '4k'],
                       help='Resolución de la cámara')

    args = parser.parse_args()

    # Configurar resolución
    resolutions = {
        '720p': (1280, 720),
        '1080p': (1920, 1080),
        '4k': (3840, 2160)
    }
    width, height = resolutions[args.resolution]

    print("\n" + "=" * 60)
    print("HEAD POSE ESTIMATION - OAK-D Pro")
    print("=" * 60)
    print(f"\nResolución: {width}x{height}")
    print("\nControles:")
    print("  [Q] - Salir")
    print("  [L] - Toggle landmarks")
    print("  [A] - Toggle ejes")
    print("  [S] - Guardar screenshot")
    print("\nIniciando cámara...")

    # Inicializar estimador
    estimator = HeadPoseEstimator()

    # Variables de control
    draw_landmarks = not args.no_landmarks
    draw_axes = not args.no_axes

    # Crear pipeline de DepthAI
    device = dai.Device()

    with dai.Pipeline(device) as pipeline:
        # Crear cámara
        cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)

        # Solicitar output
        output = cam.requestOutput(size=(width, height), type=dai.ImgFrame.Type.BGR888p, fps=30)

        # Crear cola de output
        video_queue = output.createOutputQueue()

        # Iniciar pipeline
        pipeline.start()

        print("Camara iniciada")
        print("\nEstimando pose de cabeza...")

        frame_count = 0
        fps_start_time = time.time()
        fps = 0.0

        try:
            while pipeline.isRunning():
                # Obtener frame
                frame_msg = video_queue.get()
                frame = frame_msg.getCvFrame()

                # Estimar pose
                angles, frame, direction = estimator.estimate_pose(
                    frame,
                    draw_landmarks=draw_landmarks,
                    draw_axes=draw_axes
                )

                # Calcular FPS
                frame_count += 1
                if frame_count % 30 == 0:
                    elapsed = time.time() - fps_start_time
                    fps = 30 / elapsed
                    fps_start_time = time.time()

                # Dibujar panel de información
                draw_info_panel(frame, angles, direction, fps)

                # Instrucciones en pantalla
                cv2.putText(frame, "[Q]Salir [L]Landmarks [A]Ejes [S]Screenshot",
                           (20, frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                # Mostrar frame
                cv2.imshow("Head Pose Estimation - OAK-D Pro", frame)

                # Capturar tecla
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    print("\nSaliendo...")
                    break
                elif key == ord('l'):
                    draw_landmarks = not draw_landmarks
                    print(f"Landmarks: {'ON' if draw_landmarks else 'OFF'}")
                elif key == ord('a'):
                    draw_axes = not draw_axes
                    print(f"Ejes: {'ON' if draw_axes else 'OFF'}")
                elif key == ord('s'):
                    filename = f"screenshot_{frame_count}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"Screenshot guardado: {filename}")

        except KeyboardInterrupt:
            print("\n\nInterrumpido por usuario (Ctrl+C)")

        finally:
            cv2.destroyAllWindows()
            estimator.close()
            print("\nEstimador detenido")


if __name__ == '__main__':
    main()
