#!/usr/bin/env python3
"""
Procesa videos de todos los estados en videos-dataset/ y extrae tensores de esqueleto
Compatible con el formato del nodo ROS skeleton_detector_3d_node

ESTRUCTURA DEL TENSOR:
- Cabeza: nose_x, nose_y, yaw, pitch, roll (5 valores)
- Brazos: codo, muñeca, index de cada brazo = 6 joints x 3 coords = 18 valores
- Total: 23 features por frame

Tensor format: [frames, 23] = [tiempo, features]
"""

import math
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm


# ============================================================================
# CONFIGURACIÓN DE FEATURES
# ============================================================================

# Multiplicador para amplificar movimientos de cabeza (gestos sí/no)
HEAD_POSE_MULTIPLIER = 1.0

# Landmarks de brazos (MediaPipe Pose indices)
# Solo: codo, muñeca, index de cada brazo
ARM_LANDMARKS = [
    13,  # left_elbow
    14,  # right_elbow
    15,  # left_wrist
    16,  # right_wrist
    19,  # left_index
    20,  # right_index
]

# Nombres de landmarks de brazos
ARM_LANDMARK_NAMES = [
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_index", "right_index"
]

# Número de joints de brazos
NUM_ARM_JOINTS = len(ARM_LANDMARKS)  # 6 joints

# Tamaño total de features por frame
# Cabeza: nose_x, nose_y, yaw, pitch, roll (5) + Brazos (6 joints * 3 coords = 18)
NUM_FEATURES = 5 + (NUM_ARM_JOINTS * 3)  # 5 + 18 = 23

# Para compatibilidad con imports existentes
NUM_JOINTS = NUM_ARM_JOINTS
USED_LANDMARKS = ARM_LANDMARKS
HEAD_MOVEMENT_MULTIPLIER = HEAD_POSE_MULTIPLIER

# Nombres de todas las features
FEATURE_NAMES = ["nose_x", "nose_y", "head_yaw", "head_pitch", "head_roll"] + [
    f"{name}_{coord}" for name in ARM_LANDMARK_NAMES for coord in ["x", "y", "z"]
]

# Landmarks faciales para estimación de pose de cabeza (MediaPipe Face Mesh)
FACE_LANDMARK_INDICES = [1, 9, 57, 130, 287, 359]

# Modelo 3D del rostro para solvePnP
FACE_3D_MODEL = np.array([
    [285, 528, 200],   # Punta de nariz
    [285, 371, 152],   # Mentón
    [197, 574, 128],   # Ojo izquierdo externo
    [173, 425, 108],   # Comisura izquierda
    [360, 574, 128],   # Ojo derecho externo
    [391, 425, 108]    # Comisura derecha
], dtype=np.float64)


class SkeletonExtractor:
    """Extractor de features: Head Pose (yaw, pitch, roll) + Brazos"""

    def __init__(self):
        """Inicializa MediaPipe Pose y Face Mesh"""
        # MediaPipe Pose para brazos
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )

        # MediaPipe Face Mesh para head pose
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )

        # Coeficientes de distorsión (sin distorsión)
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Historial para suavizado de head pose
        self.head_pose_history = []
        self.smoothing_window = 3

    @staticmethod
    def rotation_matrix_to_angles(rotation_matrix):
        """Convierte matriz de rotación a ángulos de Euler (pitch, yaw, roll)"""
        x = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        y = math.atan2(-rotation_matrix[2, 0],
                       math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2))
        z = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        return np.array([x, y, z]) * 180.0 / math.pi

    def estimate_head_pose(self, frame):
        """
        Estima la pose de la cabeza (nose_x, nose_y, yaw, pitch, roll) usando Face Mesh.

        Args:
            frame: Frame BGR

        Returns:
            head_features: [nose_x, nose_y, yaw, pitch, roll] o None si no se detecta
        """
        h, w = frame.shape[:2]
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]

        # Obtener posición de la nariz (landmark 1 = punta de nariz)
        nose = face_landmarks.landmark[1]
        nose_x = nose.x  # Normalizado 0-1
        nose_y = nose.y  # Normalizado 0-1

        # Extraer coordenadas 2D de landmarks faciales para PnP
        face_2d_coords = []
        for idx in FACE_LANDMARK_INDICES:
            lm = face_landmarks.landmark[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            face_2d_coords.append([x, y])

        face_2d_coords = np.array(face_2d_coords, dtype=np.float64)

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
            # Si falla PnP, retornar solo posición de nariz
            return np.array([nose_x, nose_y, np.nan, np.nan, np.nan], dtype=np.float32)

        # Convertir a matriz de rotación y extraer ángulos
        rotation_matrix, _ = cv2.Rodrigues(rotation_vec)
        angles = self.rotation_matrix_to_angles(rotation_matrix)

        # Suavizar ángulos
        self.head_pose_history.append(angles)
        if len(self.head_pose_history) > self.smoothing_window:
            self.head_pose_history.pop(0)

        smoothed = np.mean(self.head_pose_history, axis=0)

        # Aplicar multiplicador para amplificar movimientos
        amplified = smoothed * HEAD_POSE_MULTIPLIER

        # Retornar como [nose_x, nose_y, yaw, pitch, roll]
        return np.array([nose_x, nose_y, amplified[1], amplified[0], amplified[2]], dtype=np.float32)

    def extract_arm_landmarks(self, frame):
        """
        Extrae landmarks de brazos usando Pose.
        Solo: codo, muñeca, index de cada brazo.

        Args:
            frame: Frame BGR

        Returns:
            arm_coords: Array [6, 3] con coordenadas de brazos o None
        """
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            return None

        arm_coords = np.full((NUM_ARM_JOINTS, 3), np.nan, dtype=np.float32)

        for new_idx, mp_idx in enumerate(ARM_LANDMARKS):
            landmark = results.pose_landmarks.landmark[mp_idx]
            if landmark.visibility > 0.4:
                arm_coords[new_idx] = [landmark.x, landmark.y, landmark.z]

        return arm_coords

    def process_video(self, video_path):
        """
        Procesa un video y extrae el tensor de features para cada frame.
        Features: [nose_x, nose_y, yaw, pitch, roll, arm_joints...]

        Args:
            video_path: Ruta al archivo de video

        Returns:
            tensor: numpy array de forma [frames, NUM_FEATURES]
            fps: FPS del video
            success: True si se procesó correctamente
        """
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"Error: No se pudo abrir el video {video_path}")
            return None, None, False

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Lista para almacenar tensores de cada frame
        frame_tensors = []

        # Resetear historial de head pose para este video
        self.head_pose_history = []

        frame_count = 0
        pbar = tqdm(total=total_frames, desc=f"    {video_path.name}", leave=False)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Inicializar tensor para este frame [NUM_FEATURES] con NaN
            frame_tensor = np.full(NUM_FEATURES, np.nan, dtype=np.float32)

            # Extraer head pose (nose_x, nose_y, yaw, pitch, roll)
            head_features = self.estimate_head_pose(frame)
            if head_features is not None:
                frame_tensor[0:5] = head_features  # [nose_x, nose_y, yaw, pitch, roll]

            # Extraer landmarks de brazos
            arm_coords = self.extract_arm_landmarks(frame)
            if arm_coords is not None:
                # Aplanar [6, 3] -> [18]
                frame_tensor[5:] = arm_coords.flatten()

            frame_tensors.append(frame_tensor)
            frame_count += 1
            pbar.update(1)

        pbar.close()
        cap.release()

        # Convertir lista a numpy array [frames, NUM_FEATURES]
        video_tensor = np.stack(frame_tensors, axis=0)

        return video_tensor, fps, True

    def close(self):
        """Liberar recursos de MediaPipe"""
        self.pose.close()
        self.face_mesh.close()


def process_all_videos():
    """
    Procesa todos los videos de todas las clases en videos-dataset/
    y guarda los tensores en training-tensors/
    """
    input_base = Path("videos-dataset")
    output_path = Path("training-tensors")
    output_path.mkdir(exist_ok=True)

    if not input_base.exists():
        print(f"Error: Carpeta {input_base}/ no existe")
        print("Ejecuta record_oakd.py primero para grabar videos")
        return

    # Buscar todas las subcarpetas (estados)
    state_folders = [f for f in input_base.iterdir() if f.is_dir()]

    if len(state_folders) == 0:
        print(f"No se encontraron carpetas de estados en {input_base}/")
        return

    print("=" * 70)
    print("PROCESAMIENTO DE VIDEOS MULTI-ESTADO")
    print("=" * 70)

    extractor = SkeletonExtractor()

    # Metadata global del dataset
    dataset_metadata = {
        "states": {},
        "total_videos": 0,
        "total_frames": 0,
        "tensor_shape_per_frame": [NUM_FEATURES],
        "num_features": NUM_FEATURES,
        "feature_names": FEATURE_NAMES,
        "head_pose_multiplier": HEAD_POSE_MULTIPLIER,
        "num_arm_joints": NUM_ARM_JOINTS,
        "arm_landmark_names": ARM_LANDMARK_NAMES,
        "structure": {
            "head": {"indices": [0, 1, 2, 3, 4], "names": ["nose_x", "nose_y", "yaw", "pitch", "roll"]},
            "arms": {"indices": list(range(5, NUM_FEATURES)), "joints": NUM_ARM_JOINTS}
        }
    }

    total_processed = 0

    # Procesar cada estado
    for state_folder in sorted(state_folders):
        state_name = state_folder.name

        # Buscar todos los archivos de video en este estado
        video_files = list(state_folder.glob("*.mp4")) + list(state_folder.glob("*.avi"))

        if len(video_files) == 0:
            continue

        print(f"\n[{state_name}] Procesando {len(video_files)} videos")

        # Metadata para este estado
        state_metadata = {
            "videos": [],
            "num_videos": 0,
            "total_frames": 0
        }

        for video_file in video_files:
            # Procesar video
            tensor, fps, success = extractor.process_video(video_file)

            if not success or tensor is None:
                print(f"  ✗ Error procesando {video_file.name}")
                continue

            # Guardar tensor con el nombre del estado incluido
            output_file = output_path / f"{state_name}_{video_file.stem}_tensor.npy"
            np.save(output_file, tensor)

            # Guardar metadata del video
            video_metadata = {
                "video_name": video_file.name,
                "tensor_file": output_file.name,
                "state": state_name,
                "num_frames": tensor.shape[0],
                "fps": fps,
                "tensor_shape": list(tensor.shape)
            }

            state_metadata["videos"].append(video_metadata)
            state_metadata["total_frames"] += tensor.shape[0]
            dataset_metadata["total_frames"] += tensor.shape[0]

            print(f"  ✓ {video_file.name} → {output_file.name}")
            total_processed += 1

        # Actualizar metadata del estado
        state_metadata["num_videos"] = len(state_metadata["videos"])
        dataset_metadata["states"][state_name] = state_metadata
        dataset_metadata["total_videos"] += state_metadata["num_videos"]

    extractor.close()

    # Guardar metadata del dataset
    metadata_file = output_path / "dataset_metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(dataset_metadata, f, indent=2)

    print("\n" + "=" * 70)
    print("PROCESAMIENTO COMPLETADO")
    print("=" * 70)
    print(f"Estados procesados: {len(dataset_metadata['states'])}")
    print(f"Videos procesados: {dataset_metadata['total_videos']}")
    print(f"Total frames: {dataset_metadata['total_frames']}")
    print(f"\nTensores guardados en: {output_path.absolute()}/")
    print(f"Metadata guardado en: {metadata_file}")

    # Mostrar resumen por estado
    print("\nResumen por estado:")
    for state_name, state_data in sorted(dataset_metadata["states"].items()):
        print(f"  {state_name}: {state_data['num_videos']} videos, {state_data['total_frames']} frames")

    print(f"\nFormato del tensor: [frames, {NUM_FEATURES}]")
    print(f"  - frames: número de frames del video")
    print(f"  - {NUM_FEATURES} features por frame:")
    print(f"      [0-1]: Posición nariz (nose_x, nose_y) normalizada")
    print(f"      [2-4]: Head pose (yaw, pitch, roll) en grados")
    print(f"      [5-22]: Brazos ({NUM_ARM_JOINTS} joints x 3 coords)")
    print(f"  - Features no detectadas: NaN")
    print(f"  - Multiplicador head pose: {HEAD_POSE_MULTIPLIER}x")


def load_tensor(tensor_file):
    """
    Carga un tensor guardado y muestra información

    Args:
        tensor_file: Ruta al archivo .npy
    """
    tensor = np.load(tensor_file)
    print(f"Tensor shape: {tensor.shape}")
    print(f"Frames: {tensor.shape[0]}")
    print(f"Joints: {tensor.shape[1]}")
    print(f"Coordinates: {tensor.shape[2]}")

    # Estadísticas de detección
    valid_joints = ~np.isnan(tensor[:, :, 0])  # Contar joints válidos por frame
    detection_rate = np.mean(valid_joints, axis=1) * 100

    print(f"\nTasa de detección por frame:")
    print(f"  Media: {np.mean(detection_rate):.1f}%")
    print(f"  Min: {np.min(detection_rate):.1f}%")
    print(f"  Max: {np.max(detection_rate):.1f}%")

    return tensor


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "load":
        # Modo de prueba: cargar un tensor
        if len(sys.argv) < 3:
            print("Uso: python process_videos.py load <archivo.npy>")
        else:
            tensor = load_tensor(sys.argv[2])
    else:
        # Modo normal: procesar videos
        process_all_videos()
