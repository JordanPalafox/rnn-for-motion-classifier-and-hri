#!/usr/bin/env python3
"""
Procesa videos de todos los estados en videos-dataset/ y extrae tensores de esqueleto
Compatible con el formato del nodo ROS skeleton_detector_3d_node
Tensor format: [frames, 25, 3] = [tiempo, joints, xyz]
"""

import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm


# MediaPipe landmark names (mismo que en ROS node)
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip"
]


class SkeletonExtractor:
    def __init__(self):
        """Inicializa MediaPipe Pose con la misma configuración que el nodo ROS"""
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils

        # Misma configuración que el nodo ROS
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )

        # Upper body landmarks (excluyendo piernas)
        self.upper_body_landmarks = list(range(0, 9)) + list(range(11, 25))

    def process_video(self, video_path):
        """
        Procesa un video y extrae el tensor de esqueleto para cada frame

        Args:
            video_path: Ruta al archivo de video

        Returns:
            tensor: numpy array de forma [frames, 25, 3]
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

        frame_count = 0
        pbar = tqdm(total=total_frames, desc=f"    {video_path.name}", leave=False)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convertir BGR a RGB para MediaPipe
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Procesar con MediaPipe
            results = self.pose.process(image_rgb)

            # Inicializar tensor para este frame [25, 3] con NaN
            frame_tensor = np.full((25, 3), np.nan, dtype=np.float32)

            if results.pose_landmarks:
                # Extraer posiciones normalizadas para cada landmark
                for idx in self.upper_body_landmarks:
                    landmark = results.pose_landmarks.landmark[idx]

                    # Usar visibility threshold como en el nodo ROS
                    if landmark.visibility > 0.4:
                        # Guardar coordenadas normalizadas (x, y, z)
                        frame_tensor[idx] = [
                            landmark.x,  # Coordenada X normalizada
                            landmark.y,  # Coordenada Y normalizada
                            landmark.z   # Profundidad relativa
                        ]

            frame_tensors.append(frame_tensor)
            frame_count += 1
            pbar.update(1)

        pbar.close()
        cap.release()

        # Convertir lista a numpy array [frames, 25, 3]
        video_tensor = np.stack(frame_tensors, axis=0)

        return video_tensor, fps, True

    def close(self):
        """Liberar recursos de MediaPipe"""
        self.pose.close()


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
        "tensor_shape_per_frame": [25, 3],
        "landmark_names": LANDMARK_NAMES,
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

    print(f"\nFormato del tensor: [frames, 25, 3]")
    print(f"  - frames: número de frames del video")
    print(f"  - 25: joints (landmarks de MediaPipe)")
    print(f"  - 3: coordenadas (x, y, z normalizadas)")
    print(f"  - Joints no detectados: NaN")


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
