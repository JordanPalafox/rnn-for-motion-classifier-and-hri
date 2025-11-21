#!/usr/bin/env python3
"""
Grabador de videos multi-estado para OAK-D Pro
Soporta múltiples clases/estados de gestos
"""
import cv2
import depthai as dai
from datetime import datetime
from pathlib import Path

# Estados disponibles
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

# Mapeo de teclas numéricas a estados
STATE_KEYS = {
    ord('0'): 0,   # no_person
    ord('1'): 1,   # wave
    ord('2'): 2,   # handshake_right
    ord('3'): 3,   # handshake_left
    ord('4'): 4,   # hug
    ord('5'): 5,   # dance
    ord('6'): 6,   # fall
    ord('7'): 7,   # high_five
    ord('8'): 8,   # yes
    ord('9'): 9,   # no
    ord('d'): 10,  # default
}

# Crear carpeta base
base_folder = Path("videos-dataset")
base_folder.mkdir(exist_ok=True)

# Crear subcarpetas para cada estado
for state in STATES:
    (base_folder / state).mkdir(exist_ok=True)

# Estado inicial
current_state_idx = 1  # wave por defecto
recording = False
video_writer = None
frame_count = 0
current_video_path = None

print("=" * 70)
print("GRABADOR DE VIDEOS MULTI-ESTADO - OAK-D Pro")
print("=" * 70)
print("\nESTADOS DISPONIBLES:")
for i, state in enumerate(STATES):
    key = str(i) if i < 10 else 'd'
    print(f"  [{key}] - {state}")
print("\nCONTROLES:")
print("  [0-9, D] - Cambiar estado")
print("  [ESPACIO] - Iniciar/Detener grabación")
print("  [Q] - Salir del programa")
print("\nIniciando cámara...")

# Create device
device = dai.Device()

# Create pipeline
with dai.Pipeline(device) as pipeline:
    # Create Camera node for RGB camera
    cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)

    # Request output at full resolution with 30 FPS
    output = cam.requestOutput(size=(1920, 1080), type=dai.ImgFrame.Type.BGR888p, fps=30)

    # Create output queue
    video_queue = output.createOutputQueue()

    # Start pipeline
    pipeline.start()

    print(f"✓ Cámara lista")
    print(f"✓ Estado actual: {STATES[current_state_idx]}")
    print("\nPresiona ESPACIO para iniciar grabación.")

    try:
        while pipeline.isRunning():
            # Obtener frame
            frame_msg = video_queue.get()
            frame = frame_msg.getCvFrame()

            # Si está grabando, escribir frame
            if recording and video_writer is not None:
                video_writer.write(frame)
                frame_count += 1

            # Crear visualización
            display_frame = frame.copy()
            current_state = STATES[current_state_idx]

            # Panel de información (fondo oscuro)
            panel_height = 180
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (10, 10), (500, panel_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)

            # Estado actual
            cv2.putText(display_frame, f"Estado: {current_state}", (20, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 200, 255), 2)

            # Status de grabación
            status_text = "GRABANDO" if recording else "PAUSADO"
            status_color = (0, 0, 255) if recording else (200, 200, 200)
            cv2.putText(display_frame, status_text, (20, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

            # Contador de frames
            if recording:
                cv2.putText(display_frame, f"Frames: {frame_count}", (20, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                # Punto rojo de grabación
                cv2.circle(display_frame, (460, 40), 15, (0, 0, 255), -1)

            # Instrucciones
            cv2.putText(display_frame, "ESPACIO=Grabar | 0-9/D=Estado | Q=Salir",
                       (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # Mostrar frame
            cv2.imshow("OAK-D Pro - Grabador Multi-Estado", display_frame)

            # Capturar tecla
            key = cv2.waitKey(1) & 0xFF

            # Cambiar estado
            if key in STATE_KEYS:
                new_state_idx = STATE_KEYS[key]
                if not recording:  # Solo cambiar estado si no está grabando
                    current_state_idx = new_state_idx
                    print(f"\n→ Estado cambiado a: {STATES[current_state_idx]}")
                else:
                    print("\n⚠ No se puede cambiar de estado mientras se graba")

            # Presionar ESPACIO para iniciar/detener grabación
            elif key == 32:  # Espacio
                if not recording:
                    # Iniciar grabación
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    state_folder = base_folder / STATES[current_state_idx]
                    current_video_path = state_folder / f"video_{timestamp}.mp4"

                    # Configurar VideoWriter
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    height, width = frame.shape[:2]
                    video_writer = cv2.VideoWriter(
                        str(current_video_path),
                        fourcc,
                        30.0,
                        (width, height)
                    )

                    recording = True
                    frame_count = 0
                    print(f"\n[REC] Grabando [{STATES[current_state_idx]}]: {current_video_path.name}")

                else:
                    # Detener grabación
                    recording = False
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None

                    print(f"[STOP] Video guardado: {current_video_path.name} ({frame_count} frames)")
                    current_video_path = None
                    frame_count = 0

            # Presionar Q para salir
            elif key == ord('q'):
                print("\nSaliendo...")
                break

    except KeyboardInterrupt:
        print("\n\nInterrumpido por usuario (Ctrl+C)")

    finally:
        # Limpiar recursos
        if recording and video_writer is not None:
            print(f"Guardando último video...")
            video_writer.release()
            if current_video_path:
                print(f"Video guardado: {current_video_path.name} ({frame_count} frames)")

        cv2.destroyAllWindows()
        print("\nPrograma terminado.")
        print(f"Videos guardados en: {base_folder.absolute()}")
