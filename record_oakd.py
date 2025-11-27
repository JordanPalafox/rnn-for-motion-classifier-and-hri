#!/usr/bin/env python3
"""
Grabador de videos multi-estado para OAK-D Pro
Soporta múltiples clases/estados de gestos
Versión optimizada: threading completo para 30 FPS
"""
import cv2
import depthai as dai
from datetime import datetime
from pathlib import Path
import threading
from queue import Queue
import time
import mediapipe as mp
from pynput import keyboard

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


# Landmarks de brazos para visualización
ARM_LANDMARKS = [11, 13, 15, 17, 19, 21, 12, 14, 16, 18, 20, 22]
ARM_CONNECTIONS = [
    (11, 13), (13, 15), (12, 14), (14, 16),  # Codos y muñecas
    (15, 17), (15, 19), (15, 21),  # Mano izquierda
    (16, 18), (16, 20), (16, 22),  # Mano derecha
]


class AsyncPoseVisualizer:
    """Visualizador de pose asíncrono - no bloquea el loop principal"""

    def __init__(self, processing_scale=0.3):
        self.processing_scale = processing_scale
        self.running = True

        # MediaPipe Pose - modelo ligero
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Cache de resultados (thread-safe mediante volatile reference)
        self.last_pose_landmarks = None
        self.last_face_landmarks = None

        # Cola para frames a procesar (solo el más reciente)
        self.frame_queue = Queue(maxsize=1)

        # Thread de procesamiento
        self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.process_thread.start()

    def _process_loop(self):
        """Loop de procesamiento en thread separado"""
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=0.1)
                if frame is None:
                    continue

                h, w = frame.shape[:2]
                small_h = int(h * self.processing_scale)
                small_w = int(w * self.processing_scale)
                frame_small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
                image_rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)

                # Procesar pose
                pose_results = self.pose.process(image_rgb)
                self.last_pose_landmarks = pose_results.pose_landmarks if pose_results else None

                # Procesar face
                face_results = self.face_mesh.process(image_rgb)
                self.last_face_landmarks = (
                    face_results.multi_face_landmarks[0]
                    if face_results and face_results.multi_face_landmarks
                    else None
                )

            except Exception:
                continue

    def submit_frame(self, frame):
        """Envía frame para procesamiento (no bloqueante)"""
        # Descartar frame anterior si hay uno pendiente
        try:
            self.frame_queue.get_nowait()
        except Exception:
            pass

        try:
            self.frame_queue.put_nowait(frame.copy())
        except Exception:
            pass

    def draw_on_frame(self, frame):
        """Dibuja pose en el frame usando cache"""
        h, w = frame.shape[:2]

        # Dibujar brazos
        pose_lm = self.last_pose_landmarks
        if pose_lm:
            for start_idx, end_idx in ARM_CONNECTIONS:
                start_lm = pose_lm.landmark[start_idx]
                end_lm = pose_lm.landmark[end_idx]

                if start_lm.visibility > 0.4 and end_lm.visibility > 0.4:
                    start_pt = (int(start_lm.x * w), int(start_lm.y * h))
                    end_pt = (int(end_lm.x * w), int(end_lm.y * h))
                    cv2.line(frame, start_pt, end_pt, (0, 255, 0), 2)

            for mp_idx in ARM_LANDMARKS:
                lm = pose_lm.landmark[mp_idx]
                if lm.visibility > 0.4:
                    pt = (int(lm.x * w), int(lm.y * h))
                    cv2.circle(frame, pt, 5, (0, 255, 255), -1)

        # Dibujar nariz
        face_lm = self.last_face_landmarks
        if face_lm:
            nose = face_lm.landmark[1]
            nose_pt = (int(nose.x * w), int(nose.y * h))
            cv2.circle(frame, nose_pt, 6, (255, 0, 255), -1)

    def close(self):
        """Libera recursos"""
        self.running = False
        self.process_thread.join(timeout=1.0)
        self.pose.close()
        self.face_mesh.close()


class GlobalKeyListener:
    """Listener global de teclas usando pynput - detecta teclas instantáneamente"""

    def __init__(self):
        self.key_queue = Queue()
        self.running = True
        self._listener = None
        self._start_listener()

    def _start_listener(self):
        """Inicia el listener en un thread separado"""
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.daemon = True
        self._listener.start()

    def _on_press(self, key):
        """Callback cuando se presiona una tecla"""
        if not self.running:
            return False  # Detiene el listener
        try:
            # Teclas alfanuméricas
            if hasattr(key, 'char') and key.char:
                self.key_queue.put(ord(key.char))
        except AttributeError:
            pass

        # Tecla espacio
        if key == keyboard.Key.space:
            self.key_queue.put(32)

    def get_key(self):
        """Obtiene la siguiente tecla presionada (no bloqueante)"""
        try:
            return self.key_queue.get_nowait()
        except:
            return None

    def stop(self):
        """Detiene el listener de forma segura"""
        self.running = False
        # No llamar a listener.stop() - dejarlo morir naturalmente como daemon


class FrameRecorder:
    """Clase para manejar la grabación de frames sin pérdida usando threads"""

    def __init__(self):
        self.recording = False
        self.video_writer = None
        self.frame_count = 0
        self.current_video_path = None
        self.current_state_idx = 1  # wave por defecto

        # Cola para frames a grabar
        self.record_queue = Queue()

        # Frame más reciente para visualización
        self.display_frame = None

        # Control de threads
        self.running = True
        self.writer_thread = None
        self.writer_ready = threading.Event()

        # Estadísticas
        self.frames_captured = 0
        self.frames_written = 0
        self.queue_max_size = 0

    def start_writer_thread(self):
        """Inicia el thread de escritura de video"""
        self.writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.writer_thread.start()

    def _writer_loop(self):
        """Loop del thread que escribe frames al video"""
        while self.running:
            try:
                item = self.record_queue.get(timeout=0.1)
                if item is None:
                    continue
                # Señal especial para cerrar el writer
                if isinstance(item, str) and item == "CLOSE":
                    if self.video_writer is not None:
                        self.video_writer.release()
                        self.video_writer = None
                    self.record_queue.task_done()
                    continue
                # Frame normal
                if self.video_writer is not None:
                    self.video_writer.write(item)
                    self.frames_written += 1
                self.record_queue.task_done()
            except Exception:
                continue

    def add_frame(self, frame):
        """Añade un frame para grabación y actualiza el display"""
        self.frames_captured += 1

        # Si está grabando, añadir a la cola
        if self.recording and self.writer_ready.is_set():
            self.record_queue.put(frame)
            self.frame_count += 1
            current_size = self.record_queue.qsize()
            if current_size > self.queue_max_size:
                self.queue_max_size = current_size

        # Actualizar frame de display
        self.display_frame = frame

    def get_display_frame(self):
        """Obtiene el frame más reciente para visualización"""
        frame = self.display_frame
        if frame is not None:
            return frame.copy()
        return None

    def start_recording(self, frame_shape):
        """Inicia la grabación de video"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        state_folder = base_folder / STATES[self.current_state_idx]
        self.current_video_path = state_folder / f"video_{timestamp}.mp4"

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        height, width = frame_shape[:2]
        self.video_writer = cv2.VideoWriter(
            str(self.current_video_path),
            fourcc,
            30.0,
            (width, height)
        )

        self.recording = True
        self.frame_count = 0
        self.frames_written = 0
        self.queue_max_size = 0
        self.writer_ready.set()

        print(f"\n[REC] Grabando [{STATES[self.current_state_idx]}]: {self.current_video_path.name}")

    def stop_recording(self):
        """Detiene la grabación de video"""
        self.recording = False
        self.writer_ready.clear()
        pending = self.record_queue.qsize()
        print(f"  Finalizando escritura... (pendientes: {pending})")

        # Enviar señal para cerrar el writer en su propio thread
        self.record_queue.put("CLOSE")

        # Esperar a que se procesen todos los frames
        timeout = 10.0
        start_time = time.time()
        while not self.record_queue.empty() and (time.time() - start_time) < timeout:
            time.sleep(0.05)

        print(f"[STOP] Video guardado: {self.current_video_path.name}")
        print(f"  Frames capturados: {self.frame_count}")
        print(f"  Frames escritos: {self.frames_written}")
        print(f"  Tamaño máx. cola: {self.queue_max_size}")

        if self.frame_count != self.frames_written:
            print(f"  ⚠ ADVERTENCIA: Se perdieron {self.frame_count - self.frames_written} frames")
        else:
            print(f"  ✓ Todos los frames grabados correctamente")

        self.current_video_path = None
        self.frame_count = 0

    def change_state(self, new_state_idx):
        """Cambia el estado actual"""
        if not self.recording:
            self.current_state_idx = new_state_idx
            print(f"\n→ Estado cambiado a: {STATES[self.current_state_idx]}")
            return True
        else:
            print("\n⚠ No se puede cambiar de estado mientras se graba")
            return False

    def stop(self):
        """Detiene todos los threads"""
        self.running = False
        if self.recording:
            self.stop_recording()
        if self.writer_thread is not None:
            self.writer_thread.join(timeout=2.0)


def main():
    print("=" * 70)
    print("GRABADOR DE VIDEOS MULTI-ESTADO - OAK-D Pro (30 FPS)")
    print("=" * 70)
    print("\nESTADOS DISPONIBLES:")
    for i, state in enumerate(STATES):
        key = str(i) if i < 10 else 'd'
        print(f"  [{key}] - {state}")
    print("\nCONTROLES:")
    print("  [0-9, D] - Cambiar estado")
    print("  [ESPACIO] - Iniciar/Detener grabación")
    print("  [V] - Toggle visualización pose")
    print("  [Q] - Salir del programa")
    print("\nIniciando cámara...")

    recorder = FrameRecorder()
    recorder.start_writer_thread()

    # Listener global de teclas (detecta instantáneamente)
    key_listener = GlobalKeyListener()

    # Visualizador de pose asíncrono
    pose_viz = AsyncPoseVisualizer(processing_scale=0.3)
    show_pose = True

    # Create device
    device = dai.Device()

    # Create pipeline
    with dai.Pipeline(device) as pipeline:
        cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        # Probar con ColorCamera directamente para mejor control de FPS
        output = cam.requestOutput(size=(1280, 720), type=dai.ImgFrame.Type.BGR888i, fps=30)
        video_queue = output.createOutputQueue(maxSize=8, blocking=False)

        pipeline.start()

        # Mostrar info de la cámara
        print(f"✓ Cámara lista (1280x720 @ 30fps solicitado)")
        print(f"✓ Estado actual: {STATES[recorder.current_state_idx]}")
        print("\nPresiona ESPACIO para iniciar grabación.")

        # Variables para FPS
        fps_counter = 0
        fps_start_time = time.time()
        current_fps = 0.0
        last_pose_submit = 0
        pose_interval = 1.0 / 15.0  # Procesar pose a 15 FPS max
        last_display_time = 0
        display_interval = 1.0 / 30.0  # Display a 30 FPS

        try:
            while pipeline.isRunning() and recorder.running:
                # Obtener frame (no bloqueante para máximo rendimiento)
                frame_msg = video_queue.tryGet()
                if frame_msg is None:
                    # Procesar eventos de ventana aunque no haya frame
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    continue

                frame = frame_msg.getCvFrame()
                recorder.add_frame(frame)

                # Calcular FPS
                fps_counter += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    current_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_start_time = time.time()

                current_time = time.time()

                # Enviar frame para procesamiento de pose (a menor frecuencia)
                if show_pose and (current_time - last_pose_submit) >= pose_interval:
                    pose_viz.submit_frame(frame)
                    last_pose_submit = current_time

                # Procesar teclas del listener global (instantáneo)
                key = key_listener.get_key()
                if key is not None:
                    if key in STATE_KEYS:
                        recorder.change_state(STATE_KEYS[key])
                    elif key == 32:  # Espacio
                        if not recorder.recording:
                            recorder.start_recording(frame.shape)
                        else:
                            recorder.stop_recording()
                    elif key == ord('q'):
                        print("\nSaliendo...")
                        break
                    elif key == ord('v'):
                        show_pose = not show_pose
                        print(f"Visualización pose: {'ON' if show_pose else 'OFF'}")

                # Visualización solo a 30 FPS (no bloquear captura)
                if (current_time - last_display_time) < display_interval:
                    continue
                last_display_time = current_time

                # Visualización
                display_frame = frame.copy()
                current_state = STATES[recorder.current_state_idx]

                # Dibujar pose si está activado
                if show_pose:
                    pose_viz.draw_on_frame(display_frame)

                # Panel de info
                cv2.rectangle(display_frame, (10, 10), (420, 130), (30, 30, 30), -1)

                status_text = "REC" if recorder.recording else "STOP"
                status_color = (0, 0, 255) if recorder.recording else (150, 150, 150)
                pose_status = "POSE:ON" if show_pose else "POSE:OFF"
                cv2.putText(display_frame, f"{status_text} | {current_state} | {pose_status}", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

                info_text = f"FPS: {current_fps:.0f}"
                if recorder.recording:
                    info_text += f" | Frames: {recorder.frame_count}"
                cv2.putText(display_frame, info_text, (20, 75),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 255, 150), 1)

                cv2.putText(display_frame, "SPACE=Rec | 0-9=State | V=Pose | Q=Quit",
                           (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

                if recorder.recording:
                    cv2.circle(display_frame, (400, 35), 10, (0, 0, 255), -1)

                cv2.imshow("OAK-D Pro - Grabador Multi-Estado", display_frame)
                cv2.waitKey(1)  # Solo para actualizar ventana

        except KeyboardInterrupt:
            print("\n\nInterrumpido por usuario (Ctrl+C)")

        finally:
            # Cerrar en orden correcto para evitar segfault
            key_listener.stop()  # Marcar para detener primero
            recorder.stop()
            pose_viz.close()
            cv2.destroyAllWindows()
            cv2.waitKey(1)  # Procesar eventos pendientes
            time.sleep(0.2)
            print("\nPrograma terminado.")
            print(f"Videos guardados en: {base_folder.absolute()}")


if __name__ == "__main__":
    main()
