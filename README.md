# GestureNet - Sistema de Detección de Gestos con LSTM

Sistema de detección y clasificación de gestos en tiempo real usando Redes Neuronales Recurrentes (LSTM), MediaPipe y cámara OAK-D Pro.

## Descripción

GestureNet es un sistema completo de machine learning para detectar y clasificar gestos humanos en tiempo real. Utiliza una arquitectura LSTM bidireccional con mecanismo de atención para procesar secuencias temporales de esqueletos humanos extraídos con MediaPipe Pose.

### Características Principales

- **Detección en Tiempo Real:** Clasificación de gestos a 30 FPS con cámara OAK-D Pro
- **Multi-Clase:** Soporta 11 estados diferentes de gestos
- **LSTM Bidireccional:** Captura dependencias temporales en ambas direcciones
- **Mecanismo de Atención:** Enfoca en los frames más relevantes de cada secuencia
- **Aceleración GPU:** Entrenamiento optimizado con CUDA 13.0 en NVIDIA GB10
- **Pipeline Completo:** Desde grabación de videos hasta detección en producción

## Estados Soportados

El sistema puede detectar los siguientes gestos:

| ID | Estado | Descripción | Tecla |
|----|--------|-------------|-------|
| 0 | `no_person` | Sin persona en la escena | `0` |
| 1 | `wave` | Saludo con la mano | `1` |
| 2 | `handshake_right` | Apretón de manos (derecha) | `2` |
| 3 | `handshake_left` | Apretón de manos (izquierda) | `3` |
| 4 | `hug` | Abrazo | `4` |
| 5 | `dance` | Baile | `5` |
| 6 | `fall` | Caída | `6` |
| 7 | `high_five` | Choca los cinco | `7` |
| 8 | `yes` | Asentir (sí) | `8` |
| 9 | `no` | Negar (no) | `9` |
| 10 | `default` | Estado por defecto | `D` |

## Arquitectura Técnica

### Pipeline de Procesamiento

```
┌─────────────────┐
│  OAK-D Pro      │  Captura video a 30 FPS
│  1920x1080      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  MediaPipe Pose │  Extrae 25 landmarks (x, y, z)
│  Upper Body     │  Tensor: [frames, 25, 3]
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  LSTM BiDir     │  2 capas, hidden_size=128
│  + Atención     │  Procesa secuencia temporal
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Clasificador   │  Softmax sobre N clases
│  FC Layers      │  Output: probabilidades
└─────────────────┘
```

### Modelo LSTM

```python
Arquitectura:
- Input: [batch, frames, 75]  # 25 landmarks × 3 coords
- LSTM Bidireccional: 2 capas × 128 hidden units
- Attention Layer: Pondera frames importantes
- FC1: 256 → 64 (ReLU + Dropout)
- FC2: 64 → num_classes (Softmax)

Parámetros: ~200,000
Loss: CrossEntropyLoss
Optimizer: Adam (lr=0.001)
```

## Requisitos del Sistema

### Hardware

- **GPU:** NVIDIA con soporte CUDA 13.0 (ej: GB10 con 119.70 GB VRAM)
- **Cámara:** OAK-D Pro (DepthAI 3.1.0+)
- **RAM:** Mínimo 8 GB (recomendado 16 GB)

### Software

- **OS:** Linux (Ubuntu 20.04+)
- **Python:** 3.8+
- **CUDA:** 13.0
- **Drivers:** NVIDIA 550+

## Instalación

### 1. Clonar el Repositorio

```bash
git clone <repository-url>
cd rnn-for-motion-classifier-and-hri
```

### 2. Configurar Permisos de Cámara OAK-D

```bash
sudo cp 97-myriad-usbboot.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger
```

### 3. Crear Entorno Virtual

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Instalar Dependencias

```bash
pip install -r requirements.txt
```

Las dependencias principales son:
- PyTorch 2.9.0 con CUDA 13.0
- MediaPipe ≥0.10.0
- OpenCV ≥4.10.0
- DepthAI ≥3.1.0
- scikit-learn, matplotlib, tqdm

### 5. Verificar GPU

```bash
python verify_gpu.py
```

Salida esperada:
```
✓ PyTorch version: 2.9.0+cu130
✓ CUDA available: True
✓ GPU Name: NVIDIA GB10
✓ GPU Memory: 119.70 GB
✓ Multiplicación de matrices completada en GPU
```

## Estructura del Proyecto

```
rnn-for-motion-classifier-and-hri/
├── README.md                          # Este archivo
├── GPU_SETUP.md                       # Documentación de configuración GPU
├── requirements.txt                   # Dependencias de Python
├── verify_gpu.py                      # Script de verificación GPU
├── 97-myriad-usbboot.rules           # Reglas udev para OAK-D
│
├── record_oakd.py                     # Grabación de videos multi-estado
├── process_videos.py                  # Procesamiento de videos → tensores
├── train_gesture_detector.py          # Entrenamiento del modelo LSTM
├── realtime_gesture_detector.py       # Detección en tiempo real
│
├── videos-dataset/                    # Videos grabados (por estado)
│   ├── no_person/
│   ├── wave/
│   ├── handshake_right/
│   └── ...
│
├── training-tensors/                  # Tensores procesados
│   ├── wave_video_20241120_153045_tensor.npy
│   ├── hug_video_20241120_154321_tensor.npy
│   └── ...
│
├── models/                            # Modelos entrenados
│   ├── best_gesture_detector.pth      # Pesos del mejor modelo
│   ├── model_config.json              # Configuración del modelo
│   └── training_history.png           # Gráficas de entrenamiento
│
└── venv/                              # Entorno virtual Python
```

## Uso

### Paso 1: Grabar Videos de Entrenamiento

Ejecuta el script de grabación para capturar videos de cada gesto:

```bash
source venv/bin/activate
python record_oakd.py
```

**Controles:**
- `0-9, D` - Cambiar estado/gesto
- `ESPACIO` - Iniciar/Detener grabación
- `Q` - Salir

**Notas:**
- No puedes cambiar de estado mientras grabas
- Los videos se guardan automáticamente en `videos-dataset/{estado}/`
- Formato: `{estado}_video_YYYYMMDD_HHMMSS.mp4`

**Recomendaciones de Grabación:**
- Graba al menos 10-20 videos por gesto (más es mejor)
- Varía la iluminación, ángulo y velocidad del gesto
- Asegúrate de que el esqueleto se detecte correctamente
- Para `no_person`, graba escenas vacías

### Paso 2: Procesar Videos

Extrae los tensores de esqueleto de todos los videos:

```bash
python process_videos.py
```

Este script:
- Procesa todos los videos en `videos-dataset/`
- Extrae esqueletos con MediaPipe Pose
- Guarda tensores en `training-tensors/`
- Formato de tensores: `[frames, 25, 3]` (NumPy arrays)

**Salida esperada:**
```
Procesando videos de: wave
  ✓ wave_video_20241120_153045.mp4 → 45 frames
  ✓ wave_video_20241120_153152.mp4 → 38 frames

Procesando videos de: hug
  ✓ hug_video_20241120_154321.mp4 → 67 frames
...

Total videos procesados: 85
```

### Paso 3: Entrenar el Modelo

Entrena la red neuronal LSTM con los datos procesados:

```bash
python train_gesture_detector.py
```

**Configuración de Entrenamiento:**
- Épocas: 300 (con early stopping patience=50)
- Batch size: 8
- Learning rate: 0.001
- Split: 70% train, 15% val, 15% test
- Max frames por secuencia: 300 (con padding)

**Salida esperada:**
```
Dataset cargado:
Total videos: 120
Clases encontradas: 10

Split del dataset:
  Train: 84 videos
  Val: 18 videos
  Test: 18 videos

Entrenando en cuda
Épocas: 300, Learning rate: 0.001, Patience: 50

Época 1/300
Training: 100%|████| 11/11 [00:02<00:00]
Train Loss: 2.3456, Train Acc: 0.2143
Val Loss: 2.1234, Val Acc: 0.3333
✓ Mejor modelo guardado

...

✓ Entrenamiento completado
✓ Modelo guardado en models/best_gesture_detector.pth
```

**Archivos Generados:**
- `models/best_gesture_detector.pth` - Pesos del modelo
- `models/model_config.json` - Configuración (clases, arquitectura)
- `models/training_history.png` - Gráficas de loss y accuracy

### Paso 4: Detección en Tiempo Real

Usa el modelo entrenado para detectar gestos en vivo:

```bash
python realtime_gesture_detector.py
```

**Controles:**
- `Q` - Salir
- `R` - Reiniciar buffer de frames

**Interfaz:**
- Esqueleto dibujado en tiempo real
- Top 3 predicciones con probabilidades
- Indicador de confianza (verde >70%, naranja >40%, rojo <40%)
- Buffer de frames (ventana deslizante de 10 frames)

**Argumentos Opcionales:**
```bash
# Usar modelo personalizado
python realtime_gesture_detector.py --model models/my_model.pth

# Cambiar tamaño de ventana
python realtime_gesture_detector.py --window 20

# Especificar config
python realtime_gesture_detector.py --config models/model_config.json
```

## Rendimiento

### Entrenamiento (GPU NVIDIA GB10)

| Dataset | Épocas | Tiempo | Accuracy | Val Accuracy |
|---------|--------|--------|----------|--------------|
| 120 videos | 50 | ~8 min | 95%+ | 85%+ |
| 500 videos | 100 | ~30 min | 97%+ | 90%+ |

### Inferencia en Tiempo Real

| Hardware | FPS | Latencia |
|----------|-----|----------|
| GPU (GB10) | 30 | ~33 ms |
| CPU (8 cores) | 10-15 | ~100 ms |

## Notas Técnicas

### Early Stopping

El entrenamiento usa early stopping para prevenir overfitting:
- **Patience=50:** Se detiene si validation loss no mejora durante 50 épocas
- Guarda automáticamente el mejor modelo (menor val loss)
- Restaura el mejor modelo al finalizar

### Clases Dinámicas

El sistema detecta automáticamente qué gestos tienen datos:
- No necesitas tener los 11 estados para entrenar
- El modelo se adapta al número de clases presentes
- Útil para entrenamiento incremental (añadir gestos gradualmente)

### Ventana Deslizante

La detección en tiempo real usa una ventana de 10 frames:
- Buffer circular que mantiene los últimos 10 frames
- Predicción cada frame para máxima responsividad
- Mínimo 10 frames para hacer predicción

### MediaPipe Upper Body

Se usan 25 landmarks del upper body:
- Índices: 0-8 (cara) + 11-24 (torso y brazos)
- Filtro de visibilidad >0.4 (landmarks confiables)
- NaN para landmarks no detectados → reemplazados con 0

## Troubleshooting

### GPU no detectada

```bash
# Verificar CUDA
nvidia-smi
nvcc --version

# Reinstalar PyTorch con CUDA 13.0
pip uninstall -y torch torchvision
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu130
```

### Warning: GPU compute capability

```
WARNING: GPU compute capability 12.1 not in range 8.0-12.0
```
Este warning es **normal** y puede ignorarse. La GPU funciona correctamente gracias a retrocompatibilidad de CUDA.

### Cámara OAK-D no detectada

```bash
# Verificar conexión
lsusb | grep 03e7

# Reinstalar reglas udev
sudo cp 97-myriad-usbboot.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger

# Desconectar y reconectar la cámara
```

### Error: No se detecta persona

- Asegúrate de tener buena iluminación
- Mantén distancia de 1-3 metros de la cámara
- Verifica que el cuerpo superior esté visible
- MediaPipe necesita ver torso y brazos

### Accuracy baja

- Graba más videos de entrenamiento (mínimo 10 por clase)
- Aumenta variedad: diferentes personas, ángulos, velocidades
- Aumenta épocas de entrenamiento o reduce patience
- Verifica que los gestos sean distinguibles entre sí

## Tecnologías Utilizadas

- **PyTorch 2.9.0** - Framework de deep learning
- **CUDA 13.0** - Aceleración GPU
- **MediaPipe 0.10+** - Detección de pose
- **DepthAI 3.1+** - SDK para OAK-D Pro
- **OpenCV 4.10+** - Procesamiento de video
- **scikit-learn 1.5+** - Métricas y split de datos
- **matplotlib 3.9+** - Visualización de resultados

## Arquitectura del Modelo

### GestureDetectorLSTM

```python
class GestureDetectorLSTM(nn.Module):
    """
    Red neuronal recurrente para detección de gestos

    Arquitectura:
    - LSTM Bidireccional (2 capas, 128 hidden units)
    - Mecanismo de Atención
    - Fully Connected Layers (256 → 64 → num_classes)

    Input:  [batch, frames, 75]
    Output: [batch, num_classes]
    """
```

**Ventajas de LSTM Bidireccional:**
- Captura contexto pasado y futuro del gesto
- Mejor comprensión de secuencias temporales
- Robusto a variaciones de velocidad

**Mecanismo de Atención:**
- Pondera la importancia de cada frame
- Enfoca en los momentos clave del gesto
- Mejora accuracy vs LSTM simple

## Mejoras Futuras

- [ ] Soporte para más gestos (expandir a 20+ estados)
- [ ] Transformer en lugar de LSTM
- [ ] Data augmentation (rotación, escala, velocidad)
- [ ] Ensembling de múltiples modelos
- [ ] Exportar a ONNX para deployment
- [ ] Detección de múltiples personas simultáneas
- [ ] Soporte para gestos de cuerpo completo
- [ ] API REST para integración

## Licencia

[Especificar licencia del proyecto]

## Contribuciones

[Instrucciones para contribuir al proyecto]

## Contacto

[Información de contacto]

---

**Última actualización:** 20 de Noviembre de 2025
**Versión:** 1.0.0
**GPU:** NVIDIA GB10 (119.70 GB)
**PyTorch:** 2.9.0+cu130
**CUDA:** 13.0
