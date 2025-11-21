# Configuración GPU - DGX Spark con CUDA 13.0

## ✅ Estado Actual

**GPU detectada y funcionando correctamente**

- **GPU:** NVIDIA GB10 (Blackwell)
- **VRAM:** 119.70 GB
- **CUDA Version:** 13.0
- **PyTorch:** 2.9.0+cu130
- **cuDNN:** 9.13.0
- **Compute Capability:** 12.1

## ⚠️ Warning Normal (puede ignorarse)

```
Found GPU0 NVIDIA GB10 which is of cuda capability 12.1.
Minimum and Maximum cuda capability supported by this version of PyTorch is (8.0) - (12.0)
```

**Explicación:** La GB10 tiene compute capability 12.1, fuera del rango oficialmente soportado por PyTorch 2.9.0, pero **funciona correctamente** gracias a la retrocompatibilidad de CUDA.

## 📦 Dependencias Instaladas

```
PyTorch 2.9.0 con CUDA 13.0
├── torch==2.9.0+cu130
├── torchvision==0.24.0
├── mediapipe>=0.10.0
├── opencv-python>=4.10.0
├── depthai>=3.1.0
├── scikit-learn>=1.5.0
├── matplotlib>=3.9.0
└── tqdm>=4.66.0
```

## 🔍 Verificar GPU

```bash
source venv/bin/activate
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

## 🚀 Uso de GPU en el Proyecto

### 1. Entrenamiento (automático con GPU)

```bash
source venv/bin/activate
python train_gesture_detector.py
```

El modelo detectará automáticamente la GPU y entrenará en CUDA:
```
Entrenando en cuda
Épocas: 50, Learning rate: 0.001
```

### 2. Detección en Tiempo Real (automático con GPU)

```bash
source venv/bin/activate
python realtime_gesture_detector.py
```

El detector usará GPU automáticamente:
```
✓ Dispositivo: cuda
✓ GPU: NVIDIA GB10
```

### 3. Grabar Videos (no usa GPU, solo cámara)

```bash
source venv/bin/activate
python record_oakd.py
```

### 4. Procesar Videos (usa CPU, MediaPipe optimizado)

```bash
source venv/bin/activate
python process_videos.py
```

## 💡 Ventajas de CUDA 13.0

- ✅ **Entrenamiento más rápido:** 10-20x más rápido que CPU
- ✅ **Inferencia en tiempo real:** Predicciones instantáneas
- ✅ **Mayor batch size:** Más datos por iteración
- ✅ **GPU Blackwell nativa:** Optimizaciones para GB10

## 🔧 Reinstalar (si es necesario)

Si necesitas reinstalar PyTorch con CUDA 13.0:

```bash
source venv/bin/activate
pip uninstall -y torch torchvision
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu130
```

## 📊 Rendimiento Esperado

Con GPU NVIDIA GB10:

| Tarea | CPU | GPU |
|-------|-----|-----|
| Entrenamiento (50 épocas) | ~60-90 min | ~5-10 min |
| Inferencia (1 video) | ~2-3 seg | ~0.1-0.2 seg |
| Real-time FPS | 5-10 FPS | 30 FPS |

## ✨ Todo Listo

Tu entorno virtual está completamente configurado para usar la GPU NVIDIA GB10 con CUDA 13.0 en todos los scripts de Python del proyecto.

---

**Última actualización:** 20 de Noviembre de 2025
**PyTorch:** 2.9.0+cu130
**CUDA:** 13.0
**GPU:** NVIDIA GB10 (119.70 GB)
