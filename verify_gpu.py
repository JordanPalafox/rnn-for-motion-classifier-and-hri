#!/usr/bin/env python3
"""Verifica la configuración de GPU con CUDA 13.0"""

import torch

print("=" * 60)
print("VERIFICACIÓN DE GPU - CUDA 13.0")
print("=" * 60)

print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"\nGPU 0 Details:")
    print(f"  Name: {torch.cuda.get_device_name(0)}")
    print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"  Compute capability: {torch.cuda.get_device_capability(0)}")

    # Test básico
    print("\nTest de tensor en GPU:")
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()
    z = x @ y
    print(f"  ✓ Multiplicación de matrices completada en GPU")
    print(f"  Tensor shape: {z.shape}")
    print(f"  Tensor device: {z.device}")
else:
    print("\n⚠ CUDA no está disponible")
    print("Verifica que:")
    print("  1. Los drivers NVIDIA estén instalados")
    print("  2. CUDA 13.0 esté disponible en el sistema")

print("\n" + "=" * 60)
