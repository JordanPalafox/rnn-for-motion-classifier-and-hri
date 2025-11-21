#!/usr/bin/env python3
"""
Entrena una red neuronal recurrente (LSTM) para detectar gestos múltiples
usando los tensores de esqueleto extraídos de videos.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm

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


class SkeletonDataset(Dataset):
    """Dataset de tensores de esqueleto para PyTorch"""

    def __init__(self, tensor_files, labels, max_frames=None):
        """
        Args:
            tensor_files: Lista de rutas a archivos .npy
            labels: Lista de labels (índices de clase)
            max_frames: Máximo número de frames (para padding/truncate)
        """
        self.tensor_files = tensor_files
        self.labels = labels
        self.max_frames = max_frames

        # Calcular max_frames automáticamente si no se especifica
        if self.max_frames is None:
            self.max_frames = self._calculate_max_frames()

    def _calculate_max_frames(self):
        """Calcula el número máximo de frames en el dataset"""
        max_f = 0
        for f in self.tensor_files:
            tensor = np.load(f)
            max_f = max(max_f, tensor.shape[0])
        return max_f

    def __len__(self):
        return len(self.tensor_files)

    def __getitem__(self, idx):
        # Cargar tensor [frames, 25, 3]
        tensor = np.load(self.tensor_files[idx])

        # Aplanar joints: [frames, 25, 3] -> [frames, 75]
        tensor_flat = tensor.reshape(tensor.shape[0], -1)

        # Reemplazar NaN con 0 (joints no detectados)
        tensor_flat = np.nan_to_num(tensor_flat, nan=0.0)

        # Padding o truncate a max_frames
        if tensor_flat.shape[0] < self.max_frames:
            # Padding con ceros
            padding = np.zeros((self.max_frames - tensor_flat.shape[0], 75))
            tensor_padded = np.vstack([tensor_flat, padding])
        else:
            # Truncate
            tensor_padded = tensor_flat[:self.max_frames]

        # Convertir a tensor de PyTorch
        x = torch.FloatTensor(tensor_padded)
        y = torch.LongTensor([self.labels[idx]])  # LongTensor para CrossEntropyLoss

        # Calcular máscara de secuencia válida
        valid_length = min(tensor.shape[0], self.max_frames)

        return x, y, valid_length


class GestureDetectorLSTM(nn.Module):
    """Red neuronal recurrente para detectar gestos múltiples"""

    def __init__(self, input_size=75, hidden_size=128, num_layers=2, dropout=0.3, num_classes=11):
        """
        Args:
            input_size: Número de features (25 joints * 3 coords = 75)
            hidden_size: Tamaño de capa oculta LSTM
            num_layers: Número de capas LSTM
            dropout: Dropout rate
            num_classes: Número de clases a predecir
        """
        super(GestureDetectorLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        # Capas LSTM bidireccionales
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # Capa de atención simple
        self.attention = nn.Linear(hidden_size * 2, 1)

        # Capas fully connected
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, num_classes)

        # Activaciones
        self.relu = nn.ReLU()

    def forward(self, x, lengths=None):
        """
        Args:
            x: Input tensor [batch, seq_len, input_size]
            lengths: Longitudes válidas de cada secuencia

        Returns:
            output: Logits de clasificación [batch, num_classes]
        """
        # LSTM
        lstm_out, _ = self.lstm(x)  # [batch, seq_len, hidden_size*2]

        # Atención simple sobre la secuencia
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        # Aplicar atención
        context = torch.sum(attention_weights * lstm_out, dim=1)  # [batch, hidden_size*2]

        # Fully connected layers
        out = self.fc1(context)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)  # [batch, num_classes]

        return out


class GestureDetectorTrainer:
    """Entrenador para el modelo de detección de gestos"""

    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []

    def train_epoch(self, train_loader, optimizer, criterion):
        """Entrena una época"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc='Training')
        for x, y, lengths in pbar:
            x, y = x.to(self.device), y.to(self.device).squeeze()

            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(x, lengths)
            loss = criterion(outputs, y)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Métricas
            total_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == y).sum().item()
            total += y.size(0)

            pbar.set_postfix({'loss': loss.item(), 'acc': correct/total})

        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total

        return avg_loss, accuracy

    def validate(self, val_loader, criterion):
        """Valida el modelo"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for x, y, lengths in val_loader:
                x, y = x.to(self.device), y.to(self.device).squeeze()

                outputs = self.model(x, lengths)
                loss = criterion(outputs, y)

                total_loss += loss.item()
                predictions = torch.argmax(outputs, dim=1)
                correct += (predictions == y).sum().item()
                total += y.size(0)

                all_preds.extend(predictions.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total

        return avg_loss, accuracy, all_preds, all_labels

    def train(self, train_loader, val_loader, epochs=300, lr=0.001, patience=10):
        """
        Entrena el modelo completo

        Args:
            train_loader: DataLoader de entrenamiento
            val_loader: DataLoader de validación
            epochs: Número de épocas
            lr: Learning rate
            patience: Paciencia para early stopping
        """
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=5, factor=0.5
        )

        best_val_loss = float('inf')
        patience_counter = 0

        print(f"\nEntrenando en {self.device}")
        print(f"Épocas: {epochs}, Learning rate: {lr}, Patience: {patience}")
        print("=" * 60)

        for epoch in range(epochs):
            print(f"\nÉpoca {epoch+1}/{epochs}")

            # Entrenar
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)

            # Validar
            val_loss, val_acc, _, _ = self.validate(val_loader, criterion)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            # Scheduler
            scheduler.step(val_loss)

            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Guardar mejor modelo
                torch.save(self.model.state_dict(), 'models/best_gesture_detector.pth')
                print("✓ Mejor modelo guardado")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping después de {epoch+1} épocas")
                    break

        # Cargar mejor modelo
        self.model.load_state_dict(torch.load('models/best_gesture_detector.pth'))
        print("\n✓ Entrenamiento completado")

    def plot_history(self, save_path='models/training_history.png'):
        """Grafica el historial de entrenamiento"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Loss
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Val Loss')
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Loss')
        ax1.set_title('Pérdida durante Entrenamiento')
        ax1.legend()
        ax1.grid(True)

        # Accuracy
        ax2.plot(self.train_accs, label='Train Accuracy')
        ax2.plot(self.val_accs, label='Val Accuracy')
        ax2.set_xlabel('Época')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Precisión durante Entrenamiento')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"✓ Historial guardado en {save_path}")

    def evaluate(self, test_loader, class_names):
        """Evalúa el modelo en el conjunto de test"""
        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc, preds, labels = self.validate(test_loader, criterion)

        print("\n" + "=" * 60)
        print("EVALUACIÓN FINAL")
        print("=" * 60)
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")

        # Classification report
        preds = np.array(preds)
        labels = np.array(labels)

        print("\nClassification Report:")
        print(classification_report(labels, preds, target_names=class_names, zero_division=0))

        print("\nConfusion Matrix:")
        print(confusion_matrix(labels, preds))


def load_dataset(tensors_folder='training-tensors'):
    """
    Carga el dataset de tensores desde training-tensors/

    Args:
        tensors_folder: Carpeta con los tensors

    Returns:
        tensor_files: Lista de rutas a archivos .npy
        labels: Lista de labels (índices de clase)
        class_names: Lista de nombres de clases (solo clases presentes)
    """
    tensors_path = Path(tensors_folder)

    if not tensors_path.exists():
        raise ValueError(f"Carpeta {tensors_folder}/ no encontrada. Ejecuta process_videos.py primero.")

    # Buscar todos los archivos de tensors
    tensor_files = list(tensors_path.glob("*_tensor.npy"))

    if len(tensor_files) == 0:
        raise ValueError(f"No se encontraron tensores en {tensors_folder}/")

    # Primero, identificar qué estados están presentes
    states_found = set()
    file_to_state = {}

    for f in tensor_files:
        file_name = f.name
        state = None
        for s in STATES:
            if file_name.startswith(s + "_"):
                state = s
                break

        if state is None:
            print(f"⚠ Advertencia: No se pudo determinar el estado de {file_name}")
            continue

        states_found.add(state)
        file_to_state[f] = state

    # Crear lista de clases presentes en orden original
    class_names = [s for s in STATES if s in states_found]

    if len(class_names) == 0:
        raise ValueError(f"No se encontraron estados válidos en {tensors_folder}/")

    # Crear mapeo de estado a índice (solo para estados presentes)
    state_to_idx = {state: idx for idx, state in enumerate(class_names)}

    # Extraer labels usando el nuevo mapeo
    labels = []
    class_counts = {state: 0 for state in class_names}
    valid_files = []

    for f in tensor_files:
        if f not in file_to_state:
            continue

        state = file_to_state[f]
        label_idx = state_to_idx[state]
        labels.append(label_idx)
        valid_files.append(f)
        class_counts[state] += 1

    print(f"\nDataset cargado:")
    print(f"Total videos: {len(labels)}")
    print(f"Clases encontradas: {len(class_names)}")
    print("\nDistribución por clase:")
    for state, count in class_counts.items():
        print(f"  {state}: {count} videos")

    return valid_files, labels, class_names


def main():
    """Función principal de entrenamiento"""

    # Crear carpeta de modelos
    Path('models').mkdir(exist_ok=True)

    print("=" * 60)
    print("ENTRENAMIENTO DE DETECTOR DE GESTOS MULTI-CLASE")
    print("=" * 60)

    # Cargar dataset
    print("\n1. Cargando dataset...")
    tensor_files, labels, class_names = load_dataset()

    # Verificar que hay datos
    unique_labels = set(labels)
    if len(unique_labels) < 2:
        print(f"\n⚠ Advertencia: Solo se encontró {len(unique_labels)} clase(s)")
        print("Se necesitan al menos 2 clases para entrenar")
        return

    # Split train/val/test (70/15/15)
    train_files, temp_files, train_labels, temp_labels = train_test_split(
        tensor_files, labels, test_size=0.3, random_state=42, stratify=labels
    )
    val_files, test_files, val_labels, test_labels = train_test_split(
        temp_files, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )

    print(f"\nSplit del dataset:")
    print(f"  Train: {len(train_files)} videos")
    print(f"  Val: {len(val_files)} videos")
    print(f"  Test: {len(test_files)} videos")

    # Crear datasets
    print("\n2. Creando datasets...")
    train_dataset = SkeletonDataset(train_files, train_labels, max_frames=300)
    val_dataset = SkeletonDataset(val_files, val_labels, max_frames=300)
    test_dataset = SkeletonDataset(test_files, test_labels, max_frames=300)

    print(f"Max frames: {train_dataset.max_frames}")

    # Crear dataloaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    # Crear modelo
    print("\n3. Creando modelo...")
    num_classes = len(class_names)
    model = GestureDetectorLSTM(
        input_size=75,       # 25 joints * 3 coords
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        num_classes=num_classes
    )

    # Contar parámetros
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parámetros del modelo: {num_params:,}")
    print(f"Número de clases: {num_classes}")

    # Entrenar
    print("\n4. Entrenando modelo...")
    trainer = GestureDetectorTrainer(model)
    trainer.train(
        train_loader,
        val_loader,
        epochs=300,
        lr=0.001,
        patience=50
    )

    # Evaluar
    print("\n5. Evaluando modelo...")
    trainer.evaluate(test_loader, class_names)

    # Guardar historial
    trainer.plot_history()

    # Guardar configuración del modelo
    config = {
        'input_size': 75,
        'hidden_size': 128,
        'num_layers': 2,
        'dropout': 0.3,
        'max_frames': train_dataset.max_frames,
        'num_params': num_params,
        'num_classes': num_classes,
        'classes': class_names
    }

    with open('models/model_config.json', 'w') as f:
        json.dump(config, f, indent=2)

    print("\n✓ Modelo guardado en models/best_gesture_detector.pth")
    print("✓ Configuración guardada en models/model_config.json")
    print("\nPara usar el modelo, ejecuta: python realtime_gesture_detector.py")


if __name__ == '__main__':
    main()
