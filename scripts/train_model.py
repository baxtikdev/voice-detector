from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


SAMPLE_RATE = 16000
N_MELS = 80
N_FFT = 400
HOP_LENGTH = 160
MAX_DURATION_SEC = 2.0
MAX_FRAMES = int(MAX_DURATION_SEC * SAMPLE_RATE / HOP_LENGTH)


def compute_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Compute mel spectrogram from waveform."""

    audio = waveform.astype(np.float32)
    if audio.max() > 1.0:
        audio = audio / 32768.0

    if sample_rate != SAMPLE_RATE:
        new_length = int(len(audio) * SAMPLE_RATE / sample_rate)
        audio = np.interp(
            np.linspace(0, 1, new_length),
            np.linspace(0, 1, len(audio)),
            audio,
        )

    max_samples = int(MAX_DURATION_SEC * SAMPLE_RATE)
    if len(audio) > max_samples:
        audio = audio[:max_samples]
    elif len(audio) < max_samples:
        audio = np.pad(audio, (0, max_samples - len(audio)))

    num_frames = 1 + (len(audio) - N_FFT) // HOP_LENGTH
    frames = np.zeros((num_frames, N_FFT), dtype=np.float32)

    for i in range(num_frames):
        start = i * HOP_LENGTH
        frames[i] = audio[start:start + N_FFT] * np.hanning(N_FFT)

    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2

    mel_filters = create_mel_filterbank(N_FFT, SAMPLE_RATE, N_MELS)
    mel_spec = np.dot(spectrum, mel_filters.T)

    mel_spec = np.log(np.maximum(mel_spec, 1e-10))

    return mel_spec.T.astype(np.float32)


def create_mel_filterbank(n_fft: int, sample_rate: int, n_mels: int) -> np.ndarray:
    f_min, f_max = 0.0, sample_rate / 2.0

    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = np.array([mel_to_hz(m) for m in mel_points])

    fft_bins = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    filterbank = np.zeros((n_mels, len(fft_bins)), dtype=np.float32)

    for i in range(n_mels):
        left, center, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        rising = (fft_bins - left) / (center - left + 1e-10)
        falling = (right - fft_bins) / (right - center + 1e-10)
        filterbank[i] = np.maximum(0, np.minimum(rising, falling))

    return filterbank


class VoicemailDataset(Dataset):
    def __init__(self, manifest_path: str, augment: bool = False):
        with open(manifest_path, "r") as f:
            self.samples = json.load(f)

        self.augment = augment
        self.label_map = {"human": 0, "voicemail": 1}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        path = sample["path"]
        label = self.label_map[sample["label"]]

        waveform = self._load_audio(path)
        
        if self.augment:
            waveform = self._augment(waveform)
        
        mel_spec = compute_mel_spectrogram(waveform)
        
        if mel_spec.shape[1] < MAX_FRAMES:
            pad_width = MAX_FRAMES - mel_spec.shape[1]
            mel_spec = np.pad(mel_spec, ((0, 0), (0, pad_width)))
        else:
            mel_spec = mel_spec[:, :MAX_FRAMES]

        return torch.from_numpy(mel_spec), label

    def _load_audio(self, path: str) -> np.ndarray:
        try:
            import soundfile as sf
            waveform, sr = sf.read(path)
            if len(waveform.shape) > 1:
                waveform = waveform.mean(axis=1)
            # Resample if needed
            if sr != SAMPLE_RATE:
                new_length = int(len(waveform) * SAMPLE_RATE / sr)
                waveform = np.interp(
                    np.linspace(0, 1, new_length),
                    np.linspace(0, 1, len(waveform)),
                    waveform
                )
            return waveform.astype(np.float32)
        except:
            pass

        try:
            import torchaudio
            waveform, sr = torchaudio.load(path)
            waveform = waveform.mean(dim=0).numpy()  # Convert to mono
            # Resample if needed
            if sr != SAMPLE_RATE:
                new_length = int(len(waveform) * SAMPLE_RATE / sr)
                waveform = np.interp(
                    np.linspace(0, 1, new_length),
                    np.linspace(0, 1, len(waveform)),
                    waveform
                )
            return waveform.astype(np.float32)
        except:
            pass

        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(path)
            audio = audio.set_channels(1).set_frame_rate(SAMPLE_RATE)
            return np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0
        except:
            pass

        logger.warning(f"Failed to load {path}")
        return np.zeros(SAMPLE_RATE, dtype=np.float32)

    def _augment(self, waveform: np.ndarray) -> np.ndarray:
        if np.random.random() > 0.5:
            shift = np.random.randint(-1600, 1600)
            waveform = np.roll(waveform, shift)

        if np.random.random() > 0.7:
            noise = np.random.randn(len(waveform)) * 0.005
            waveform = waveform + noise

        if np.random.random() > 0.5:
            gain = np.random.uniform(0.8, 1.2)
            waveform = waveform * gain

        return waveform


class VoicemailClassifier(nn.Module):
    def __init__(self, n_mels: int = N_MELS, num_classes: int = 2):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)

        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()

            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)

    accuracy = correct / total
    avg_loss = total_loss / len(loader)

    return avg_loss, accuracy


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    device: torch.device,
):
    model.eval()

    dummy_input = torch.randn(1, N_MELS, MAX_FRAMES).to(device)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    logger.info(f"Model exported to: {output_path}")

    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX model verification passed!")
    except Exception as e:
        logger.warning(f"ONNX verification warning: {e}")


def main():
    parser = argparse.ArgumentParser(description="Train human/voicemail classifier")
    parser.add_argument("--data-dir", type=str, required=True, help="Dataset directory")
    parser.add_argument("--output", type=str, default="./models/classifier.onnx", help="Output ONNX path")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", help="Device (cpu/cuda/mps/auto)")

    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    logger.info(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    train_dataset = VoicemailDataset(data_dir / "train.json", augment=True)
    val_dataset = VoicemailDataset(data_dir / "val.json", augment=False)
    test_dataset = VoicemailDataset(data_dir / "test.json", augment=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    model = VoicemailClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        logger.info(
            f"Epoch {epoch+1}/{args.epochs} - "
            f"Train Loss: {train_loss:.4f}, "
            f"Val Loss: {val_loss:.4f}, "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            logger.info(f"New best model! Val Acc: {val_acc:.4f}")

    model.load_state_dict(best_model_state)

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    logger.info(f"Test Accuracy: {test_acc:.4f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_to_onnx(model, str(output_path), device)

    torch.save(model.state_dict(), str(output_path).replace(".onnx", ".pt"))

    logger.info("Training complete!")
    logger.info(f"Best validation accuracy: {best_val_acc:.4f}")
    logger.info(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
