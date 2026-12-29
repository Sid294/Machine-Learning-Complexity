from pathlib import Path
import threading

import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader

from nonlinear import (
    DATASET_VERSION,
    evaluate_rmse,
    evaluate_tolerance_accuracy,
    make_datasets,
)


DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
BATCH_SIZE = 64
EPOCHS = 25
LEARNING_RATE = 0.00099
MODEL_PATH = Path(__file__).with_name("nonlinear_small_model.pth")
ACCURACY_TOLERANCE = 0.1
MODEL_VERSION = "fourier-feature-mlp-v1"
MAX_FREQUENCY = 192


class NonlinearSmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "frequencies",
            torch.arange(1, MAX_FREQUENCY + 1, dtype=torch.float32).view(1, -1),
        )
        self.network = nn.Sequential(
            nn.Linear(1 + 2 * MAX_FREQUENCY, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, inputs):
        phase = 2.0 * torch.pi * inputs * self.frequencies
        features = torch.cat(
            (inputs, torch.sin(phase), torch.cos(phase)),
            dim=1,
        )
        return self.network(features)


def sample_peak_memory(process, stop_event, peak_memory):
    while not stop_event.is_set():
        peak_memory[0] = max(peak_memory[0], process.memory_info().rss)
        stop_event.wait(0.1)


def _train_model():
    train_dataset, validation_dataset, _, target_mean, target_std = make_datasets()
    torch.manual_seed(42)
    loader_generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=loader_generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = NonlinearSmallMLP().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5,
    )

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        sample_count = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            optimizer.zero_grad()
            predictions = model(inputs)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * inputs.size(0)
            sample_count += inputs.size(0)

        training_rmse = (total_loss / sample_count) ** 0.5 * target_std.item()
        validation_rmse = evaluate_rmse(
            model,
            validation_loader,
            target_std,
            DEVICE,
        )
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {training_rmse:.6f} "
        )

    training_accuracy = evaluate_tolerance_accuracy(
        model,
        DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False),
        target_mean,
        target_std,
        ACCURACY_TOLERANCE,
        DEVICE,
    )
    print(
        f"Final Training Accuracy (within ±{ACCURACY_TOLERANCE:.2f}): "
        f"{training_accuracy:.2%}"
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "dataset_version": DATASET_VERSION,
        "model_version": MODEL_VERSION,
        "target_mean": target_mean,
        "target_std": target_std,
    }, MODEL_PATH)
    print(f"Saved small model checkpoint to {MODEL_PATH}")


def train_model():
    process = psutil.Process()
    peak_memory = [process.memory_info().rss]
    stop_memory_monitor = threading.Event()
    memory_monitor = threading.Thread(
        target=sample_peak_memory,
        args=(process, stop_memory_monitor, peak_memory),
        daemon=True,
    )
    memory_monitor.start()
    try:
        _train_model()
    finally:
        stop_memory_monitor.set()
        memory_monitor.join()
        peak_memory[0] = max(peak_memory[0], process.memory_info().rss)
        print(f"Peak process RAM (RSS): {peak_memory[0] / (1024 ** 2):.2f} MiB")


if __name__ == "__main__":
    train_model()
