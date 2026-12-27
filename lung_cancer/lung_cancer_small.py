from pathlib import Path
import threading

import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data_utils import CLASS_TO_IDX, DATASET_ID, load_data_splits


DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
IMAGE_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 25
LEARNING_RATE = 0.000999
MODEL_PATH = Path(__file__).with_name("lung_cancer_small_model.pth")
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


class LungCancerSmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.35),
            nn.Linear(256, 2),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def sample_peak_memory(process, stop_event, peak_memory):
    while not stop_event.is_set():
        peak_memory[0] = max(peak_memory[0], process.memory_info().rss)
        stop_event.wait(0.1)


def _train_model():
    train_dataset, valid_dataset, _ = load_data_splits(IMAGE_TRANSFORM)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = LungCancerSmallCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        average_loss = running_loss / len(train_loader)
        training_accuracy = correct / total
        model.eval()
        validation_correct = 0
        validation_total = 0
        with torch.inference_mode():
            for images, labels in valid_loader:
                outputs = model(images.to(DEVICE))
                predictions = outputs.argmax(dim=1).cpu()
                validation_correct += (predictions == labels).sum().item()
                validation_total += labels.size(0)
        validation_accuracy = validation_correct / validation_total
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f} "
            f"Training Accuracy: {training_accuracy:.2%} "
            f"Validation Accuracy: {validation_accuracy:.2%}"
        )

    torch.save({
        "model_state_dict": model.state_dict(),
        "dataset_id": DATASET_ID,
        "class_to_idx": CLASS_TO_IDX,
    }, MODEL_PATH)
    print(f"Saved small CNN checkpoint to {MODEL_PATH}")
    print(f"Class indices: {train_dataset.class_to_idx}")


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
        peak_memory_mib = peak_memory[0] / (1024 ** 2)
        print(f"Peak process RAM (RSS): {peak_memory_mib:.2f} MiB")


if __name__ == "__main__":
    train_model()
