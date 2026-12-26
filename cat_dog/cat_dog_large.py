
import os
import threading

import kagglehub
import psutil
import torch
import torch.nn as nn
import torch.optim as optim

from PIL import Image, UnidentifiedImageError
from torchvision import datasets, transforms
from torchvision.models import resnet50
from torch.utils.data import DataLoader, random_split, Subset


if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

epochs = 25
batch_size = 64
learning_rate = 0.000999

model_path = "cat_dog_large_model.pth"


dataset_path = kagglehub.dataset_download(
    "karakaggle/kaggle-cat-vs-dog-dataset"
)

image_path = os.path.join(
    dataset_path,
    "kagglecatsanddogs_3367a",
    "PetImages"
)


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

data = datasets.ImageFolder(
    root=image_path,
    transform=transform
)

valid_indices = []

for index, (path, label) in enumerate(data.samples):

    try:
        with Image.open(path) as image:
            image.verify()

        valid_indices.append(index)

    except (UnidentifiedImageError, OSError, SyntaxError):
        print("Skipping corrupted image:", path)

data = Subset(data, valid_indices)

train_size = int(0.8 * len(data))
test_size = len(data) - train_size

train_data, test_data = random_split(
    data,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_data,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_data,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

model = resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=learning_rate
)

def train():

    print("\nStarting training...\n")

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {average_loss:.4f}"
        )

def test():

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    print(f"\nTest Accuracy: {accuracy:.2f}%")

def predict(image_path):

    model.eval()

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        prediction = torch.argmax(
            probabilities, dim=1
        ).item()

    classes = data.dataset.classes

    print("\nPrediction:", classes[prediction])

    confidence = probabilities[0][prediction].item() * 100

    print(f"Confidence: {confidence:.2f}%")


def sample_peak_memory(process, stop_event, peak_memory):
    while not stop_event.is_set():
        peak_memory[0] = max(peak_memory[0], process.memory_info().rss)
        stop_event.wait(0.1)


if __name__ == "__main__":
    process = psutil.Process()
    peak_memory = [process.memory_info().rss]
    stop_memory_monitor = threading.Event()
    memory_monitor = threading.Thread(
        target=sample_peak_memory,
        args=(process, stop_memory_monitor, peak_memory),
        daemon=True
    )
    memory_monitor.start()

    try:
        train()

        test()

        torch.save(model.state_dict(), model_path)

        print("\nModel saved to:", model_path)
    finally:
        stop_memory_monitor.set()
        memory_monitor.join()
        peak_memory[0] = max(peak_memory[0], process.memory_info().rss)
        peak_memory_mib = peak_memory[0] / (1024 ** 2)
        print(f"Peak process RAM (RSS): {peak_memory_mib:.2f} MiB")
