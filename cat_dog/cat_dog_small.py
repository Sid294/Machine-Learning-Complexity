
import os
import kagglehub
import torch
import torch.nn as nn
import torch.optim as optim

from PIL import Image, UnidentifiedImageError
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001

MODEL_PATH = "cat_dog_model.pth"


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
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class CatDogCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(

            # Layer 1
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Layer 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Layer 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)

        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

model = CatDogCNN().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

def train():

    print("\nStarting CNN training...\n")

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f}"
        )

def test():

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total

def predict(image_path):

    model.eval()

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0).to(DEVICE)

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

if __name__ == "__main__":

    train()

    test()

    torch.save(model.state_dict(), MODEL_PATH)

    print("\nModel saved to:", MODEL_PATH)

