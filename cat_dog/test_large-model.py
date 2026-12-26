from pathlib import Path

import kagglehub
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import random_split, Subset
from torchvision import datasets, transforms

import torch.nn as nn
from torchvision import models


DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
MODEL_PATH = Path(__file__).with_name("cat_dog_large_model.pth")
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved model not found: {MODEL_PATH}")

    dataset_path = kagglehub.dataset_download(
        "karakaggle/kaggle-cat-vs-dog-dataset"
    )
    image_path = (
        Path(dataset_path) / "kagglecatsanddogs_3367a" / "PetImages"
    )
    dataset = datasets.ImageFolder(
        root=image_path,
        transform=IMAGE_TRANSFORM,
    )

    valid_indices = []
    for index, (path, _) in enumerate(dataset.samples):
        try:
            with Image.open(path) as image:
                image.verify()
            valid_indices.append(index)
        except (UnidentifiedImageError, OSError, SyntaxError):
            print(f"Skipping corrupted image: {path}")

    valid_dataset = Subset(dataset, valid_indices)
    test_size = len(valid_dataset) - int(0.8 * len(valid_dataset))
    _, test_dataset = random_split(
        valid_dataset,
        [len(valid_dataset) - test_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )
    model.eval()

    for i in range(len(test_dataset)):
        image, actual_class_index = test_dataset[i]
        original_index = valid_indices[test_dataset.indices[i]]
        test_image_path = dataset.samples[original_index][0]

        with torch.inference_mode():
            probabilities = torch.softmax(
                model(image.unsqueeze(0).to(DEVICE)), dim=1
            )[0]
            predicted_class_index = int(probabilities.argmax().item())

        class_names = dataset.classes
        print(f"Test image: {test_image_path}")
        print(f"Actual: {class_names[actual_class_index]}")
        print(f"Predicted: {class_names[predicted_class_index]}")
        print(f"Confidence: {probabilities[predicted_class_index].item():.2%}")


if __name__ == "__main__":
    main()
