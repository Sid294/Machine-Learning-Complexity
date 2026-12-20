import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
from PIL import Image, UnidentifiedImageError
import os
import kagglehub

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_epochs = 10
batch_size = 32
learning_rate = 0.001

dataset_path = kagglehub.dataset_download(
    "karakaggle/kaggle-cat-vs-dog-dataset"
)

image_path = os.path.join(
    dataset_path,
    "kagglecatsanddogs_3367a",
    "PetImages"
)

model_save_path = "cat_dog_small.pth"

transform = transforms.Compose({
    transforms.Resize((128, 128)),
    transforms.ToTensor()
})

data = datasets.ImageFolder(
    root = image_path,
    transform = transform
)

valid_indices = []

for idx, (path, label) in enumerate(data.samples):
    try:
        with Image.open(path) as image:
            image.verify()

        valid_indices.append(idx)
    except:
        print("Skipping over invalid images: ", path)

data = Subset(data, valid_indices)



