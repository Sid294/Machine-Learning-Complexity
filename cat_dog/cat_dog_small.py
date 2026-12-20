import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image
import os
import kagglehub

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_epochs = 10
batch_size = 32
learning_rate = 0.001

dataset_path = kagglehub.dataset_download(
    "karakaggle/kaggle-cat-vs-dog-dataset"
)

model_save_path = "cat_dog_small.pth"

transforms.Compose({
    transforms.Resize((128, 128)),
    transforms.ToTensor()
})

cat_folder = None
dog_folder = None

for root, dirs, files in os.walk(dataset_path):
    for dir in dirs:
        if dir.lower() == "cat":
            cat_folder = os.path.join(root, dir)
        elif dir.lower() == "dog":
            dog_folder = os.path.join(root, dir)

    if cat_folder is None or dog_folder is None:
        raise FileNotFoundError("Could not find 'cat' or 'dog' folders in the dataset.")
print("Cat folder:", cat_folder)
print("Dog folder:", dog_folder)


