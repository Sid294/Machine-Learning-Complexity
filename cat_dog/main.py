import kagglehub
import os

# Download latest version
path = kagglehub.dataset_download("karakaggle/kaggle-cat-vs-dog-dataset")

print("Path to dataset files:", path)
for root, dirs, files in os.walk(path):
    print(root)
    print("Directories:", dirs[:10])
    print("Files:", files[:5])