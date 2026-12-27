import hashlib
from pathlib import Path

import kagglehub
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset


DATASET_ID = "dishantrathi20/ct-scan-images-for-lung-cancer"
CLASS_TO_IDX = {"cancerous": 0, "non-cancerous": 1}
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_data_root(download_path: str | Path) -> Path:
    root = Path(download_path)
    candidates = [root]
    candidates.extend(
        train_dir.parent
        for train_dir in root.rglob("train")
        if train_dir.is_dir()
    )

    for candidate in candidates:
        if all((candidate / split).is_dir() for split in SPLITS):
            return candidate

    raise FileNotFoundError(
        f"Could not find train, valid, and test folders under {root}"
    )


def target_for_folder(folder_name: str) -> int:
    normalized = "".join(character for character in folder_name.casefold()
                         if character.isalnum())
    if normalized in {"normal", "bengincases", "benigncases"}:
        return CLASS_TO_IDX["non-cancerous"]
    if (
        "malignant" in normalized
        or "adenocarcinoma" in normalized
        or "largecellcarcinoma" in normalized
        or "squamouscellcarcinoma" in normalized
    ):
        return CLASS_TO_IDX["cancerous"]
    raise ValueError(f"Unrecognized CT dataset class folder: {folder_name}")


class CTImageDataset(Dataset):
    classes = list(CLASS_TO_IDX)
    class_to_idx = CLASS_TO_IDX

    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        return self.transform(image), label


def load_data_splits(transform):
    download_path = kagglehub.dataset_download(DATASET_ID)
    data_root = resolve_data_root(download_path)
    samples_by_split = {split: [] for split in SPLITS}
    seen_hashes = {}
    corrupt_counts = {split: 0 for split in SPLITS}
    duplicate_counts = {split: 0 for split in SPLITS}

    for split in SPLITS:
        split_root = data_root / split
        class_directories = sorted(
            (path for path in split_root.iterdir() if path.is_dir()),
            key=lambda path: path.name.casefold(),
        )
        if not class_directories:
            raise ValueError(f"No class folders found in {split_root}")

        for class_directory in class_directories:
            label = target_for_folder(class_directory.name)
            image_paths = sorted(
                (
                    path for path in class_directory.rglob("*")
                    if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
                ),
                key=lambda path: str(path).casefold(),
            )
            for image_path in image_paths:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                    with Image.open(image_path) as image:
                        image.load()
                    image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
                except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
                    corrupt_counts[split] += 1
                    print(f"Skipping corrupted image {image_path}: {error}")
                    continue

                previous = seen_hashes.get(image_hash)
                if previous is not None:
                    previous_split, previous_label, previous_path = previous
                    if previous_label != label:
                        raise ValueError(
                            "Identical image content has conflicting labels: "
                            f"{previous_path} and {image_path}"
                        )
                    duplicate_counts[split] += 1
                    continue

                seen_hashes[image_hash] = (split, label, image_path)
                samples_by_split[split].append((image_path, label))

    datasets_by_split = {
        split: CTImageDataset(samples_by_split[split], transform)
        for split in SPLITS
    }
    for split, dataset in datasets_by_split.items():
        class_counts = {
            name: sum(label == index for _, label in dataset.samples)
            for name, index in CLASS_TO_IDX.items()
        }
        if not dataset:
            raise ValueError(f"No valid, unique images remain in {split} split")
        if any(count == 0 for count in class_counts.values()):
            raise ValueError(
                f"The {split} split does not contain both classes after "
                f"corruption filtering and deduplication: {class_counts}"
            )
        print(
            f"{split.capitalize()} images: {len(dataset)} "
            f"(class counts: {class_counts}; "
            f"corrupt skipped: {corrupt_counts[split]}; "
            f"duplicates skipped: {duplicate_counts[split]})"
        )

    return tuple(datasets_by_split[split] for split in SPLITS)
