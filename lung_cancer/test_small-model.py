import torch
from torch.utils.data import DataLoader

from data_utils import CLASS_TO_IDX, DATASET_ID, load_data_splits
from lung_cancer_small import (
    DEVICE,
    IMAGE_TRANSFORM,
    LungCancerSmallCNN,
    MODEL_PATH,
)


BATCH_SIZE = 32


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Saved small CNN checkpoint not found: {MODEL_PATH}. "
            "Run lung_cancer_small.py to train and save it first."
        )

    _, _, test_dataset = load_data_splits(IMAGE_TRANSFORM)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = LungCancerSmallCNN().to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("dataset_id") != DATASET_ID
        or checkpoint.get("class_to_idx") != CLASS_TO_IDX
    ):
        raise ValueError(
            "Checkpoint is not marked as trained on the current CT dataset "
            "with the current binary label mapping. Rerun lung_cancer_small.py."
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in test_loader:
            outputs = model(images.to(DEVICE))
            predictions = outputs.argmax(dim=1).cpu()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    print(f"Test accuracy: {correct / total:.2%} ({correct}/{total})")
    print(f"Class indices: {test_dataset.class_to_idx}")


if __name__ == "__main__":
    main()
