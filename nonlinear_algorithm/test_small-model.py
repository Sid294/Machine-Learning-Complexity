import torch
from torch.utils.data import DataLoader

from nonlinear import (
    DATASET_VERSION,
    evaluate_rmse,
    evaluate_tolerance_accuracy,
    make_datasets,
)
from nonlinear_small import (
    ACCURACY_TOLERANCE,
    DEVICE,
    MODEL_PATH,
    MODEL_VERSION,
    NonlinearSmallMLP,
)


BATCH_SIZE = 512


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Small model checkpoint not found: {MODEL_PATH}. "
            "Run nonlinear_small.py first."
        )

    _, _, test_dataset, _, _ = make_datasets()
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    if checkpoint.get("dataset_version") != DATASET_VERSION:
        raise ValueError("Checkpoint was not trained on this nonlinear series.")
    if checkpoint.get("model_version") != MODEL_VERSION:
        raise ValueError(
            "Checkpoint uses an older small-model architecture. "
            "Run nonlinear_small.py to train and save the Fourier-feature model."
        )

    model = NonlinearSmallMLP().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    rmse = evaluate_rmse(model, test_loader, checkpoint["target_std"], DEVICE)
    test_accuracy = evaluate_tolerance_accuracy(
        model,
        test_loader,
        checkpoint["target_mean"],
        checkpoint["target_std"],
        ACCURACY_TOLERANCE,
        DEVICE,
    )
    print(
        f"Testing Accuracy (within ±{ACCURACY_TOLERANCE:.2f}): "
        f"{test_accuracy:.2%}"
    )
    print(f"Test RMSE: {rmse:.6f} across {len(test_dataset)} held-out values")


if __name__ == "__main__":
    main()
