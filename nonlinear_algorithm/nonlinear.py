import numpy as np
import torch
from torch.utils.data import TensorDataset


DATASET_SIZE = 24_000
DATASET_VERSION = "nested-radical-exponential-series-v1"
SPLIT_SEED = 42
TRAIN_FRACTION = 0.8
VALIDATION_FRACTION = 0.1


def generate_nonlinear_list(size: int = DATASET_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Create a long, deterministic sequence from a composite nonlinear rule."""
    if size < 10:
        raise ValueError("The nonlinear dataset needs at least 10 samples.")

    x = np.linspace(-1.0, 1.0, size, dtype=np.float64)
    abs_x = np.abs(x)
    radical = np.sqrt(abs_x + 0.015)
    nested_radical = np.sqrt(radical + 0.2 * np.sqrt(abs_x + 0.04))
    logarithmic_phase = np.log1p(11.0 * abs_x)

    y = (
        1.35 * np.sin(2.0 * np.pi * (2.7 * x + 0.31 * np.sin(2.0 * np.pi * 1.3 * x)))
        + 0.82 * np.cos(2.0 * np.pi * (3.8 * x**2 + 2.1 * x)
                        + 0.42 * np.cos(2.0 * np.pi * 2.2 * x))
        + 0.47 * np.sin(2.0 * np.pi * 29.0 * x + 2.4 * radical)
        + 0.34 * np.cos(2.0 * np.pi * (57.0 * x**2 + 7.0 * x)
                        + 0.65 * logarithmic_phase)
        + 0.25 * np.sin(2.0 * np.pi * 89.0 * x**2 + 1.7 * nested_radical)
        + 0.19 * np.cos(2.0 * np.pi * (113.0 * x + 19.0 * x**3)
                        + 0.55 * np.sin(2.0 * np.pi * 9.0 * x**2))
        + 0.14 * np.exp(0.55 * x) * np.sin(2.0 * np.pi * 137.0 * x)
        + 0.11 * np.exp(-5.0 * (x - 0.28) ** 2)
        * np.cos(2.0 * np.pi * 47.0 * x + logarithmic_phase)
        + 0.09 * np.sin(2.0 * np.pi * (13.0 * x**3 + 71.0 * x**2 + 5.0 * x))
        + 0.24 * radical
        + 0.17 * np.log1p(5.0 * (x + 1.0))
        + 0.21 * (x**2 + 0.12) / (abs_x + 0.24)
        + 0.08 * np.power(abs_x + 0.01, 1.5)
        + 0.035 * np.exp(0.7 * x) * nested_radical * np.cos(2.0 * np.pi * 17.0 * x)
    )
    return x.astype(np.float32), y.astype(np.float32)


def make_datasets():
    x_values, y_values = generate_nonlinear_list()
    x_tensor = torch.from_numpy(x_values).unsqueeze(1)
    y_tensor = torch.from_numpy(y_values).unsqueeze(1)

    generator = torch.Generator().manual_seed(SPLIT_SEED)
    permutation = torch.randperm(DATASET_SIZE, generator=generator)
    train_size = int(TRAIN_FRACTION * DATASET_SIZE)
    validation_size = int(VALIDATION_FRACTION * DATASET_SIZE)
    train_indices = permutation[:train_size]
    validation_indices = permutation[train_size:train_size + validation_size]
    test_indices = permutation[train_size + validation_size:]

    target_mean = y_tensor[train_indices].mean()
    target_std = y_tensor[train_indices].std().clamp_min(1e-6)
    y_normalized = (y_tensor - target_mean) / target_std

    train_dataset = TensorDataset(x_tensor[train_indices], y_normalized[train_indices])
    validation_dataset = TensorDataset(
        x_tensor[validation_indices],
        y_normalized[validation_indices],
    )
    test_dataset = TensorDataset(x_tensor[test_indices], y_normalized[test_indices])
    return train_dataset, validation_dataset, test_dataset, target_mean, target_std


def evaluate_rmse(model, loader, target_std: torch.Tensor, device: torch.device) -> float:
    model.eval()
    squared_error = 0.0
    sample_count = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            predictions = model(inputs.to(device))
            errors = (predictions - targets.to(device)) * target_std.to(device)
            squared_error += errors.square().sum().item()
            sample_count += targets.numel()
    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty data split.")
    return float(np.sqrt(squared_error / sample_count))


def evaluate_tolerance_accuracy(
    model,
    loader,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    tolerance: float,
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    total = 0
    target_mean = target_mean.to(device)
    target_std = target_std.to(device)
    with torch.inference_mode():
        for inputs, normalized_targets in loader:
            normalized_predictions = model(inputs.to(device))
            predictions = normalized_predictions * target_std + target_mean
            targets = normalized_targets.to(device) * target_std + target_mean
            correct += ((predictions - targets).abs() <= tolerance).sum().item()
            total += targets.numel()
    if total == 0:
        raise ValueError("Cannot calculate accuracy for an empty data split.")
    return correct / total
