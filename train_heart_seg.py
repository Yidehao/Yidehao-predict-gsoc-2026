"""
PrediCT GSoC 2026 - Project 1 Task: Heart Segmentation Model (Yide Hao)

Train a lightweight 2D U-Net to predict whole-heart masks,
using TotalSegmentator output as ground truth.

Goal: Dice > 0.85, faster inference than TotalSegmentator (~40s/scan)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import time
import json
import SimpleITK as sitk
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from monai.networks.nets import UNet
from monai.losses import DiceLoss



#  CONFIG


DATA_DIR = Path("../data_resampled")
TOTALSEG_DIR = Path("../totalseg_output")
OUTPUT_DIR = Path("heart_seg_output")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {DEVICE}")

# first try
# BATCH_SIZE = 8
# NUM_EPOCHS = 15
# LEARNING_RATE = 1e-3

# BATCH_SIZE = 16
# NUM_EPOCHS = 30
# LEARNING_RATE = 1e-3

BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3


#  DATA LOADING


def load_heart_data():
    """Load CT slices paired with TotalSegmentator heart masks.
    
    Returns 2D slices (not 3D volumes) for fast training.
    """
    images = []
    masks = []
    scan_ids = []

    # Find scans that have both CT and heart mask
    valid_scans = []
    for scan_dir in sorted(TOTALSEG_DIR.iterdir()):
        if not scan_dir.is_dir():
            continue
        scan_id = scan_dir.name
        heart_file = scan_dir / "heart.nii.gz"
        img_file = DATA_DIR / scan_id / f"{scan_id}_img.nii.gz"

        if heart_file.exists() and img_file.exists():
            valid_scans.append(scan_id)

    print(f"Found {len(valid_scans)} scans with heart masks")

    for scan_id in tqdm(valid_scans, desc="Loading data"):
        # Load CT volume
        img = sitk.ReadImage(str(DATA_DIR / scan_id / f"{scan_id}_img.nii.gz"))
        volume = sitk.GetArrayFromImage(img).astype(np.float32)

        # HU windowing
        volume = np.clip(volume, -450, 1050)
        volume = (volume + 450) / 1500.0

        # Load heart mask
        seg = sitk.ReadImage(str(TOTALSEG_DIR / scan_id / "heart.nii.gz"))
        heart_mask = sitk.GetArrayFromImage(seg).astype(np.float32)

        # Extract 2D slices, resize to common size
        TARGET_SIZE = 256
        for z in range(volume.shape[0]):
                img_slice = volume[z]
                msk_slice = heart_mask[z]

            # Skip slices with very little content (padding)
                if img_slice.max() - img_slice.min() < 0.1:
                        continue

                    # Resize to common dimensions
                import cv2
                img_resized = cv2.resize(img_slice, (TARGET_SIZE, TARGET_SIZE),
                                            interpolation=cv2.INTER_LINEAR)
                msk_resized = cv2.resize(msk_slice, (TARGET_SIZE, TARGET_SIZE),
                                            interpolation=cv2.INTER_NEAREST)

                images.append(img_resized)
                masks.append(msk_resized)
                scan_ids.append(scan_id)

    return np.array(images), np.array(masks), scan_ids

def split_by_scan(images, masks, scan_ids, test_ratio=0.2):
    """Split data by scan (not by slice) to prevent data leakage."""
    unique_scans = list(set(scan_ids))
    train_scans, test_scans = train_test_split(
        unique_scans, test_size=test_ratio, random_state=42
    )

    train_idx = [i for i, s in enumerate(scan_ids) if s in train_scans]
    test_idx = [i for i, s in enumerate(scan_ids) if s in test_scans]

    return (images[train_idx], masks[train_idx],
            images[test_idx], masks[test_idx],
            train_scans, test_scans)


#  MODEL


def create_model():
    """Lightweight 2D U-Net for heart segmentation.
    
    Architecture justification:
    - 2D approach chosen over 3D for speed (fast training + inference on M1 Mac)
    - 4 encoder levels with (16, 32, 64, 128) channels — lightweight enough
      for fast inference while sufficient for coarse heart segmentation
    - Heart is a large, well-defined structure — doesn't need a heavy model
    - MONAI's UNet includes residual units for better gradient flow
    """
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(32, 64, 128, 256),
        strides=(2, 2, 2),
        num_res_units=2,
    )
    return model.to(DEVICE)


#  TRAINING


def dice_score(pred, target, smooth=1e-5):
    """Compute Dice similarity coefficient."""
    pred_bin = (pred > 0.5).float()
    intersection = (pred_bin * target).sum()
    return (2.0 * intersection + smooth) / (pred_bin.sum() + target.sum() + smooth)


def train_model(model, train_images, train_masks, val_images, val_masks):
    """Train the U-Net model."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    loss_fn = DiceLoss(sigmoid=True)

    # Convert to tensors — add channel dim: (N, H, W) → (N, 1, H, W)
    X_train = torch.from_numpy(train_images[:, np.newaxis]).float()
    Y_train = torch.from_numpy(train_masks[:, np.newaxis]).float()
    X_val = torch.from_numpy(val_images[:, np.newaxis]).float()
    Y_val = torch.from_numpy(val_masks[:, np.newaxis]).float()

    train_dataset = torch.utils.data.TensorDataset(X_train, Y_train)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )

    history = {"train_loss": [], "val_dice": []}

    print(f"\nTraining for {NUM_EPOCHS} epochs...")
    print(f"Train slices: {len(X_train)}, Val slices: {len(X_val)}")

    for epoch in range(NUM_EPOCHS):
        # Train
        model.train()
        epoch_loss = 0
        for batch_img, batch_msk in train_loader:
            batch_img = batch_img.to(DEVICE)
            batch_msk = batch_msk.to(DEVICE)

            optimizer.zero_grad()
            pred = model(batch_img)
            loss = loss_fn(pred, batch_msk)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)

        # Validate
        model.eval()
        with torch.no_grad():
            val_dice_total = 0
            n_batches = 0
            for i in range(0, len(X_val), BATCH_SIZE):
                batch_img = X_val[i:i+BATCH_SIZE].to(DEVICE)
                batch_msk = Y_val[i:i+BATCH_SIZE].to(DEVICE)
                pred = torch.sigmoid(model(batch_img))
                val_dice_total += dice_score(pred, batch_msk).item()
                n_batches += 1
            avg_dice = val_dice_total / n_batches
        scheduler.step()
        history["train_loss"].append(avg_loss)
        history["val_dice"].append(avg_dice)

        print(f"  Epoch {epoch+1:2d}/{NUM_EPOCHS} — "
              f"Loss: {avg_loss:.4f}, Val Dice: {avg_dice:.4f}")

    return history



#  EVALUATION


def evaluate_model(model, test_images, test_masks):
    """Compute per-slice Dice scores and inference time on test set."""
    model.eval()
    X_test = torch.from_numpy(test_images[:, np.newaxis]).float()
    Y_test = torch.from_numpy(test_masks[:, np.newaxis]).float()

    dice_scores = []
    total_time = 0

    with torch.no_grad():
        for i in range(len(X_test)):
            img = X_test[i:i+1].to(DEVICE)
            msk = Y_test[i:i+1].to(DEVICE)

            start = time.time()
            pred = torch.sigmoid(model(img))
            elapsed = time.time() - start
            total_time += elapsed

            d = dice_score(pred, msk).item()
            dice_scores.append(d)

    # Filter out empty slices (no heart in ground truth)
    non_empty = [(d, m) for d, m in zip(dice_scores, test_masks)
                 if m.sum() > 0]
    non_empty_dice = [d for d, _ in non_empty]

    results = {
        "mean_dice_all": np.mean(dice_scores),
        "mean_dice_nonempty": np.mean(non_empty_dice) if non_empty_dice else 0,
        "median_dice_nonempty": np.median(non_empty_dice) if non_empty_dice else 0,
        "min_dice_nonempty": np.min(non_empty_dice) if non_empty_dice else 0,
        "total_slices": len(dice_scores),
        "nonempty_slices": len(non_empty_dice),
        "avg_inference_ms": (total_time / len(X_test)) * 1000,
        "total_inference_s": total_time,
    }

    return results, dice_scores


def measure_totalseg_time():
    """Measure TotalSegmentator inference time for comparison."""
    scan_id = sorted([d.name for d in TOTALSEG_DIR.iterdir() if d.is_dir()])[0]
    input_file = DATA_DIR / scan_id / f"{scan_id}_img.nii.gz"
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmpdir:
        start = time.time()
        os.system(f"TotalSegmentator -i {input_file} -o {tmpdir} --fast --roi_subset heart --quiet")
        elapsed = time.time() - start
    return elapsed



#  VISUALIZATION


def plot_training_history(history):
    """Plot training loss and validation Dice curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], "b-", linewidth=2)
    axes[0].set_title("Training Loss (Dice Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["val_dice"], "g-", linewidth=2)
    axes[1].axhline(y=0.85, color="r", linestyle="--", label="Target: 0.85")
    axes[1].set_title("Validation Dice Score")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(OUTPUT_DIR / "training_curves.png"), dpi=150)
    plt.close()
    print("Saved training_curves.png")


def plot_predictions(model, test_images, test_masks, n_examples=4):
    """Visualize model predictions vs ground truth."""
    model.eval()

    # Find slices with heart
    heart_indices = [i for i in range(len(test_masks)) if test_masks[i].sum() > 100]
    if len(heart_indices) < n_examples:
        heart_indices = list(range(min(n_examples, len(test_images))))
    else:
        step = len(heart_indices) // n_examples
        heart_indices = heart_indices[::step][:n_examples]

    fig, axes = plt.subplots(3, n_examples, figsize=(4 * n_examples, 10))

    with torch.no_grad():
        for col, idx in enumerate(heart_indices):
            img = torch.from_numpy(test_images[idx:idx+1, np.newaxis]).float().to(DEVICE)
            pred = torch.sigmoid(model(img)).cpu().numpy()[0, 0]
            pred_bin = (pred > 0.5).astype(np.float32)

            # Row 1: CT image
            axes[0, col].imshow(test_images[idx], cmap="gray")
            axes[0, col].set_title(f"CT Slice")
            axes[0, col].axis("off")

            # Row 2: Ground truth (TotalSegmentator)
            axes[1, col].imshow(test_images[idx], cmap="gray")
            gt_overlay = np.ma.masked_where(test_masks[idx] == 0, test_masks[idx])
            axes[1, col].imshow(gt_overlay, cmap="Blues", alpha=0.5)
            axes[1, col].set_title(f"Ground Truth")
            axes[1, col].axis("off")

            # Row 3: Our prediction
            axes[2, col].imshow(test_images[idx], cmap="gray")
            pred_overlay = np.ma.masked_where(pred_bin == 0, pred_bin)
            axes[2, col].imshow(pred_overlay, cmap="Reds", alpha=0.5)
            d = dice_score(
                torch.from_numpy(pred_bin[np.newaxis, np.newaxis]),
                torch.from_numpy(test_masks[idx:idx+1, np.newaxis])
            ).item()
            axes[2, col].set_title(f"Prediction (Dice: {d:.3f})")
            axes[2, col].axis("off")

    axes[0, 0].set_ylabel("CT Image", fontsize=12, fontweight="bold")
    axes[1, 0].set_ylabel("TotalSeg GT", fontsize=12, fontweight="bold")
    axes[2, 0].set_ylabel("Our Model", fontsize=12, fontweight="bold")

    plt.suptitle("Heart Segmentation: Ground Truth vs Prediction",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(OUTPUT_DIR / "prediction_examples.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved prediction_examples.png")



#  MAIN

if __name__ == "__main__":
    print("=" * 50)
    print("  Heart Segmentation — Project 1 Task")
    print("=" * 50)

    # 1. Load data
    print("\n[1/6] Loading data...")
    images, masks, scan_ids = load_heart_data()
    print(f"  Total slices: {len(images)}")
    print(f"  Slices with heart: {(masks.sum(axis=(1,2)) > 0).sum()}")

    # 2. Split by scan
    print("\n[2/6] Splitting data (by scan, not slice)...")
    train_img, train_msk, test_img, test_msk, train_scans, test_scans = \
        split_by_scan(images, masks, scan_ids, test_ratio=0.2)
    print(f"  Train: {len(train_img)} slices from {len(train_scans)} scans")
    print(f"  Test:  {len(test_img)} slices from {len(test_scans)} scans")

    # 3. Create model
    print("\n[3/6] Creating model...")
    model = create_model()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")

    # 4. Train
    print("\n[4/6] Training...")
    history = train_model(model, train_img, train_msk, test_img, test_msk)
    plot_training_history(history)

    # 5. Evaluate
    print("\n[5/6] Evaluating...")
    results, dice_scores_list = evaluate_model(model, test_img, test_msk)

    print(f"\n  Results:")
    print(f"  {'─' * 40}")
    print(f"  Mean Dice (all slices):      {results['mean_dice_all']:.4f}")
    print(f"  Mean Dice (heart slices):    {results['mean_dice_nonempty']:.4f}")
    print(f"  Median Dice (heart slices):  {results['median_dice_nonempty']:.4f}")
    print(f"  Min Dice (heart slices):     {results['min_dice_nonempty']:.4f}")
    print(f"  Avg inference per slice:     {results['avg_inference_ms']:.1f}ms")

    # Compare with TotalSegmentator
    print(f"\n  Timing comparison:")
    print(f"  {'─' * 40}")
    totalseg_time = measure_totalseg_time()
    our_slices = 48  # average slices per scan
    our_time = results['avg_inference_ms'] * our_slices / 1000
    print(f"  TotalSegmentator (fast):     {totalseg_time:.1f}s per scan")
    print(f"  Our U-Net:                   {our_time:.1f}s per scan")
    print(f"  Speedup:                     {totalseg_time / our_time:.1f}x faster")

    # 6. Visualize
    print("\n[6/6] Generating visualizations...")
    plot_predictions(model, test_img, test_msk)

    # Save model weights
    torch.save(model.state_dict(), str(OUTPUT_DIR / "heart_unet_weights.pth"))
    print(f"Saved model weights to {OUTPUT_DIR}/heart_unet_weights.pth")

    # Save results
    with open(str(OUTPUT_DIR / "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation results to {OUTPUT_DIR}/evaluation_results.json")

    print(f"\n{'=' * 50}")
    print(f"  DONE — Target Dice > 0.85: {'PASS ✓' if results['mean_dice_nonempty'] > 0.85 else 'NEEDS WORK'}")
    print(f"{'=' * 50}")