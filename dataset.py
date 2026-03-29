"""
PrediCT GSoC 2026 - Common Task: PyTorch Dataset & DataLoader (Yide Hao)

Provides a complete data pipeline for COCA calcium segmentation:
    - MONAI-based data augmentation tailored for cardiac CT
    - Patch-based sampling to handle extreme class imbalance (~0.04% calcium)
    - Stratified train/val/test splitting by Agatston severity category
    - Efficient PyTorch DataLoaders optimized for M1 Mac (MPS backend)

Design Decisions:
    Class imbalance is the central challenge — calcium occupies ~0.04% of voxels.
    A naive approach would rarely expose the model to positive examples. We address
    this through patch-based sampling with a configurable positive-to-negative ratio,
    ensuring balanced learning while preserving diverse background context.

    This approach is informed by prior research experience addressing class imbalance
    in genomic sequence classification, where combining balanced sampling with focal
    loss and class-balanced metrics yielded the most robust performance across
    minority classes.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import List, Dict, Tuple

from monai.transforms import (
    Compose,
    RandFlipd,
    RandRotate90d,
    RandAffined,
    RandGaussianNoised,
    RandScaleIntensityd,
)

from preprocessing import load_nifti_pair, apply_hu_window



#  TRANSFORMS

def get_train_transforms():
    """Augmentation pipeline for segmentation training.

    Design rationale for each transform:
    - RandFlip (left-right & anterior-posterior): cardiac anatomy is roughly
      symmetric along these axes. Flipping increases pose diversity without
      creating anatomically impossible configurations.
    - RandRotate90: adds rotational diversity. Applied with low probability
      (0.3) since large rotations are less physiologically realistic.
    - RandAffine (±15° rotation, small translations): simulates patient
      positioning variability between scans. The rotation range is kept
      small to preserve cardiac orientation. Masks use nearest-neighbor
      interpolation to preserve binary label integrity.
    - GaussianNoise (std=0.02): mimics CT reconstruction noise differences
      across scanner manufacturers and reconstruction kernels.
    - ScaleIntensity (+/-10%): handles scanner-to-scanner HU calibration
      differences that persist even after standard preprocessing.

    All spatial transforms apply identically to image and mask (via keys).
    Intensity transforms apply only to the image.
    """
    return Compose(
        [
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandRotate90d(keys=["image", "label"], prob=0.3, spatial_axes=(1, 2)),
            RandAffined(
                keys=["image", "label"],
                prob=0.3,
                rotate_range=(0.26, 0.26, 0.26),  # ~15 degrees
                translate_range=(10, 10, 5),  # pixels
                mode=("bilinear", "nearest"),  # smooth image, preserve mask labels
            ),
            RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.02),
            RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.2),
        ]
    )


def get_val_transforms():
    """No augmentation for validation/test — ensures deterministic evaluation."""
    return Compose([])


#  DATASET

class COCASegmentationDataset(Dataset):
    """PyTorch Dataset for COCA calcium segmentation with patch-based sampling.

    Handles extreme class imbalance (calcium arond 0.04% of voxels) by extracting
    3D patches with a configurable positive-to-negative ratio:
    - Positive patches: centered on a randomly selected calcium voxel
    - Negative patches: sampled from a random location in the volume

    With a pos_fraction of 0.5 (default), the model sees an equal number of
    calcium-containing and calcium-free patches, dramatically increasing
    exposure to the rare positive class compared to random full-slice sampling.

    Args:
        data_list: List of dicts with 'image' (float32) and 'mask' (uint8) arrays
        transform: MONAI Compose transform pipeline
        patch_size: (D, H, W) size of extracted patches
        num_patches_per_volume: Patches extracted per volume per epoch
        pos_fraction: Fraction of patches centered on calcium (0.5 = balanced)
    """

    def __init__(
        self,
        data_list: List[Dict],
        transform=None,
        patch_size: Tuple[int, int, int] = (16, 128, 128),
        num_patches_per_volume: int = 8,
        pos_fraction: float = 0.5,
    ):
        self.data_list = data_list
        self.transform = transform
        self.patch_size = patch_size
        self.num_patches = num_patches_per_volume
        self.pos_fraction = pos_fraction

        # Pre-compute which volumes have calcium for efficient sampling
        self.has_calcium = [d["mask"].sum() > 0 for d in data_list]

    def __len__(self):
        return len(self.data_list) * self.num_patches

    def _safe_range(self, dim_size, patch_dim):
        """Compute safe random range for patch extraction."""
        max_start = max(0, dim_size - patch_dim)
        return max_start

    def _extract_patch(self, volume, mask, force_positive=False):
        """Extract a single 3D patch from the volume.

        If force_positive=True and calcium exists, the patch is centered on a
        randomly chosen calcium voxel (with clamping to keep the patch in bounds).
        Otherwise, a random location is selected.
        """
        d, h, w = volume.shape
        pd_, ph, pw = self.patch_size

        # Clamp patch size to volume dimensions
        pd_ = min(pd_, d)
        ph = min(ph, h)
        pw = min(pw, w)

        if force_positive and mask.sum() > 0:
            # Center patch on a random calcium voxel
            pos_coords = np.argwhere(mask > 0)
            center = pos_coords[np.random.randint(len(pos_coords))]
            sz = int(np.clip(center[0] - pd_ // 2, 0, max(0, d - pd_)))
            sy = int(np.clip(center[1] - ph // 2, 0, max(0, h - ph)))
            sx = int(np.clip(center[2] - pw // 2, 0, max(0, w - pw)))
        else:
            # Random location
            sz = np.random.randint(0, self._safe_range(d, pd_) + 1)
            sy = np.random.randint(0, self._safe_range(h, ph) + 1)
            sx = np.random.randint(0, self._safe_range(w, pw) + 1)

        img_patch = volume[sz : sz + pd_, sy : sy + ph, sx : sx + pw].copy()
        msk_patch = mask[sz : sz + pd_, sy : sy + ph, sx : sx + pw].copy()

        return img_patch, msk_patch

    def __getitem__(self, idx):
        vol_idx = idx // self.num_patches
        patch_idx = idx % self.num_patches

        data = self.data_list[vol_idx]
        image = data["image"]
        mask = data["mask"]

        # Decide positive vs negative patch
        n_positive = int(self.num_patches * self.pos_fraction)
        force_positive = (patch_idx < n_positive) and self.has_calcium[vol_idx]

        img_patch, msk_patch = self._extract_patch(image, mask, force_positive)

        # Add channel dimension: (D, H, W) → (1, D, H, W)
        sample = {
            "image": img_patch[np.newaxis].astype(np.float32),
            "label": msk_patch[np.newaxis].astype(np.float32),
        }

        if self.transform:
            sample = self.transform(sample)

        # Ensure tensors
        if not isinstance(sample["image"], torch.Tensor):
            sample["image"] = torch.as_tensor(sample["image"]).float()
        if not isinstance(sample["label"], torch.Tensor):
            sample["label"] = torch.as_tensor(sample["label"]).float()

        return sample


#  STRATIFIED SPLIT

def stratified_split(
    dataset_info: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """Split scan IDs stratified by Agatston severity category.

    Rare categories (fewer than 3 members) are merged with the nearest
    category for stratification purposes only — the original labels are
    preserved in the dataset. This prevents sklearn errors when a class
    has too few members to split across train/val/test.

    Args:
        dataset_info: DataFrame with 'scan_id' and 'agatston_category' columns
        train_ratio: Proportion for training (default 0.70)
        val_ratio: Proportion for validation (default 0.15)
        test_ratio: Proportion for testing (default 0.15)
        random_state: Random seed for reproducibility

    Returns:
        train_ids, val_ids, test_ids: Lists of scan ID strings
    """
    ids = dataset_info["scan_id"].values
    cats = dataset_info["agatston_category"].values.copy()

    # Merge rare categories (< 3 members) with the nearest larger category
    # This is only for stratification — original labels are preserved
    strat_cats = cats.copy()
    for cat_val in np.unique(strat_cats):
        if (strat_cats == cat_val).sum() < 3:
            # Merge with nearest lower category that has enough members
            merged = False
            for neighbor in [cat_val - 1, cat_val + 1, 0]:
                if neighbor != cat_val and (strat_cats == neighbor).sum() >= 3:
                    strat_cats[strat_cats == cat_val] = neighbor
                    print(f"  [INFO] Merged category {cat_val} ({(cats == cat_val).sum()} members) "
                          f"into category {neighbor} for stratification")
                    merged = True
                    break
            if not merged:
                # Fall back: assign to largest category
                largest = pd.Series(strat_cats).value_counts().index[0]
                strat_cats[strat_cats == cat_val] = largest
                print(f"  [INFO] Merged category {cat_val} into category {largest} (largest)")

    # Stage 1: train vs (val + test)
    train_ids, temp_ids, _, temp_cats = train_test_split(
        ids,
        strat_cats,
        test_size=(val_ratio + test_ratio),
        stratify=strat_cats,
        random_state=random_state,
    )

    # Stage 2: val vs test
    relative_test = test_ratio / (val_ratio + test_ratio)
    if len(np.unique(temp_cats)) > 1:
        val_ids, test_ids = train_test_split(
            temp_ids,
            test_size=relative_test,
            stratify=temp_cats,
            random_state=random_state,
        )
    else:
        # If only one category remains, split without stratification
        val_ids, test_ids = train_test_split(
            temp_ids,
            test_size=relative_test,
            random_state=random_state,
        )

    return list(train_ids), list(val_ids), list(test_ids)


#  DATA LOADING

def load_patient_data(data_dir: str, scan_ids: List[str]) -> List[Dict]:
    """Load and preprocess patient volumes into memory.

    Applies HU windowing during loading so volumes are ready for training.
    All data is kept in memory for fast patch extraction during training.

    For 50-70 patients at ~(45, 203, 203) float32, total memory usage is
    approximately 1.5-2 GB, which fits comfortably in 16GB unified memory
    alongside model parameters and gradients.

    Args:
        data_dir: Path to data_resampled/ directory
        scan_ids: List of scan IDs to load

    Returns:
        List of dicts with 'image' (windowed float32), 'mask' (uint8),
        and 'scan_id' (str)
    """
    data_list = []
    data_path = Path(data_dir)

    for scan_id in scan_ids:
        scan_dir = data_path / scan_id
        img_file = scan_dir / f"{scan_id}_img.nii.gz"
        seg_file = scan_dir / f"{scan_id}_seg.nii.gz"

        if not img_file.exists() or not seg_file.exists():
            print(f"  [SKIP] {scan_id}: files not found")
            continue

        volume, mask, spacing = load_nifti_pair(str(img_file), str(seg_file))
        volume_windowed = apply_hu_window(volume)

        data_list.append(
            {
                "image": volume_windowed,
                "mask": mask,
                "scan_id": scan_id,
            }
        )

    return data_list


#  DATALOADER FACTORY

def create_dataloaders(
    data_dir: str,
    dataset_info: pd.DataFrame,
    batch_size: int = 4,
    patch_size: Tuple[int, int, int] = (16, 128, 128),
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test DataLoaders with appropriate transforms.

    Args:
        data_dir: Path to data_resampled/ directory
        dataset_info: DataFrame from collect_dataset_info()
        batch_size: Batch size (2-4 recommended for M1 Mac with 16GB)
        patch_size: 3D patch dimensions (D, H, W)
        num_workers: DataLoader workers (0 recommended for macOS/MPS)

    Returns:
        train_loader, val_loader, test_loader
    """
    # 1. Split
    train_ids, val_ids, test_ids = stratified_split(dataset_info)
    print(f"Split: {len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} test")

    # Report category distribution per split
    for name, ids in [("Train", train_ids), ("Val", val_ids), ("Test", test_ids)]:
        subset = dataset_info[dataset_info["scan_id"].isin(ids)]
        dist = subset["agatston_category"].value_counts().sort_index()
        print(f"  {name} categories: {dict(dist)}")

    # 2. Load into memory with HU windowing
    print("\nLoading training data...")
    train_data = load_patient_data(data_dir, train_ids)
    print(f"  Loaded {len(train_data)} volumes")

    print("Loading validation data...")
    val_data = load_patient_data(data_dir, val_ids)
    print(f"  Loaded {len(val_data)} volumes")

    print("Loading test data...")
    test_data = load_patient_data(data_dir, test_ids)
    print(f"  Loaded {len(test_data)} volumes")

    # 3. Create datasets with appropriate transforms
    train_ds = COCASegmentationDataset(
        train_data,
        transform=get_train_transforms(),
        patch_size=patch_size,
        num_patches_per_volume=8,
        pos_fraction=0.5,
    )
    val_ds = COCASegmentationDataset(
        val_data,
        transform=get_val_transforms(),
        patch_size=patch_size,
        num_patches_per_volume=4,
        pos_fraction=0.5,
    )
    test_ds = COCASegmentationDataset(
        test_data,
        transform=get_val_transforms(),
        patch_size=patch_size,
        num_patches_per_volume=4,
        pos_fraction=0.5,
    )

    # 4. Create loaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,  # pin_memory not supported with MPS
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader


#  MAIN — Test the full pipeline

if __name__ == "__main__":
    DATA_DIR = str(Path("../data_resampled").resolve())

    print("=" * 50)
    print("  COCA Dataset Pipeline Test")
    print("=" * 50)

    # Load dataset info
    info = pd.read_csv("dataset_info.csv")
    print(f"\nLoaded metadata for {len(info)} scans")

    # Create loaders
    train_loader, val_loader, test_loader = create_dataloaders(
        DATA_DIR,
        info,
        batch_size=2,
        patch_size=(16, 128, 128),
        num_workers=0,
    )

    # Test one batch
    print("\n" + "=" * 50)
    print("  Batch Test")
    print("=" * 50)
    batch = next(iter(train_loader))
    print(f"Image shape: {batch['image'].shape}")   # (B, 1, D, H, W)
    print(f"Label shape: {batch['label'].shape}")   # (B, 1, D, H, W)
    print(f"Image range: [{batch['image'].min():.3f}, {batch['image'].max():.3f}]")
    print(f"Label unique: {batch['label'].unique().tolist()}")
    print(f"Label positive %: {batch['label'].mean() * 100:.2f}%")

    # Check device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"\nDevice: Apple Silicon MPS")
        # Test moving batch to MPS
        img_mps = batch["image"].to(device)
        print(f"Tensor on MPS: {img_mps.shape}, dtype={img_mps.dtype}")
    else:
        print(f"\nDevice: CPU (MPS not available)")

    print(f"\nDataLoader sizes:")
    print(f"  Train: {len(train_loader)} batches ({len(train_loader.dataset)} patches)")
    print(f"  Val:   {len(val_loader)} batches ({len(val_loader.dataset)} patches)")
    print(f"  Test:  {len(test_loader)} batches ({len(test_loader.dataset)} patches)")

    print("\nPipeline test passed!")
