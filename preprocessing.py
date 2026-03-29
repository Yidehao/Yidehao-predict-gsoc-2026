"""
PrediCT GSoC 2026 - Common Task: COCA Dataset Preprocessing Pipeline (Yide Hao)

This module provides preprocessing utilities for the Stanford COCA dataset,
tailored for CAC segmentation (Project 1).

Components:
    - NIfTI loading for resampled image/mask pairs
    - HU windowing for cardiac CT
    - Agatston score computation and clinical categorization
    - Dataset metadata collection for stratified splitting
"""

import numpy as np
import pandas as pd
import json
import SimpleITK as sitk
from pathlib import Path
from typing import Tuple


# ─── Data Loading ─────────────────────────────────────────────

def load_nifti_pair(image_path: str, mask_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a resampled NIfTI image and its corresponding segmentation mask.

    Args:
        image_path: Path to the *_img.nii.gz file
        mask_path: Path to the *_seg.nii.gz file

    Returns:
        volume: 3D numpy array of HU values, shape (D, H, W)
        mask: 3D binary numpy array, shape (D, H, W)
        spacing: Voxel spacing in mm, shape (3,) in (z, y, x) order
    """
    img = sitk.ReadImage(str(image_path))
    volume = sitk.GetArrayFromImage(img).astype(np.float32)
    # SimpleITK uses (x, y, z) ordering; convert to (z, y, x) for numpy
    spacing = np.array(img.GetSpacing()[::-1])

    seg = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(seg).astype(np.uint8)

    return volume, mask, spacing


# ─── HU Windowing ────────────────────────────────────────────

def apply_hu_window(
    volume: np.ndarray,
    window_center: float = 300,
    window_width: float = 1500,
) -> np.ndarray:
    """Apply HU windowing for cardiac CT and normalize to [0, 1].

    A cardiac window (center=300, width=1500) maps the HU range [-450, 1050]
    to [0, 1]. This preserves soft-tissue context needed for anatomical
    localization (heart walls, mediastinum) while keeping calcium lesions
    (HU >= 130) clearly visible at the bright end of the intensity range.

    The wide window is preferred over a narrow calcium-only window because
    segmentation models benefit from surrounding anatomical context to
    distinguish true coronary calcium from false positives (ribs, vertebrae,
    aortic calcification).

    Args:
        volume: 3D array of raw HU values
        window_center: Center of the HU window (default: 300)
        window_width: Width of the HU window (default: 1500)

    Returns:
        Normalized volume in [0, 1] range, dtype float32
    """
    min_hu = window_center - window_width / 2
    max_hu = window_center + window_width / 2
    windowed = np.clip(volume, min_hu, max_hu)
    normalized = (windowed - min_hu) / (max_hu - min_hu)
    return normalized.astype(np.float32)


# ─── Agatston Scoring ────────────────────────────────────────

def compute_agatston_score(
    volume_hu: np.ndarray,
    mask: np.ndarray,
    spacing: np.ndarray,
) -> float:
    """Compute Agatston score from raw HU volume and calcium mask.

    The Agatston score is the standard clinical metric for coronary artery
    calcium burden. For each axial slice containing calcium:
        1. Find the peak HU value in the calcium region
        2. Assign a density weight:
            130-199 HU → weight 1
            200-299 HU → weight 2
            300-399 HU → weight 3
            ≥400 HU    → weight 4
        3. Multiply the calcium area (mm²) by the weight

    Total score = sum across all slices.

    Args:
        volume_hu: Raw (un-windowed) HU volume, shape (D, H, W)
        mask: Binary calcium mask, shape (D, H, W)
        spacing: Voxel spacing in mm, (z, y, x) order

    Returns:
        Total Agatston score (float)
    """
    pixel_area_mm2 = float(spacing[1] * spacing[2])
    total_score = 0.0

    for z in range(mask.shape[0]):
        slice_mask = mask[z]
        if slice_mask.sum() == 0:
            continue

        calcium_hu = volume_hu[z][slice_mask > 0]
        max_hu = float(calcium_hu.max())

        if max_hu >= 400:
            weight = 4
        elif max_hu >= 300:
            weight = 3
        elif max_hu >= 200:
            weight = 2
        elif max_hu >= 130:
            weight = 1
        else:
            continue

        area_mm2 = float(slice_mask.sum()) * pixel_area_mm2
        total_score += area_mm2 * weight

    return total_score


def get_agatston_category(score: float) -> int:
    """Categorize Agatston score into clinical risk groups.

    Standard clinical categories used for cardiovascular risk stratification:
        0: No calcium (score = 0)     → very low risk
        1: Mild (score 1-99)          → low risk
        2: Moderate (score 100-399)   → moderate risk
        3: Severe (score ≥ 400)       → high risk

    Args:
        score: Agatston score

    Returns:
        Category integer (0-3)
    """
    if score == 0:
        return 0
    elif score < 100:
        return 1
    elif score < 400:
        return 2
    else:
        return 3


# ─── Dataset Metadata Collection ─────────────────────────────

def collect_dataset_info(data_dir: str) -> pd.DataFrame:
    """Scan all processed patients and collect metadata for splitting.

    Iterates through the resampled data directory, loads each scan,
    computes Agatston scores, and collects shape/spacing information.
    This metadata is used for stratified train/val/test splitting.

    Args:
        data_dir: Path to data_resampled/ directory

    Returns:
        DataFrame with columns: patient_id, scan_id, shape, spacing_mm,
        num_slices, calcium_voxels, calcium_pct, agatston_score,
        agatston_category
    """
    data_path = Path(data_dir)
    records = []

    for scan_dir in sorted(data_path.iterdir()):
        if not scan_dir.is_dir():
            continue

        scan_id = scan_dir.name
        img_file = scan_dir / f"{scan_id}_img.nii.gz"
        seg_file = scan_dir / f"{scan_id}_seg.nii.gz"

        if not img_file.exists() or not seg_file.exists():
            continue

        volume, mask, spacing = load_nifti_pair(str(img_file), str(seg_file))

        # Compute Agatston from raw HU (before windowing)
        agatston = compute_agatston_score(volume, mask, spacing)
        category = get_agatston_category(agatston)

        # Try to get patient_id from metadata
        patient_id = scan_id
        meta_file = scan_dir / f"{scan_id}_meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text())
            patient_id = meta.get("patient_id", scan_id)

        records.append(
            {
                "patient_id": patient_id,
                "scan_id": scan_id,
                "shape": str(volume.shape),
                "spacing_mm": str(tuple(np.round(spacing, 2))),
                "num_slices": volume.shape[0],
                "calcium_voxels": int(mask.sum()),
                "calcium_pct": round(float(mask.mean() * 100), 4),
                "agatston_score": round(agatston, 1),
                "agatston_category": category,
            }
        )

    return pd.DataFrame(records)


# ─── Main ─────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_DIR = str(Path("../data_resampled").resolve())

    print("=" * 50)
    print("  COCA Dataset Preprocessing & Statistics")
    print("=" * 50)

    print("\nCollecting dataset info...")
    df = collect_dataset_info(DATA_DIR)

    print(f"\nTotal scans: {len(df)}")
    print(f"Scans with calcium: {(df['calcium_voxels'] > 0).sum()}")
    print(f"Scans without calcium: {(df['calcium_voxels'] == 0).sum()}")

    print(f"\nAgatston category distribution:")
    cat_names = {0: "None (0)", 1: "Mild (1-99)", 2: "Moderate (100-399)", 3: "Severe (≥400)"}
    for cat, count in df["agatston_category"].value_counts().sort_index().items():
        print(f"  {cat_names[cat]}: {count} patients")

    print(f"\nCalcium statistics:")
    print(df[["calcium_voxels", "calcium_pct", "agatston_score"]].describe().round(2))

    print(f"\nVolume shape range:")
    shapes = df["shape"].apply(eval)
    print(f"  Slices: {shapes.apply(lambda s: s[0]).min()} - {shapes.apply(lambda s: s[0]).max()}")
    print(f"  Height: {shapes.apply(lambda s: s[1]).min()} - {shapes.apply(lambda s: s[1]).max()}")
    print(f"  Width:  {shapes.apply(lambda s: s[2]).min()} - {shapes.apply(lambda s: s[2]).max()}")

    df.to_csv("dataset_info.csv", index=False)
    print("\nSaved dataset_info.csv")
