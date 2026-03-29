"""
PrediCT GSoC 2026 - Common Task: Dataset Statistics & Visualization (Yide Hao)
Run this as a script or convert to Jupyter notebook.

Usage:
    python3 statistics.py

Outputs:
    - Console: full dataset statistics
    - fig_agatston_distribution.png
    - fig_calcium_examples.png
    - fig_split_distribution.png
    - fig_volume_stats.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import SimpleITK as sitk
from pathlib import Path
from preprocessing import (
    load_nifti_pair,
    apply_hu_window,
    compute_agatston_score,
    get_agatston_category,
)
from dataset import stratified_split

# ─── Config ────────────────────────────────────────────────────
DATA_DIR = Path("../data_resampled").resolve()
df = pd.read_csv("dataset_info.csv")

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})


#  1. DATASET OVERVIEW

print("=" * 60)
print("  COCA DATASET STATISTICS")
print("=" * 60)

print(f"\n{'─' * 40}")
print(f"  Overview")
print(f"{'─' * 40}")
print(f"  Total scans:            {len(df)}")
print(f"  Scans with calcium:     {(df['calcium_voxels'] > 0).sum()}")
print(f"  Scans without calcium:  {(df['calcium_voxels'] == 0).sum()}")

print(f"\n{'─' * 40}")
print(f"  Agatston Score Distribution")
print(f"{'─' * 40}")
cat_names = {0: "None (0)", 1: "Mild (1-99)", 2: "Moderate (100-399)", 3: "Severe (≥400)"}
for cat in sorted(df["agatston_category"].unique()):
    count = (df["agatston_category"] == cat).sum()
    pct = count / len(df) * 100
    print(f"  {cat_names.get(cat, f'Cat {cat}'):20s}: {count:3d} ({pct:.1f}%)")

print(f"\n{'─' * 40}")
print(f"  Calcium Voxel Statistics")
print(f"{'─' * 40}")
calcium_df = df[df["calcium_voxels"] > 0]
print(f"  Mean calcium voxels:    {calcium_df['calcium_voxels'].mean():.0f}")
print(f"  Median calcium voxels:  {calcium_df['calcium_voxels'].median():.0f}")
print(f"  Max calcium voxels:     {calcium_df['calcium_voxels'].max()}")
print(f"  Mean calcium %:         {calcium_df['calcium_pct'].mean():.4f}%")
print(f"  Median calcium %:       {calcium_df['calcium_pct'].median():.4f}%")

print(f"\n{'─' * 40}")
print(f"  Volume Dimensions")
print(f"{'─' * 40}")
shapes = df["shape"].apply(eval)
print(f"  Slices:  {shapes.apply(lambda s: s[0]).min()} - {shapes.apply(lambda s: s[0]).max()} "
      f"(mean: {shapes.apply(lambda s: s[0]).mean():.0f})")
print(f"  Height:  {shapes.apply(lambda s: s[1]).min()} - {shapes.apply(lambda s: s[1]).max()} "
      f"(mean: {shapes.apply(lambda s: s[1]).mean():.0f})")
print(f"  Width:   {shapes.apply(lambda s: s[2]).min()} - {shapes.apply(lambda s: s[2]).max()} "
      f"(mean: {shapes.apply(lambda s: s[2]).mean():.0f})")



#  2. FIGURE 1: Agatston Score & Calcium Distribution

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# 2a. Agatston category bar chart
cats = df["agatston_category"].value_counts().sort_index()
colors = ["#2ecc71", "#f39c12", "#e74c3c", "#8e44ad"]
bars = axes[0].bar(
    [cat_names.get(i, str(i)) for i in cats.index],
    cats.values,
    color=[colors[i] for i in cats.index],
    edgecolor="black",
    linewidth=0.5,
)
for bar, val in zip(bars, cats.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 str(val), ha="center", va="bottom", fontweight="bold")
axes[0].set_title("Agatston Score Categories")
axes[0].set_ylabel("Number of Scans")
axes[0].tick_params(axis="x", rotation=15)

# 2b. Calcium voxel distribution (log scale, only scans with calcium)
calcium_vals = df[df["calcium_voxels"] > 0]["calcium_voxels"]
axes[1].hist(calcium_vals, bins=30, color="#3498db", edgecolor="black", linewidth=0.5)
axes[1].set_title("Calcium Voxel Count Distribution\n(scans with calcium only)")
axes[1].set_xlabel("Calcium Voxels")
axes[1].set_ylabel("Number of Scans")
axes[1].axvline(calcium_vals.median(), color="red", linestyle="--", label=f"Median: {calcium_vals.median():.0f}")
axes[1].legend()

# 2c. Calcium percentage distribution
calcium_pcts = df[df["calcium_pct"] > 0]["calcium_pct"]
axes[2].hist(calcium_pcts, bins=30, color="#e67e22", edgecolor="black", linewidth=0.5)
axes[2].set_title("Calcium Volume Percentage\n(scans with calcium only)")
axes[2].set_xlabel("Calcium %")
axes[2].set_ylabel("Number of Scans")
axes[2].axvline(calcium_pcts.median(), color="red", linestyle="--", label=f"Median: {calcium_pcts.median():.4f}%")
axes[2].legend()

plt.tight_layout()
plt.savefig("fig_agatston_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved fig_agatston_distribution.png")


#  3. FIGURE 2: Example Slices with Calcium Overlay

# First, find scans with VALID image data (not corrupted from partial download)
valid_calcium_scans = []
for _, row in df[df["calcium_voxels"] > 0].iterrows():
    scan_id = row["scan_id"]
    scan_dir = DATA_DIR / scan_id
    img_file = scan_dir / f"{scan_id}_img.nii.gz"
    if img_file.exists():
        img = sitk.ReadImage(str(img_file))
        vol = sitk.GetArrayFromImage(img)
        hu_range = vol.max() - vol.min()
        if hu_range > 500:  # valid CT has wide HU range
            valid_calcium_scans.append(row)
valid_calcium_df = pd.DataFrame(valid_calcium_scans).sort_values("calcium_voxels")
print(f"Valid scans with calcium for visualization: {len(valid_calcium_df)}")

if len(valid_calcium_df) >= 4:
    indices = np.linspace(0, len(valid_calcium_df) - 1, 4, dtype=int)
    example_scans = valid_calcium_df.iloc[indices]
else:
    example_scans = valid_calcium_df.head(min(4, len(valid_calcium_df)))

n_examples = len(example_scans)
fig, axes = plt.subplots(2, n_examples, figsize=(4 * n_examples, 8))
if n_examples == 1:
    axes = axes.reshape(2, 1)

for col, (_, row) in enumerate(example_scans.iterrows()):
    scan_id = row["scan_id"]
    scan_dir = DATA_DIR / scan_id
    img_file = scan_dir / f"{scan_id}_img.nii.gz"
    seg_file = scan_dir / f"{scan_id}_seg.nii.gz"

    volume, mask, spacing = load_nifti_pair(str(img_file), str(seg_file))
    volume_w = apply_hu_window(volume)

    calcium_per_slice = mask.sum(axis=(1, 2))
    # Find best slice, but skip padding slices (constant HU value)
    for candidate in np.argsort(calcium_per_slice)[::-1]:
        slice_data = volume_w[candidate]
        if slice_data.max() - slice_data.min() > 0.1:  # not a padding slice
            best_slice = candidate
            break
    else:
        best_slice = volume_w.shape[0] // 2  # fallback to middlepython3 statistics.py

    img_slice = volume_w[best_slice]
    msk_slice = mask[best_slice]

    axes[0, col].imshow(img_slice, cmap="gray", vmin=0, vmax=1)
    axes[0, col].set_title(f"Patient {row['patient_id']}\nSlice {best_slice}", fontsize=10)
    axes[0, col].axis("off")

    axes[1, col].imshow(img_slice, cmap="gray", vmin=0, vmax=1)
    if msk_slice.sum() > 0:
        overlay = np.ma.masked_where(msk_slice == 0, msk_slice)
        axes[1, col].imshow(overlay, cmap="Reds", alpha=0.7, vmin=0, vmax=1)
    calcium_count = int(msk_slice.sum())
    axes[1, col].set_title(f"Calcium: {calcium_count} voxels", fontsize=10)
    axes[1, col].axis("off")

axes[0, 0].set_ylabel("CT Image", fontsize=12, fontweight="bold")
axes[1, 0].set_ylabel("+ Calcium Overlay", fontsize=12, fontweight="bold")

plt.suptitle("Example Scans with Calcium Overlay", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("fig_calcium_examples.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig_calcium_examples.png")



#  4. FIGURE 3: Train/Val/Test Split Distribution

train_ids, val_ids, test_ids = stratified_split(df)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

for ax, (name, ids) in zip(axes, [("Train", train_ids), ("Val", val_ids), ("Test", test_ids)]):
    subset = df[df["scan_id"].isin(ids)]

    # Calcium vs no-calcium bar chart
    has_cal = (subset["calcium_voxels"] > 0).sum()
    no_cal = (subset["calcium_voxels"] == 0).sum()
    bars = ax.bar(
        ["With Calcium", "No Calcium"],
        [has_cal, no_cal],
        color=["#e74c3c", "#2ecc71"],
        edgecolor="black",
        linewidth=0.5,
    )
    for bar, val in zip(bars, [has_cal, no_cal]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(val), ha="center", va="bottom", fontweight="bold")
    ax.set_title(f"{name} Set (n={len(subset)})")
    ax.set_ylabel("Number of Scans")

plt.suptitle("Stratified Train/Val/Test Split", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_split_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig_split_distribution.png")


#  5. FIGURE 4: Volume Shape & Slice Statistics

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# 5a. Number of slices per scan
n_slices = shapes.apply(lambda s: s[0])
axes[0].hist(n_slices, bins=20, color="#9b59b6", edgecolor="black", linewidth=0.5)
axes[0].axvline(n_slices.mean(), color="red", linestyle="--", label=f"Mean: {n_slices.mean():.0f}")
axes[0].set_title("Slices per Scan")
axes[0].set_xlabel("Number of Slices")
axes[0].set_ylabel("Number of Scans")
axes[0].legend()

# 5b. Positive slices (containing calcium) per scan
pos_slices = []
for _, row in df.iterrows():
    scan_id = row["scan_id"]
    seg_file = DATA_DIR / scan_id / f"{scan_id}_seg.nii.gz"
    if seg_file.exists():
        seg = sitk.ReadImage(str(seg_file))
        mask = sitk.GetArrayFromImage(seg)
        n_pos = int((mask.sum(axis=(1, 2)) > 0).sum())
        pos_slices.append(n_pos)
    else:
        pos_slices.append(0)

df["positive_slices"] = pos_slices
axes[1].hist(df[df["positive_slices"] > 0]["positive_slices"], bins=20,
             color="#e74c3c", edgecolor="black", linewidth=0.5)
axes[1].set_title("Calcium-Positive Slices per Scan\n(scans with calcium only)")
axes[1].set_xlabel("Number of Positive Slices")
axes[1].set_ylabel("Number of Scans")
mean_pos = df[df["positive_slices"] > 0]["positive_slices"].mean()
axes[1].axvline(mean_pos, color="blue", linestyle="--", label=f"Mean: {mean_pos:.1f}")
axes[1].legend()

# 5c. Class imbalance visualization
total_voxels = shapes.apply(lambda s: s[0] * s[1] * s[2]).sum()
total_calcium = df["calcium_voxels"].sum()
total_background = total_voxels - total_calcium
calcium_pct = total_calcium / total_voxels * 100
bg_pct = 100 - calcium_pct

axes[2].bar(
    ["Background", "Calcium"],
    [bg_pct, calcium_pct],
    color=["#bdc3c7", "#e74c3c"],
    edgecolor="black",
    linewidth=0.5,
)
axes[2].set_title("Global Class Imbalance")
axes[2].set_ylabel("Percentage of Total Voxels")
axes[2].text(0, bg_pct + 0.5, f"{bg_pct:.2f}%", ha="center", fontweight="bold")
axes[2].text(1, calcium_pct + 0.5, f"{calcium_pct:.4f}%", ha="center", fontweight="bold", color="red")

plt.tight_layout()
plt.savefig("fig_volume_stats.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig_volume_stats.png")


#  6. PRINT FINAL SUMMARY


print(f"\n{'=' * 60}")
print(f"  SUMMARY")
print(f"{'=' * 60}")
print(f"  Total scans:                {len(df)}")
print(f"  With calcium:               {(df['calcium_voxels'] > 0).sum()} ({(df['calcium_voxels'] > 0).mean()*100:.1f}%)")
print(f"  Without calcium:            {(df['calcium_voxels'] == 0).sum()} ({(df['calcium_voxels'] == 0).mean()*100:.1f}%)")
print(f"  Global calcium voxel %:     {calcium_pct:.4f}%")
print(f"  Mean positive slices/scan:  {mean_pos:.1f}")
print(f"  Train/Val/Test:             {len(train_ids)}/{len(val_ids)}/{len(test_ids)}")
print(f"  Volume shape range:         ({n_slices.min()}-{n_slices.max()}, "
      f"{shapes.apply(lambda s: s[1]).min()}-{shapes.apply(lambda s: s[1]).max()}, "
      f"{shapes.apply(lambda s: s[2]).min()}-{shapes.apply(lambda s: s[2]).max()})")

# Save updated CSV with positive_slices column
df.to_csv("dataset_info.csv", index=False)
print(f"\nUpdated dataset_info.csv")
print(f"\nAll figures saved. Done!")
