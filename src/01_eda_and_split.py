# EDA, Sample Visualization, and Stratified Train/Val/Test Split (15,000 images)
import json
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# Relative paths from project root (DS_Project/)
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "Rice_Image_Dataset"
SPLIT_DATA_DIR = BASE_DIR / "data" / "Rice_15k"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLES_PER_CLASS = 3000  # 3000 * 5 = 15,000 images total
random.seed(SEED)
np.random.seed(SEED)


def main():
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {RAW_DATA_DIR}")

    classes = sorted([d.name for d in RAW_DATA_DIR.iterdir() if d.is_dir()])
    print(f"Found {len(classes)} classes: {classes}")

    raw_counts = {}
    all_selected_paths = []
    all_selected_labels = []
    resolutions = set()
    modes = set()

    for cls in classes:
        cls_dir = RAW_DATA_DIR / cls
        imgs = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        raw_counts[cls] = len(imgs)

        # Sample a balanced subset of 3,000 images per class
        rng = random.Random(SEED)
        chosen = rng.sample(imgs, SAMPLES_PER_CLASS)
        all_selected_paths.extend(chosen)
        all_selected_labels.extend([cls] * len(chosen))

        # Inspect resolution & color mode of all selected images in this class
        for p in chosen:
            with Image.open(p) as im:
                resolutions.add(im.size)
                modes.add(im.mode)

    print("Raw counts per class:", raw_counts)
    print(f"Selected subset total: {len(all_selected_paths)} images ({SAMPLES_PER_CLASS}/class)")
    print(f"Image resolutions (W, H): {resolutions}, Color modes: {modes}")

    # 1. Save Sample of Data figure (2 rows x 5 cols: 2 samples per class)
    fig, axes = plt.subplots(2, len(classes), figsize=(15, 6))
    fig.suptitle("Sample of Rice Image Dataset (5 Classes)", fontsize=15, fontweight="bold")
    for col, cls in enumerate(classes):
        cls_imgs = [p for p, lbl in zip(all_selected_paths, all_selected_labels) if lbl == cls][:2]
        for row in range(2):
            with Image.open(cls_imgs[row]) as im:
                axes[row, col].imshow(im)
                axes[row, col].set_title(f"{cls}\n{im.size[0]}x{im.size[1]} ({im.mode})", fontsize=10)
                axes[row, col].axis("off")
    plt.tight_layout()
    sample_fig_path = OUTPUTS_DIR / "sample_of_data.png"
    plt.savefig(sample_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sample figure -> {sample_fig_path}")

    # 2. Stratified Split: 70% Train, 15% Validation, 15% Test
    X_train, X_temp, y_train, y_temp = train_test_split(
        all_selected_paths,
        all_selected_labels,
        test_size=0.30,
        stratify=all_selected_labels,
        shuffle=True,
        random_state=SEED,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        shuffle=True,
        random_state=SEED,
    )

    splits = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }

    if SPLIT_DATA_DIR.exists():
        print(f"Split directory already exists at {SPLIT_DATA_DIR}; skipping file copy.")
    else:
        print(f"Creating stratified split directories at {SPLIT_DATA_DIR}...")
        for split_name, (paths, labels) in splits.items():
            for cls in classes:
                (SPLIT_DATA_DIR / split_name / cls).mkdir(parents=True, exist_ok=True)
            for src_path, lbl in zip(paths, labels):
                dst_path = SPLIT_DATA_DIR / split_name / lbl / src_path.name
                shutil.copy2(src_path, dst_path)

    # Verify exact counts per split and class
    split_counts = {}
    for split_name in ["train", "val", "test"]:
        split_counts[split_name] = {}
        for cls in classes:
            cnt = len(list((SPLIT_DATA_DIR / split_name / cls).glob("*")))
            split_counts[split_name][cls] = cnt
    print("Split counts:", json.dumps(split_counts, indent=2))

    # 3. Save Class Distribution Chart
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(classes))
    width = 0.25
    train_vals = [split_counts["train"][c] for c in classes]
    val_vals = [split_counts["val"][c] for c in classes]
    test_vals = [split_counts["test"][c] for c in classes]

    ax.bar(x - width, train_vals, width, label="Train (70% = 10,500)")
    ax.bar(x, val_vals, width, label="Validation (15% = 2,250)")
    ax.bar(x + width, test_vals, width, label="Test (15% = 2,250)")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=11)
    ax.set_ylabel("Number of Images")
    ax.set_title("Stratified Dataset Distribution Across Train / Validation / Test (15,000 Total)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    dist_fig_path = OUTPUTS_DIR / "class_distribution.png"
    plt.savefig(dist_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved distribution figure -> {dist_fig_path}")

    # Save EDA summary JSON for documentation & PPT
    eda_summary = {
        "raw_total": sum(raw_counts.values()),
        "raw_counts": raw_counts,
        "selected_total": len(all_selected_paths),
        "samples_per_class": SAMPLES_PER_CLASS,
        "classes": classes,
        "resolutions": [list(r) for r in resolutions],
        "color_modes": list(modes),
        "split_counts": split_counts,
    }
    with open(OUTPUTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)
    print("EDA and Stratified Split completed successfully!")


if __name__ == "__main__":
    main()
