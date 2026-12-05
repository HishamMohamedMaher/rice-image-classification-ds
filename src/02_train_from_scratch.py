# From-Scratch CNN: Baseline vs Modified model training and evaluation
import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping

# Relative paths
BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "Rice_15k"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
tf.random.set_seed(SEED)
np.random.seed(SEED)


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Using GPU: {gpus}")
    else:
        print("WARNING: No GPU detected, running on CPU.")


def load_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        SPLIT_DIR / "train",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=True,
        seed=SEED,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        SPLIT_DIR / "val",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        SPLIT_DIR / "test",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )
    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names


def build_baseline_cnn(num_classes):
    # Simple 2-block CNN (Baseline)
    model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        layers.Rescaling(1.0 / 255.0),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="Scratch_Baseline_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_modified_cnn(num_classes):
    # Improved 3-block CNN with Flip augmentation, L2, Dropout, and Adam
    data_aug = models.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
    ], name="data_augmentation")

    model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        data_aug,
        layers.Rescaling(1.0 / 255.0),

        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ], name="Scratch_Modified_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_model(model, test_ds, class_names, tag):
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_true_idx = np.argmax(y_true, axis=1)
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred_idx = np.argmax(y_pred_probs, axis=1)

    macro_f1 = float(f1_score(y_true_idx, y_pred_idx, average="macro"))
    report_dict = classification_report(y_true_idx, y_pred_idx, target_names=class_names, output_dict=True)
    report_str = classification_report(y_true_idx, y_pred_idx, target_names=class_names, digits=4)
    cm = confusion_matrix(y_true_idx, y_pred_idx)

    print(f"\n=== {tag} Test Results ===")
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc*100:.2f}% | Macro F1: {macro_f1*100:.2f}%")
    print(report_str)

    # Save Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f"{tag} - Confusion Matrix (Acc: {test_acc*100:.2f}%)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"{tag.lower()}_cm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "macro_f1": macro_f1,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }


def plot_before_after_curves(hist_base, hist_mod):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("From-Scratch CNN: Baseline vs Modified Comparison", fontsize=14, fontweight="bold")

    # Baseline Accuracy
    axes[0, 0].plot(hist_base["accuracy"], label="Train Acc")
    axes[0, 0].plot(hist_base["val_accuracy"], label="Val Acc")
    axes[0, 0].set_title("Baseline CNN - Accuracy")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.4)

    # Baseline Loss
    axes[0, 1].plot(hist_base["loss"], label="Train Loss")
    axes[0, 1].plot(hist_base["val_loss"], label="Val Loss")
    axes[0, 1].set_title("Baseline CNN - Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.4)

    # Modified Accuracy
    axes[1, 0].plot(hist_mod["accuracy"], label="Train Acc")
    axes[1, 0].plot(hist_mod["val_accuracy"], label="Val Acc")
    axes[1, 0].set_title("Modified CNN (3-Block + L2 + Dropout + Adam) - Accuracy")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.4)

    # Modified Loss
    axes[1, 1].plot(hist_mod["loss"], label="Train Loss")
    axes[1, 1].plot(hist_mod["val_loss"], label="Val Loss")
    axes[1, 1].set_title("Modified CNN (3-Block + L2 + Dropout + Adam) - Loss")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Loss")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.4)

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "scratch_comparison_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    configure_gpu()
    train_ds, val_ds, test_ds, class_names = load_datasets()
    num_classes = len(class_names)

    # 1. Train Baseline CNN
    print("\n--- Training From-Scratch Baseline CNN ---")
    baseline_model = build_baseline_cnn(num_classes)
    baseline_model.summary()
    hist_base = baseline_model.fit(train_ds, validation_data=val_ds, epochs=8, verbose=1)
    baseline_model.save(MODELS_DIR / "scratch_baseline.h5")
    base_metrics = evaluate_model(baseline_model, test_ds, class_names, "Scratch_Baseline")

    # 2. Train Modified CNN
    print("\n--- Training From-Scratch Modified CNN ---")
    modified_model = build_modified_cnn(num_classes)
    modified_model.summary()
    early_stop = EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1)
    hist_mod = modified_model.fit(
        train_ds, validation_data=val_ds, epochs=15, callbacks=[early_stop], verbose=1
    )
    modified_model.save(MODELS_DIR / "scratch_modified.h5")
    mod_metrics = evaluate_model(modified_model, test_ds, class_names, "Scratch_Modified")

    plot_before_after_curves(hist_base.history, hist_mod.history)

    results = {
        "class_names": class_names,
        "baseline": {
            "params": int(baseline_model.count_params()),
            "epochs_run": len(hist_base.history["loss"]),
            "history": {k: [float(v) for v in vals] for k, vals in hist_base.history.items()},
            "metrics": base_metrics,
        },
        "modified": {
            "params": int(modified_model.count_params()),
            "epochs_run": len(hist_mod.history["loss"]),
            "history": {k: [float(v) for v in vals] for k, vals in hist_mod.history.items()},
            "metrics": mod_metrics,
        },
    }
    with open(OUTPUTS_DIR / "scratch_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved From-Scratch results and plots to outputs/!")


if __name__ == "__main__":
    main()
