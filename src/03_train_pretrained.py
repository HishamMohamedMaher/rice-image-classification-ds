# Pre-trained MobileNetV2: Stage 1 (Feature Extraction) and Stage 2 (Fine-Tuning)
import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping

# Relative paths
BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "Rice_15k"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
tf.random.set_seed(SEED)
np.random.seed(SEED)


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Using GPU: {gpus}")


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


def build_mobilenet_model(num_classes):
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
    base_model.trainable = False  # Stage 1: Freeze all base layers

    data_aug = models.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
    ], name="data_augmentation")

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = data_aug(inputs)
    x = layers.Lambda(preprocess_input, name="mobilenetv2_preprocess")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="MobileNetV2_Transfer")
    return model, base_model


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

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=class_names, yticklabels=class_names, ax=ax)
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


def plot_pretrained_curves(hist_s1, hist_s2):
    acc = hist_s1["accuracy"] + hist_s2["accuracy"]
    val_acc = hist_s1["val_accuracy"] + hist_s2["val_accuracy"]
    loss = hist_s1["loss"] + hist_s2["loss"]
    val_loss = hist_s1["val_loss"] + hist_s2["val_loss"]
    split_epoch = len(hist_s1["accuracy"]) - 1

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("MobileNetV2: Stage 1 (Feature Extraction) -> Stage 2 (Fine-Tuning)", fontsize=14, fontweight="bold")

    axes[0].plot(acc, label="Train Acc")
    axes[0].plot(val_acc, label="Val Acc")
    axes[0].axvline(x=split_epoch, color="red", linestyle="--", label="Start Fine-Tuning")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.4)

    axes[1].plot(loss, label="Train Loss")
    axes[1].plot(val_loss, label="Val Loss")
    axes[1].axvline(x=split_epoch, color="red", linestyle="--", label="Start Fine-Tuning")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.4)

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "mobilenetv2_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    configure_gpu()
    train_ds, val_ds, test_ds, class_names = load_datasets()
    num_classes = len(class_names)

    model, base_model = build_mobilenet_model(num_classes)

    # Stage 1: Feature Extraction
    print("\n--- Stage 1: Feature Extraction (MobileNetV2 Frozen) ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    es1 = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1)
    hist_s1 = model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=[es1], verbose=1)
    model.save(MODELS_DIR / "mobilenetv2_stage1.h5")
    s1_metrics = evaluate_model(model, test_ds, class_names, "MobileNetV2_Stage1")

    # Stage 2: Fine-Tuning (unfreeze last 30 non-BN layers)
    print("\n--- Stage 2: Fine-Tuning (Unfreeze Last 30 Layers, lr=1e-5) ---")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    for layer in base_model.layers[-30:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    es2 = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1)
    hist_s2 = model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=[es2], verbose=1)
    model.save(MODELS_DIR / "mobilenetv2_stage2.h5")
    s2_metrics = evaluate_model(model, test_ds, class_names, "MobileNetV2_Stage2")

    plot_pretrained_curves(hist_s1.history, hist_s2.history)

    results = {
        "class_names": class_names,
        "stage1": {
            "params": int(model.count_params()),
            "epochs_run": len(hist_s1.history["loss"]),
            "history": {k: [float(v) for v in vals] for k, vals in hist_s1.history.items()},
            "metrics": s1_metrics,
        },
        "stage2": {
            "params": int(model.count_params()),
            "epochs_run": len(hist_s2.history["loss"]),
            "history": {k: [float(v) for v in vals] for k, vals in hist_s2.history.items()},
            "metrics": s2_metrics,
        },
    }
    with open(OUTPUTS_DIR / "pretrained_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved Pre-trained MobileNetV2 results and plots to outputs/!")


if __name__ == "__main__":
    main()
