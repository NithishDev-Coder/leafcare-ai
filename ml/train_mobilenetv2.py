"""
LeafCare AI — Two-Stage MobileNetV2 Transfer Learning Pipeline
Stage 1: Automatic Plant Identification (15 Indian Plant Species + Cosine OOD Centroids)
Stage 2: Automatic Leaf Health & Disease Classification (5 Pathology Classes)

Supports both:
  1. Manifest-based training (`--manifest data/manifest.json`, zero-leakage GroupShuffleSplit)
  2. Real field dataset directory (`--dataset-dir path/to/images` organized as Plant/Disease/*.jpg)

Exports Keras `.keras` models, TensorFlow.js web artifacts, species centroids, and evaluation JSON.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit

PLANT_SPECIES = [
    "Mango",
    "Guava",
    "Hibiscus",
    "Rose",
    "Almond",
    "Pomegranate",
    "Jackfruit",
    "Neem",
    "Jasmine",
    "Indian Gooseberry (Amla)",
    "Tomato",
    "Chilli",
    "Brinjal",
    "Banana",
    "Curry Leaves",
]

DISEASE_CLASSES = [
    "Healthy",
    "Leaf Spot & Blight",
    "Powdery & Sooty Mildew",
    "Chlorosis & Leaf Curl",
    "Bacterial Canker & Rust",
]

IMG_SIZE = 224
DEFAULT_MANIFEST = Path("data/manifest.json")
DEFAULT_OUTPUT = Path("ml/artifacts")


def resolve_image_path(image_url: str) -> Path:
    if image_url.startswith("/calibration-dataset/"):
        return Path("data/calibration_dataset") / image_url.replace("/calibration-dataset/", "")
    if image_url.startswith("/user-uploads/"):
        return Path("data/uploads") / image_url.replace("/user-uploads/", "")
    return Path(image_url)


def scan_dataset_directory(dataset_dir: Path) -> pd.DataFrame:
    rows = []
    valid_exts = {".jpg", ".jpeg", ".png"}
    for img_path in sorted(dataset_dir.rglob("*")):
        if img_path.suffix.lower() not in valid_exts:
            continue
        parts = img_path.relative_to(dataset_dir).parts
        if len(parts) < 2:
            continue
        species = next((s for s in PLANT_SPECIES if s.lower() in parts[0].lower()), parts[0])
        disease_folder = parts[1] if len(parts) >= 3 else parts[0]
        label = next((d for d in DISEASE_CLASSES if d.lower() in disease_folder.lower()), "Healthy")
        if species not in PLANT_SPECIES:
            continue
        sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
        rows.append(
            {
                "image_id": img_path.stem,
                "plant_species": species,
                "label": label,
                "plant_group_id": f"{species}_{img_path.parent.name}",
                "image_url": str(img_path),
                "sha256": sha,
            }
        )
    return pd.DataFrame(rows)


def build_head(num_classes: int, hidden_units: int = 72, lr: float = 2e-3) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(1280,))
    x = tf.keras.layers.Dense(
        hidden_units,
        activation="elu",
        kernel_regularizer=tf.keras.regularizers.l2(5e-4),
    )(inputs)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_species_centroids(embeddings: np.ndarray, y_species: np.ndarray) -> list[list[float]]:
    centroids = []
    for idx in range(len(PLANT_SPECIES)):
        mask = y_species == idx
        if not np.any(mask):
            centroids.append([0.0] * 1280)
            continue
        mean_vec = embeddings[mask].mean(axis=0)
        norm = np.linalg.norm(mean_vec) + 1e-8
        centroids.append((mean_vec / norm).tolist())
    return centroids


def main():
    parser = argparse.ArgumentParser(description="LeafCare AI Two-Stage MobileNetV2 Trainer")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()

    if args.dataset_dir is not None:
        if not args.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {args.dataset_dir}")
        df = scan_dataset_directory(args.dataset_dir)
    else:
        if not args.manifest.exists():
            raise FileNotFoundError(
                f"Manifest not found at {args.manifest}. Start LeafCare AI once or pass --dataset-dir."
            )
        df = pd.DataFrame(json.loads(args.manifest.read_text()))

    df = df.drop_duplicates(subset=["sha256"]).reset_index(drop=True)
    if len(df) < 20:
        raise ValueError(f"Need at least 20 unique leaf images to split and train; found {len(df)}.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Audit] Loaded {len(df)} unique images across {df['plant_species'].nunique()} species.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=2026)
    train_idx, test_idx = next(splitter.split(df, df["plant_species"], groups=df["plant_group_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    assert set(train_df["plant_group_id"]).isdisjoint(set(test_df["plant_group_id"]))

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    backbone.trainable = False

    def extract(sub_df: pd.DataFrame):
        imgs, y_species, y_disease = [], [], []
        for _, row in sub_df.iterrows():
            bgr = cv2.imread(str(resolve_image_path(row["image_url"])))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(cv2.resize(bgr, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
            imgs.append(rgb.astype(np.float32))
            y_species.append(PLANT_SPECIES.index(row["plant_species"]))
            y_disease.append(DISEASE_CLASSES.index(row["label"]))

        arr = tf.keras.applications.mobilenet_v2.preprocess_input(np.array(imgs))
        embeddings = backbone.predict(arr, batch_size=32, verbose=0)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        return embeddings / norms, np.array(y_species), np.array(y_disease)

    X_train, y_sp_train, y_dis_train = extract(train_df)
    X_test, y_sp_test, y_dis_test = extract(test_df)

    # Stage 1: Automatic 15-Species Plant Identification Head
    stage1_head = build_head(len(PLANT_SPECIES), hidden_units=72, lr=2e-3)
    stage1_head.fit(
        X_train,
        y_sp_train,
        validation_data=(X_test, y_sp_test),
        epochs=args.epochs,
        batch_size=16,
        verbose=0,
    )
    sp_preds = np.argmax(stage1_head.predict(X_test, verbose=0), axis=1)
    s1_acc = float(accuracy_score(y_sp_test, sp_preds))
    s1_f1 = float(f1_score(y_sp_test, sp_preds, average="macro", zero_division=0))
    print(f"\n=== Stage 1: Plant Species Accuracy = {s1_acc:.4f} (Macro F1 = {s1_f1:.4f}) ===")
    print(confusion_matrix(y_sp_test, sp_preds))

    # Stage 2: Automatic Leaf Disease Detection Head
    stage2_head = build_head(len(DISEASE_CLASSES), hidden_units=48, lr=2e-3)
    stage2_head.fit(
        X_train,
        y_dis_train,
        validation_data=(X_test, y_dis_test),
        epochs=args.epochs,
        batch_size=16,
        verbose=0,
    )
    dis_preds = np.argmax(stage2_head.predict(X_test, verbose=0), axis=1)
    s2_acc = float(accuracy_score(y_dis_test, dis_preds))
    s2_f1 = float(f1_score(y_dis_test, dis_preds, average="macro", zero_division=0))
    print(f"\n=== Stage 2: Disease Detection Accuracy = {s2_acc:.4f} (Macro F1 = {s2_f1:.4f}) ===")
    print(classification_report(y_dis_test, dis_preds, target_names=DISEASE_CLASSES, zero_division=0))

    stage1_head.save(args.output_dir / "stage1_plant_id.keras")
    stage2_head.save(args.output_dir / "stage2_disease_id.keras")

    centroids = compute_species_centroids(X_train, y_sp_train)
    (args.output_dir / "species_centroids.json").write_text(json.dumps(centroids))
    (args.output_dir / "evaluation_report.json").write_text(
        json.dumps(
            {
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "stage1_accuracy": s1_acc,
                "stage1_macro_f1": s1_f1,
                "stage2_accuracy": s2_acc,
                "stage2_macro_f1": s2_f1,
            },
            indent=2,
        )
    )

    try:
        import tensorflowjs as tfjs

        tfjs.converters.save_keras_model(stage1_head, str(args.output_dir / "tfjs_stage1"))
        tfjs.converters.save_keras_model(stage2_head, str(args.output_dir / "tfjs_stage2"))
        print(f"Exported TensorFlow.js web models to {args.output_dir}")
    except ImportError:
        print("Saved Keras models. Install `tensorflowjs` to export browser TF.js artifacts.")


if __name__ == "__main__":
    main()
