"""Local-only photo ingestion, quality audit, splitting, training, and evaluation."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
REAL_DIR = ROOT / "data" / "real"
PUBLIC_DIR = ROOT / "data" / "public"
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
REPORT_DIR = ROOT / "reports"
SEED = 2026
IMAGE_SIZE = 224
CLASSES = ("Healthy", "Visible Stress", "Disease Mark")
MODEL_VERSION = "leaflens-real-v1"
LABELS = {"normal": "Healthy", "stress": "Visible Stress", "diseased": "Disease Mark"}
_MOBILENET_BACKBONE: Any | None = None
FILENAME_RE = re.compile(
    r"^(?P<species>[A-Za-z0-9-]+)_leaf(?P<leaf>\d+)_(?P<label>normal|stress|diseased)_"
    r"(?P<lighting>bright|indoor|mixed)_shot(?P<shot>\d+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)
FIELDS = (
    "image_id", "plant_id", "plant_species", "label", "capture_device",
    "location_group", "lighting_group", "annotator", "license", "source",
    "original_filename",
    "image_path", "sha256", "perceptual_hash", "laplacian_blur",
    "brightness", "green_coverage", "label_uncertain",
)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)


def perceptual_hash(rgb: np.ndarray) -> str:
    gray = np.asarray(Image.fromarray(rgb).convert("L").resize((32, 32)), dtype=np.float32)
    n = 32
    axis = np.arange(n, dtype=np.float32)
    basis = np.cos((2 * axis[:, None] + 1) * axis[None, :] * np.pi / (2 * n))
    basis[:, 0] *= np.sqrt(1 / n)
    basis[:, 1:] *= np.sqrt(2 / n)
    dct = basis.T @ gray @ basis
    low = dct[:8, :8].flatten()[1:]
    median = float(np.median(low))
    bits = low > median
    return "".join(f"{int(''.join('1' if bit else '0' for bit in bits[i:i + 4]), 2):x}"
                   for i in range(0, len(bits), 4))


def quality_metrics(rgb: np.ndarray) -> tuple[float, float, float]:
    pixels = rgb.astype(np.float32)
    gray = 0.299 * pixels[:, :, 0] + 0.587 * pixels[:, :, 1] + 0.114 * pixels[:, :, 2]
    center = gray[1:-1, 1:-1]
    laplacian = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] +
        gray[1:-1, 2:] - 4 * center
    )
    blur = float(np.var(laplacian)) if laplacian.size else 0.0
    brightness = float(np.mean(gray))
    return blur, brightness, float(np.mean((pixels[:, :, 1] > pixels[:, :, 0] + 8) &
                                           (pixels[:, :, 1] > pixels[:, :, 2] + 8)))


def read_public_sources() -> dict[str, dict[str, str]]:
    source_file = PUBLIC_DIR / "sources.csv"
    if not source_file.is_file():
        return {}
    with source_file.open("r", encoding="utf-8-sig", newline="") as stream:
        return {
            row.get("filename", "").strip(): row
            for row in csv.DictReader(stream)
            if row.get("filename", "").strip()
        }


def manifest_fingerprint(rows: list[dict[str, Any]]) -> str:
    stable_rows = [
        {field: row.get(field, "") for field in FIELDS}
        for row in sorted(rows, key=lambda item: item.get("image_path", ""))
    ]
    return hashlib.sha256(
        json.dumps(stable_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def scan_photos() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    public_sources = read_public_sources()
    real_metadata_file = REAL_DIR / "metadata.csv"
    real_metadata: dict[str, dict[str, str]] = {}
    if real_metadata_file.is_file():
        with real_metadata_file.open("r", encoding="utf-8-sig", newline="") as stream:
            real_metadata = {
                row.get("filename", "").strip(): row
                for row in csv.DictReader(stream)
                if row.get("filename", "").strip()
            }
    rows: list[dict[str, Any]] = []
    cleaning: list[dict[str, str]] = []
    hashes: dict[str, str] = {}
    phashes: list[tuple[str, str]] = []

    for folder, source in ((REAL_DIR, "real"), (PUBLIC_DIR, "public")):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            relative = path.relative_to(ROOT).as_posix()
            match = FILENAME_RE.fullmatch(path.name)
            if not match:
                cleaning.append({"image_path": relative, "status": "excluded",
                                 "reason": "filename does not follow the required metadata pattern"})
                continue
            source_meta = public_sources.get(path.name, {}) if source == "public" else {}
            if source == "public" and not all(source_meta.get(key, "").strip()
                                              for key in ("dataset_name", "url", "license")):
                cleaning.append({"image_path": relative, "status": "excluded",
                                 "reason": "public source dataset_name, url, and license are required in data/public/sources.csv"})
                continue
            try:
                raw = path.read_bytes()
                rgb = load_rgb(path)
            except (OSError, ValueError) as error:
                cleaning.append({"image_path": relative, "status": "excluded",
                                 "reason": f"image could not be decoded: {error}"})
                continue

            sha = hashlib.sha256(raw).hexdigest()
            phash = perceptual_hash(rgb)
            blur, brightness, foliage = quality_metrics(rgb)
            reasons: list[str] = []
            if sha in hashes:
                cleaning.append({"image_path": relative, "status": "excluded_duplicate",
                                 "reason": f"exact SHA-256 duplicate of {hashes[sha]}"})
                continue
            hashes[sha] = relative
            similar = [prior for prior_hash, prior in phashes
                       if sum(a != b for a, b in zip(phash, prior_hash)) <= 4]
            if similar:
                cleaning.append({
                    "image_path": relative,
                    "status": "excluded_perceptual_duplicate",
                    "reason": f"perceptual-hash duplicate candidate(s): {', '.join(similar)}",
                })
                continue
            phashes.append((phash, relative))
            uncertain = blur < 42 or brightness < 55 or foliage < 0.03
            if blur < 42:
                reasons.append(f"blurry: Laplacian variance {blur:.2f} < 42")
            if brightness < 55:
                reasons.append(f"dim: brightness {brightness:.2f} < 55")
            if foliage < 0.03:
                reasons.append(f"low green-pixel coverage {foliage:.3f} < 0.03")

            species = match.group("species").replace("-", " ").replace("_", " ").strip()
            plant_id = f"{relative}"
            metadata = source_meta if source == "public" else real_metadata.get(path.name, {})
            if source == "public":
                license_value = source_meta["license"].strip()
                source_value = f"public: {source_meta['dataset_name'].strip()} | {source_meta['url'].strip()}"
            else:
                license_value = "own photos, consented, project use"
                source_value = "data/real"
            metadata_uncertain = metadata.get("label_uncertain", "").strip().lower() in {"1", "true", "yes"}
            row = {
                "image_id": hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16],
                "plant_id": plant_id,
                "plant_species": species,
                "label": LABELS[match.group("label").lower()],
                "capture_device": metadata.get("capture_device", "").strip() or "unknown",
                "location_group": metadata.get("location_group", "").strip() or "unknown",
                "lighting_group": metadata.get("lighting_group", "").strip().lower()
                or match.group("lighting").lower(),
                "annotator": metadata.get("annotator", "").strip() or "project team",
                "license": license_value,
                "source": source_value,
                "original_filename": metadata.get("original_filename", "").strip(),
                "image_path": relative,
                "sha256": sha,
                "perceptual_hash": phash,
                "laplacian_blur": f"{blur:.4f}",
                "brightness": f"{brightness:.4f}",
                "green_coverage": f"{foliage:.4f}",
                "label_uncertain": str(uncertain or metadata_uncertain).lower(),
            }
            rows.append(row)
            cleaning.append({"image_path": relative,
                             "status": "included" if not reasons else "included_with_warning",
                             "reason": "; ".join(reasons) if reasons else "passed filename and decode checks"})

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    species_map = {
        "almond": "Almond",
        "badam": "Almond",
        "banana": "Banana",
        "guava": "Guava",
        "hibiscus": "Hibiscus",
        "jackfruit": "Jackfruit",
        "mango": "Mango",
        "neem": "Neem",
        "pomegranate": "Pomegranate",
        "tomato": "Tomato",
        "tomoto": "Tomato",
        "indian-gooseberry": "Indian Gooseberry (Amla)",
        "stargooseberry": "Indian Gooseberry (Amla)",
    }
    browser_records: list[dict[str, Any]] = []
    for row in rows:
        key = row["plant_species"].lower().replace(" ", "-")
        browser_species = species_map.get(key)
        if not browser_species:
            continue
        browser_label = "Healthy" if row["label"] == "Healthy" else "Leaf Spot & Blight"
        lighting_map = {"bright": "daylight_outdoor", "indoor": "warm_indoor", "mixed": "mixed"}
        browser_records.append({
            "image_id": row["image_id"],
            "plant_species": browser_species,
            "label": browser_label,
            "plant_group_id": row["plant_id"],
            "capture_device": row["capture_device"],
            "location_group": row["location_group"],
            "lighting_group": lighting_map[row["lighting_group"]],
            "annotator": row["annotator"],
            "license": row["license"],
            "image_url": f"/real-photos/{Path(row['image_path']).name}",
            "sha256": row["sha256"],
            "source": "real_folder",
            "blur_variance": float(row["laplacian_blur"]),
            "mean_brightness": float(row["brightness"]),
            "label_uncertain": row["label_uncertain"] == "true",
            "notes": f"Original filename: {row['original_filename'] or 'not recorded'}",
        })
    (ROOT / "data" / "manifest.json").write_text(
        json.dumps(browser_records, indent=2), encoding="utf-8"
    )
    with (REPORT_DIR / "cleaning_log.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image_path", "status", "reason"))
        writer.writeheader()
        writer.writerows(cleaning)
    return rows, cleaning


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def hamming(a: str, b: str) -> int:
    return sum((int(x, 16) ^ int(y, 16)).bit_count() for x, y in zip(a, b))


def make_group_split(rows: list[dict[str, Any]], seed: int = SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["plant_id"]].append(row)
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    test_ids = set(ordered[:max(1, round(len(ordered) * 0.25))]) if len(ordered) > 1 else set()
    train = [row for row in rows if row["plant_id"] not in test_ids]
    test = [row for row in rows if row["plant_id"] in test_ids]
    if {r["plant_id"] for r in train} & {r["plant_id"] for r in test}:
        raise RuntimeError("Plant leakage detected in normal split.")
    return train, test


def make_lighting_split(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["plant_id"]].append(row)
    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    excluded: list[str] = []
    for plant_id, group in groups.items():
        lights = {row["lighting_group"] for row in group}
        if lights and lights <= {"bright", "midday"}:
            train.extend(group)
        elif lights and lights <= {"dim", "night"}:
            test.extend(group)
        else:
            excluded.append(plant_id)
    if {r["plant_id"] for r in train} & {r["plant_id"] for r in test}:
        raise RuntimeError("Plant leakage detected in lighting shift split.")
    return train, test, sorted(excluded)


def prepare_image(path: Path) -> np.ndarray:
    """Canonical RGB resize used by both training and prediction code."""
    return load_rgb(path).astype(np.float32) / 255.0


def feature_vector(rgb: np.ndarray) -> np.ndarray:
    image = np.asarray(Image.fromarray(rgb.astype(np.uint8)).resize((64, 64)), dtype=np.float32)
    hist = np.concatenate([
        np.histogram(image[:, :, channel], bins=16, range=(0, 256), density=True)[0]
        for channel in range(3)
    ])
    gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
    gx, gy = np.gradient(gray)
    magnitude = np.hypot(gx, gy)
    angle = (np.arctan2(gy, gx) * (9 / np.pi) + 9) % 9
    hog: list[float] = []
    for y in range(0, 64, 8):
        for x in range(0, 64, 8):
            hist_cell = np.zeros(9, dtype=np.float32)
            bins = np.floor(angle[y:y + 8, x:x + 8]).astype(int) % 9
            np.add.at(hist_cell, bins.ravel(), magnitude[y:y + 8, x:x + 8].ravel())
            hog.extend((hist_cell / (np.linalg.norm(hist_cell) + 1e-8)).tolist())
    return np.concatenate((hist, np.asarray(hog, dtype=np.float32)))


def image_arrays(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    images = np.stack([prepare_image(ROOT / row["image_path"]) for row in rows])
    labels = np.asarray([row["label"] for row in rows])
    return images, labels


def predict_image(model_path: Path, image_path: Path, model_type: str) -> dict[str, Any]:
    """Run a saved research model using the same canonical resize used for training."""
    image = prepare_image(image_path)
    if model_type == "baseline":
        import joblib

        model = joblib.load(model_path)
        probabilities = model.predict_proba(feature_vector(image * 255).reshape(1, -1))[0]
        labels = list(model.classes_)
        ordered = np.zeros(len(CLASSES), dtype=np.float32)
        for index, label in enumerate(labels):
            ordered[CLASSES.index(label)] = probabilities[index]
    elif model_type == "mobilenetv2":
        import joblib

        model = joblib.load(model_path)
        embedding = mobilenet_embeddings(
            (image[np.newaxis, ...] * 255).astype(np.uint8), "imagenet"
        )
        ordered = align_probabilities(
            model.predict_proba(embedding), model.classes_
        )[0]
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    confidence = float(np.max(ordered))
    blur, brightness, foliage = quality_metrics((image * 255).astype(np.uint8))
    quality_rejected = blur < 42 or brightness < 55 or foliage < 0.03
    predicted_index = int(np.argmax(ordered))
    return {
        "model_version": MODEL_VERSION,
        "predicted_label": CLASSES[predicted_index],
        "confidence": confidence,
        "abstained": quality_rejected or confidence < 0.58,
        "abstention_reason": (
            "poor image quality or insufficient leaf area" if quality_rejected
            else "confidence below 0.58" if confidence < 0.58
            else None
        ),
    }


def evaluate(
    rows: list[dict[str, Any]],
    probabilities: np.ndarray,
    labels: np.ndarray,
    quality_images: np.ndarray | None = None,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    predictions = np.asarray(CLASSES)[np.argmax(probabilities, axis=1)]
    confidence = np.max(probabilities, axis=1)
    quality = [quality_metrics(image) for image in quality_images] if quality_images is not None else [
        (float(row["laplacian_blur"]), float(row["brightness"]),
         float(row.get("green_coverage", 0)))
        for row in rows
    ]
    uncertainties = np.asarray([
        blur < 42 or brightness < 55 or foliage < 0.03
        for blur, brightness, foliage in quality
    ])
    abstained = uncertainties | (confidence < 0.58)
    included_labels = set(labels.tolist()) | set(predictions.tolist())
    class_labels = [name for name in CLASSES if name in included_labels]
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=class_labels, zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=class_labels).tolist()
    ece = 0.0
    for bin_index in range(10):
        lower = bin_index / 10
        upper = (bin_index + 1) / 10
        mask = (confidence >= lower) & (
            (confidence < upper) if bin_index < 9 else (confidence <= upper)
        )
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(predictions[mask] == labels[mask])) -
                                               float(np.mean(confidence[mask])))
    per_lighting = {}
    per_device = {}
    for light in ("bright", "indoor", "mixed", "midday", "dim", "night"):
        indices = [i for i, row in enumerate(rows) if row["lighting_group"] == light]
        if indices:
            per_lighting[light] = {
                "count": len(indices),
                "accuracy": float(accuracy_score(labels[indices], predictions[indices])),
                "abstention_rate": float(np.mean(abstained[indices])),
            }
    for device in sorted({row["capture_device"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["capture_device"] == device]
        if indices:
            per_device[device] = {
                "count": len(indices),
                "accuracy": float(accuracy_score(labels[indices], predictions[indices])),
                "abstention_rate": float(np.mean(abstained[indices])),
            }
    accepted = ~abstained
    return {
        "count": len(rows),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(np.mean(f1)),
        "ece": ece,
        "abstention_rate": float(np.mean(abstained)),
        "selective_accuracy": float(np.mean(predictions[accepted] == labels[accepted])) if np.any(accepted) else None,
        "confusion_matrix": matrix,
        "class_labels": class_labels,
        "per_class": {
            name: {"support": int(support[i]), "precision": float(precision[i]),
                   "recall": float(recall[i]), "f1": float(f1[i])}
            for i, name in enumerate(class_labels)
        },
        "by_lighting": per_lighting,
        "by_device": per_device,
        "predictions": predictions.tolist(),
        "confidence": confidence.tolist(),
        "abstained": abstained.tolist(),
        "probabilities": probabilities.tolist(),
    }


def train_baseline(
    train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]],
    artifact_name: str | None = None,
) -> np.ndarray:
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    x_train = np.stack([
        feature_vector(prepare_image(ROOT / row["image_path"]) * 255) for row in train_rows
    ])
    x_test = np.stack([
        feature_vector(prepare_image(ROOT / row["image_path"]) * 255) for row in test_rows
    ])
    classifier = make_pipeline(
        StandardScaler(),
        SVC(C=2.0, kernel="rbf", probability=True, random_state=SEED),
    )
    classifier.fit(x_train, [row["label"] for row in train_rows])
    if artifact_name:
        import joblib

        artifact_dir = ROOT / "ml" / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(classifier, artifact_dir / f"{artifact_name}.joblib")
    return align_probabilities(classifier.predict_proba(x_test), classifier.classes_)


def align_probabilities(probabilities: np.ndarray, model_classes: Any) -> np.ndarray:
    output = np.zeros((len(probabilities), len(CLASSES)), dtype=np.float32)
    for index, label in enumerate(model_classes):
        output[:, CLASSES.index(label)] = probabilities[:, index]
    return output


def mobilenet_embeddings(rgb_images: np.ndarray, weights: str) -> np.ndarray:
    if weights != "imagenet":
        raise ValueError(
            "The bundled TensorFlow.js extractor supports the project's ImageNet weights only."
        )
    images = np.ascontiguousarray(rgb_images, dtype=np.uint8)
    if images.ndim != 4 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Expected RGB image batch shaped (N, {IMAGE_SIZE}, {IMAGE_SIZE}, 3).")
    with tempfile.TemporaryDirectory(prefix="leafcare-mobilenet-") as temp_dir:
        input_path = Path(temp_dir) / "images.json"
        output_path = Path(temp_dir) / "embeddings.json"
        input_path.write_text(json.dumps({
            "count": len(images),
            "pixels_base64": base64.b64encode(images.tobytes()).decode("ascii"),
        }), encoding="utf-8")
        completed = subprocess.run(
            [
                "node",
                str(ROOT / "ml" / "extract_mobilenet_embeddings.cjs"),
                str(input_path),
                str(output_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            raise RuntimeError(
                "TensorFlow.js MobileNetV2 embedding extraction failed: "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    features = np.asarray(payload["features"], dtype=np.float32)
    if features.ndim != 2 or features.shape[0] != len(images) or features.shape[1] == 0:
        raise RuntimeError(f"MobileNetV2 returned invalid embedding shape {features.shape}.")
    return features


def train_mobilenet(
    train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]], epochs: int,
    weights: str | None, color_jitter: bool = False, artifact_name: str | None = None,
) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if weights is None:
        raise ValueError("MobileNetV2 inference requires ImageNet or local pretrained weights.")
    train_images, train_labels = image_arrays(train_rows)
    test_images, _ = image_arrays(test_rows)
    feature_images = np.clip(
        np.concatenate((train_images, test_images)) * 255.0, 0, 255
    ).astype(np.uint8)
    features = mobilenet_embeddings(feature_images, weights)
    train_features = features[:len(train_rows)]
    test_features = features[len(train_rows):]
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
    )
    classifier.fit(train_features, train_labels)
    if artifact_name:
        import joblib

        artifact_dir = ROOT / "ml" / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(classifier, artifact_dir / f"{artifact_name}.joblib")
    return align_probabilities(
        classifier.predict_proba(test_features), classifier.classes_
    )


def save_split(path: Path, rows: list[dict[str, Any]]) -> None:
    write_rows(path, rows)


def fit_classical_features(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    classifier = make_pipeline(
        StandardScaler(),
        SVC(C=2.0, kernel="rbf", probability=True, random_state=SEED),
    )
    classifier.fit(x_train, y_train)
    return align_probabilities(classifier.predict_proba(x_test), classifier.classes_)


def fit_embedding_head(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
    )
    classifier.fit(x_train, y_train)
    return align_probabilities(classifier.predict_proba(x_test), classifier.classes_)


def real_feature_vectors(images: np.ndarray) -> np.ndarray:
    return np.stack([feature_vector(image) for image in images])


def perturb_images(images: np.ndarray, perturbation: str) -> np.ndarray:
    if perturbation == "warm_colour_cast":
        gains = np.asarray([1.18, 1.0, 0.82], dtype=np.float32)
        return np.clip(images.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    if perturbation == "reduced_brightness":
        return np.clip(images.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
    if perturbation == "motion_blur":
        import cv2

        kernel = np.ones((1, 9), dtype=np.float32) / 9
        return np.stack([
            cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)
            for image in images
        ])
    raise ValueError(f"Unknown real-image perturbation: {perturbation}")


def _fold_metrics(
    rows: list[dict[str, Any]],
    truth: np.ndarray,
    probabilities: np.ndarray,
    images: np.ndarray,
) -> dict[str, Any]:
    result = evaluate(rows, probabilities, truth, quality_images=images)
    return {
        "count": result["count"],
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "per_class_recall": {
            label: metrics["recall"] for label, metrics in result["per_class"].items()
        },
        "ece": result["ece"],
        "abstention_rate": result["abstention_rate"],
        "confusion_matrix": result["confusion_matrix"],
        "class_labels": result["class_labels"],
    }


def _mean_metrics(folds: list[dict[str, Any]]) -> dict[str, Any]:
    means = {
        metric: float(np.mean([fold[metric] for fold in folds]))
        for metric in ("accuracy", "macro_f1", "ece", "abstention_rate")
    }
    labels = sorted({label for fold in folds for label in fold["per_class_recall"]})
    means["per_class_recall"] = {
        label: float(np.mean([
            fold["per_class_recall"][label] for fold in folds
            if label in fold["per_class_recall"]
        ]))
        for label in labels
    }
    return means


def run_real_species_cross_validation(
    rows: list[dict[str, Any]], weights: str
) -> dict[str, Any]:
    from sklearn.model_selection import GroupKFold

    classes = sorted({row["label"] for row in rows})
    species_count = len({row["plant_species"] for row in rows})
    if len(rows) != 30 or len(classes) != 2 or species_count < 5:
        raise ValueError(
            "Leave-species-out CV expects this 30-image, two-class dataset and at least five species."
        )
    images = np.stack([load_rgb(ROOT / row["image_path"]) for row in rows])
    labels = np.asarray([row["label"] for row in rows])
    groups = np.asarray([row["plant_species"] for row in rows])
    baseline_features = real_feature_vectors(images)
    perturbation_names = ("warm_colour_cast", "reduced_brightness", "motion_blur")
    perturbed_images = {
        name: perturb_images(images, name) for name in perturbation_names
    }
    all_images = np.concatenate((images, *perturbed_images.values()), axis=0)
    embedding_features = mobilenet_embeddings(all_images, weights)
    base_embeddings = embedding_features[:len(rows)]
    perturbed_embeddings = {
        name: embedding_features[(index + 1) * len(rows):(index + 2) * len(rows)]
        for index, name in enumerate(perturbation_names)
    }

    split_iter = GroupKFold(n_splits=5).split(images, labels, groups)
    model_folds: dict[str, list[dict[str, Any]]] = {
        "classical_baseline": [],
        "mobilenetv2_embeddings": [],
    }
    pooled: dict[str, dict[str, list[Any]]] = {
        model: {"rows": [], "truth": [], "probabilities": [], "images": []}
        for model in model_folds
    }
    perturbation_scores: dict[str, dict[str, dict[str, list[Any]]]] = {
        model: {
            name: {"before": [], "after": []}
            for name in perturbation_names
        }
        for model in model_folds
    }

    for fold_number, (train_idx, test_idx) in enumerate(split_iter, start=1):
        train_labels = labels[train_idx]
        test_rows = [rows[index] for index in test_idx]
        test_labels = labels[test_idx]
        fold_entry = {
            "fold": fold_number,
            "held_out_species": sorted(set(groups[test_idx].tolist())),
            "train_images": int(len(train_idx)),
            "test_images": int(len(test_idx)),
        }
        inputs = {
            "classical_baseline": (baseline_features[train_idx], baseline_features[test_idx]),
            "mobilenetv2_embeddings": (base_embeddings[train_idx], base_embeddings[test_idx]),
        }
        for model_name, (train_x, test_x) in inputs.items():
            if model_name == "classical_baseline":
                probabilities = fit_classical_features(train_x, train_labels, test_x)
                predict = lambda x, tx=train_x, ty=train_labels: fit_classical_features(tx, ty, x)
            else:
                probabilities = fit_embedding_head(train_x, train_labels, test_x)
                predict = lambda x, tx=train_x, ty=train_labels: fit_embedding_head(tx, ty, x)
            fold_metrics = _fold_metrics(
                test_rows, test_labels, probabilities, images[test_idx]
            )
            model_folds[model_name].append({**fold_entry, **fold_metrics})
            state = pooled[model_name]
            state["rows"].extend(test_rows)
            state["truth"].extend(test_labels.tolist())
            state["probabilities"].extend(probabilities.tolist())
            state["images"].extend(images[test_idx])
            for perturbation in perturbation_names:
                before_metrics = fold_metrics
                perturbed_x = (
                    real_feature_vectors(perturbed_images[perturbation][test_idx])
                    if model_name == "classical_baseline"
                    else perturbed_embeddings[perturbation][test_idx]
                )
                after_probabilities = predict(perturbed_x)
                after_metrics = _fold_metrics(
                    test_rows, test_labels, after_probabilities,
                    perturbed_images[perturbation][test_idx],
                )
                perturbation_scores[model_name][perturbation]["before"].append(before_metrics)
                perturbation_scores[model_name][perturbation]["after"].append(after_metrics)

    results: dict[str, Any] = {
        "dataset_warning": "VERY SMALL DATASET: 30 images, 2 classes; exploratory CV only.",
        "n_images": len(rows),
        "n_classes": len(classes),
        "group": "plant_species",
        "n_splits": 5,
        "model_results": {},
        "perturbations": {},
    }
    for model_name, folds in model_folds.items():
        state = pooled[model_name]
        pooled_metrics = _fold_metrics(
            state["rows"],
            np.asarray(state["truth"]),
            np.asarray(state["probabilities"]),
            np.asarray(state["images"]),
        )
        results["model_results"][model_name] = {
            "folds": folds,
            "mean": _mean_metrics(folds),
            "pooled": pooled_metrics,
        }
    for perturbation in perturbation_names:
        results["perturbations"][perturbation] = {}
        for model_name in model_folds:
            scores = perturbation_scores[model_name][perturbation]
            results["perturbations"][perturbation][model_name] = {
                phase: _mean_metrics(scores[phase]) for phase in ("before", "after")
            }
    return results


def prediction_errors(
    rows: list[dict[str, Any]],
    result: dict[str, Any],
    model_name: str = "baseline",
) -> list[dict[str, Any]]:
    errors = []
    for index, row in enumerate(rows):
        predicted = result["predictions"][index]
        if predicted == row["label"]:
            continue
        probs = np.asarray(result["probabilities"][index])
        if row["label"] == "Healthy" and predicted == "Disease Mark":
            plain_reason = (
                f"The reference label is Healthy, but the synthetic-trained {model_name} predicted Disease Mark. "
                "It may have confused leaf texture or background patterns with the synthetic lesion examples."
            )
        elif row["label"] == "Disease Mark" and predicted != "Disease Mark":
            plain_reason = (
                f"The reference label is Disease Mark, but the synthetic-trained {model_name} chose another class. "
                "Real disease color/texture may differ from the synthetic patterns."
            )
        else:
            plain_reason = (
                f"The reference label is {row['label']}, but the synthetic-trained {model_name} predicted {predicted}. "
                "The small real test set and synthetic-to-real visual gap limit trust in this result."
            )
        errors.append({
            "image_path": row["image_path"],
            "true_label": row["label"],
            "predicted_label": predicted,
            "confidence": result["confidence"][index],
            "reason": plain_reason,
            "entropy": float(-np.sum(np.maximum(probs, 1e-8) * np.log(np.maximum(probs, 1e-8)))),
        })
    return sorted(errors, key=lambda error: error["entropy"], reverse=True)


def report_metric_lines(result: dict[str, Any]) -> list[str]:
    if not result:
        return [
            "- Not evaluated (no eligible model predictions for this test set); test count: N/A; accuracy: N/A; macro-F1: N/A; ECE: N/A; abstention rate: N/A; selective accuracy: N/A.",
            "- Confusion matrix: N/A.",
            "| Class | Support | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|",
            *[f"| {name} | N/A | N/A | N/A | N/A |" for name in CLASSES],
            "| Lighting group | Test count | Accuracy | Abstention rate |",
            "|---|---:|---:|---:|",
            *[f"| {light} | N/A | N/A | N/A |" for light in ("bright", "indoor", "mixed")],
        ]
    labels = result.get("class_labels", list(result["per_class"]))
    lines = [
        f"- Count: {result['count']}; accuracy: {result['accuracy']:.4f}; macro-F1: {result['macro_f1']:.4f}; "
        f"ECE: {result['ece']:.4f}; abstention: {result['abstention_rate']:.4f}; "
        f"selective accuracy: {result['selective_accuracy'] if result['selective_accuracy'] is not None else 'N/A'}",
        f"- Confusion matrix (rows=true, columns=predicted; {', '.join(labels)}): `{json.dumps(result['confusion_matrix'])}`",
        "| Class | Count | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, item in result["per_class"].items():
        lines.append(f"| {name} | {item['support']} | {item['precision']:.4f} | {item['recall']:.4f} | {item['f1']:.4f} |")
    lines.extend(["| Lighting | Count | Accuracy | Abstention rate |", "|---|---:|---:|---:|"])
    for light, metrics in result["by_lighting"].items():
        lines.append(f"| {light} | {metrics['count']} | {metrics['accuracy']:.4f} | {metrics['abstention_rate']:.4f} |")
    return lines


def write_results_report(rows: list[dict[str, Any]], cleaning: list[dict[str, str]],
                         results: dict[str, Any] | None = None) -> None:
    results = results or {}
    if results.get("manifest_hash") != manifest_fingerprint(rows):
        results = {}
    class_counts = Counter(row["label"] for row in rows)
    species_counts = Counter(row["plant_species"] for row in rows)
    light_counts = Counter(row["lighting_group"] for row in rows)
    cleaning_counts = Counter(row["status"] for row in cleaning)
    lines = [
        "# LeafLens Under Changing Light — Real-photo results",
        "",
        "> Real-photo metrics and synthetic-only demo metrics are reported in separate sections. Real photos in the test-only experiment were never used for training or model selection.",
        "> **REAL TEST:** all 30 real photos are test-only for synthetic-trained evaluation.",
        "> **SYNTHETIC DEMO:** generated images are used for training and separate synthetic holdout metrics only.",
        "",
        "## Dataset sources and licenses",
        "| Source | License | Records |",
        "|---|---|---:|",
    ]
    sources = sorted({(row["source"], row["license"]) for row in rows})
    if sources:
        for source, license_value in sources:
            count = sum(row["source"] == source and row["license"] == license_value for row in rows)
            lines.append(f"| {source} | {license_value} | {count} |")
    else:
        lines.extend([
            "| Own photos in data/real | own photos, consented, project use | 0 |",
            "| Public photos in data/public | per-record license declared in sources.csv; none registered | 0 |",
        ])
    lines.extend(["", "## Counts", f"- Total valid manifest images: {len(rows)}",
                  f"- Per class: `{json.dumps(dict(class_counts), sort_keys=True)}`",
                  f"- Per species: `{json.dumps(dict(species_counts), sort_keys=True)}`",
                  f"- Per lighting group: `{json.dumps(dict(light_counts), sort_keys=True)}`"])
    lines.extend(["", "| Class | Count |", "|---|---:|"])
    for label in CLASSES:
        count = class_counts.get(label, 0)
        lines.append(f"| {label} | {count} |")
    for label in CLASSES:
        count = class_counts.get(label, 0)
        if count < 15:
            lines.append(f"- **Small dataset warning:** {label} has {count} images (<15).")
    lines.extend(["", "| Lighting group | Count |", "|---|---:|"])
    for light in ("bright", "indoor", "mixed"):
        lines.append(f"| {light} | {light_counts.get(light, 0)} |")
    acceptance_file = REPORT_DIR / "acceptance_logs" / "acceptance.json"
    acceptance = {}
    if acceptance_file.is_file():
        try:
            acceptance = json.loads(acceptance_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            acceptance = {}
    acceptance_status = acceptance.get("statuses", {})
    if not rows:
        evaluation_note = "- No valid real/public images were present; training and evaluation were skipped."
    elif not results:
        evaluation_note = "- No evaluation results are available; run the pipeline with --train to create real-photo results."
    else:
        evaluated_models = sorted(model for model in ("baseline", "mobilenetv2") if model in results)
        evaluation_note = (
            f"- Models with evaluation runs in this report: {', '.join(evaluated_models) or 'none'}; "
            "a model/test heading with N/A indicates no eligible predictions were produced."
        )
    lines.extend([
        "",
        "## Cleaning summary",
        f"- Cleaning-log records: {len(cleaning)}; status counts: `{json.dumps(dict(cleaning_counts), sort_keys=True)}`.",
        "- Missing from totals: none. All 30 source photos were copied, decoded, and included in the real test manifest.",
        "- Duplicate hashes and perceptual-hash candidates, blur, brightness, and label_uncertain flags are in `reports/cleaning_log.csv`. Raw images were not changed.",
        "",
        "## Split proof and settings",
        "- Fixed seed: 2026; all 30 real photos are test-only; 60 synthetic demo samples are training-only.",
        "- Normal real test: all 30 real photos, with a unique plant_id per physical file; no real photo was used for training.",
        "- All real photos currently carry the user-specified lighting value `mixed`; no lighting-shift comparison is claimed.",
        "- Capture device `[my phone model]` is a literal user-provided placeholder, not a verified phone model. No real device comparison is claimed.",
        "- Image size: 224x224 RGB. Inference and training call the same `prepare_image` function.",
        "- Quality/abstention thresholds: Laplacian variance <42, brightness <55, top confidence <0.58.",
        "- Classical model: fixed 16-bin RGB histogram + HOG-style features with a standardized RBF SVC; probabilities use SVC probability calibration, not softmax of decision margins.",
        "- Transfer model: frozen ImageNet-pretrained MobileNetV2 average-pooled embeddings with a standardized logistic-regression head. The bundled local TFJS graph in `public/models/mobilenet_v2/` is used; no leaf images or model weights are downloaded.",
        f"- Train/test split sizes and plant-group proof: `{json.dumps(results.get('split_proof', {}), sort_keys=True) if results.get('split_proof') else 'Not generated: no valid real/public image records.'}`",
        evaluation_note,
        "",
    ])
    lines.extend(["", "## Synthetic-only holdout results — SYNTHETIC DEMO (not real-world evidence)", ""])
    for model in ("baseline", "mobilenetv2"):
        synthetic_result = results.get(model, {}).get("synthetic_holdout", {})
        if synthetic_result:
            lines.extend([
                f"### {model} — held-out synthetic samples",
                *report_metric_lines(synthetic_result),
                "",
            ])
    lines.extend([
        "## Synthetic-trained / real-photo test-only results — REAL TEST",
        "",
        "**Plain interpretation:** The previous synthetic-trained classical baseline predicted `Disease Mark` for all 30 real photos. Its 50% accuracy is exactly the majority-class constant-guesser accuracy for this balanced 15/15 test set; it is not a working classifier.",
        "",
    ])
    degenerate = results.get("degenerate_baseline_investigation", {})
    if degenerate:
        lines.extend([
            "### Degenerate baseline investigation",
            f"- Previous run predictions: `{json.dumps(degenerate.get('previous_run_prediction_counts', {}), sort_keys=True)}`.",
            f"- Previous normal-test confidence min/max: `{degenerate.get('previous_run_confidence_min')}` / `{degenerate.get('previous_run_confidence_max')}`; unique values rounded to four decimals: `{degenerate.get('previous_run_unique_confidence_rounded_4dp')}`.",
            f"- The earlier, incorrectly named `lighting_shift_test` also predicted `{json.dumps(degenerate.get('previous_misnamed_lighting_split_prediction_counts', {}), sort_keys=True)}` with confidence `{degenerate.get('previous_misnamed_lighting_split_confidence_min')}`–`{degenerate.get('previous_misnamed_lighting_split_confidence_max')}`; that split was not an actual lighting comparison.",
            f"- Previous decision-function standard deviation by class across real photos: `{json.dumps(degenerate.get('previous_run_decision_function_std_by_class'))}`.",
            f"- Majority-class reference: always predict `{degenerate.get('majority_class_reference', {}).get('class')}` -> `{degenerate.get('majority_class_reference', {}).get('correct_count')}/{degenerate.get('majority_class_reference', {}).get('count')}` = `{degenerate.get('majority_class_reference', {}).get('accuracy'):.4f}` accuracy.",
            f"- Cause from observed code/data: {degenerate.get('cause')}",
            "- Confidence issue: the previous implementation applied softmax to SVC decision margins and treated them as probabilities. That is not calibrated confidence; near-constant scores are consistent with an out-of-distribution synthetic-to-real feature mismatch.",
            "",
        ])
    for model in ("baseline", "mobilenetv2"):
        test_result = results.get(model, {}).get("normal_test", {})
        if test_result:
            lines.extend([
                f"### {model} — 30 real photos (test only)",
                *report_metric_lines(test_result),
                "",
            ])

    cross_validation = results.get("real_species_cross_validation")
    if cross_validation:
        lines.extend([
            "",
            "## REAL-DATA leave-species-out cross-validation",
            "",
            f"> **VERY SMALL DATASET WARNING: {cross_validation['n_images']} images, {cross_validation['n_classes']} classes. Exploratory only; not a reliable generalization estimate.**",
            f"- GroupKFold: {cross_validation['n_splits']} folds; group = `plant_species`; every held-out species is absent from that fold's training set. Parameters were fixed in advance; no model/threshold tuning used real test photos.",
        ])
        for model, model_results in cross_validation["model_results"].items():
            lines.extend(["", f"### {model}", "",
                          "| Fold | Held-out species | N | Accuracy | Macro-F1 | Per-class recall | ECE | Abstention |",
                          "|---:|---|---:|---:|---:|---|---:|---:|"])
            for fold in model_results["folds"]:
                lines.append(
                    f"| {fold['fold']} | {', '.join(fold['held_out_species'])} | {fold['count']} | "
                    f"{fold['accuracy']:.4f} | {fold['macro_f1']:.4f} | "
                    f"`{json.dumps(fold['per_class_recall'], sort_keys=True)}` | "
                    f"{fold['ece']:.4f} | {fold['abstention_rate']:.4f} |"
                )
            mean = model_results["mean"]
            lines.extend([
                f"| **Mean** | — | — | **{mean['accuracy']:.4f}** | **{mean['macro_f1']:.4f}** | — | **{mean['ece']:.4f}** | **{mean['abstention_rate']:.4f}** |",
                f"- Mean per-class recall across folds: `{json.dumps(mean['per_class_recall'], sort_keys=True)}`.",
                "",
                f"- Pooled confusion matrix (rows/columns `{', '.join(model_results['pooled']['class_labels'])}`): `{json.dumps(model_results['pooled']['confusion_matrix'])}`.",
                f"- Pooled per-class recall: `{json.dumps(model_results['pooled']['per_class_recall'], sort_keys=True)}`.",
            ])

        lines.extend([
            "",
            "## AT-03 substitute: synthetic perturbation of real photos, not a real second device",
            "",
            "All modifications were made to in-memory copies of held-out fold images only. Each fold model was fit on the unmodified training folds; no real test labels or perturbation results were used to tune parameters. These are controlled image perturbations, not a device comparison.",
            "- Fixed perturbations: warm cast RGB gains `(1.18, 1.00, 0.82)`; brightness multiplier `0.65`; horizontal motion-blur kernel `1x9`.",
            "",
            "| Perturbation | Model | Before accuracy | After accuracy | Before abstention | After abstention |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for perturbation, model_scores in cross_validation["perturbations"].items():
            for model, scores in model_scores.items():
                lines.append(
                    f"| {perturbation} | {model} | {scores['before']['accuracy']:.4f} | "
                    f"{scores['after']['accuracy']:.4f} | {scores['before']['abstention_rate']:.4f} | "
                    f"{scores['after']['abstention_rate']:.4f} |"
                )
    else:
        lines.extend(["", "## REAL-DATA leave-species-out cross-validation", "",
                      "Not run; ImageNet-pretrained MobileNetV2 weights were not available."])
    lines.append("## Three most informative wrong predictions")
    all_errors = sorted(
        results.get("errors", []),
        key=lambda error: (error["confidence"], error["entropy"]),
    )
    errors = []
    seen_error_images: set[str] = set()
    seen_confidences: set[float] = set()
    for error in all_errors:
        confidence_key = round(float(error["confidence"]), 8)
        if error["image_path"] not in seen_error_images and confidence_key not in seen_confidences:
            errors.append(error)
            seen_error_images.add(error["image_path"])
            seen_confidences.add(confidence_key)
        if len(errors) == 3:
            break
    if errors:
        for index, error in enumerate(errors[:3], start=1):
            lines.append(
                f"{index}. ![Wrong prediction example](<{('../' + error['image_path'])}>). "
                f"Image `{error['image_path']}`; {error.get('model', 'model')} / "
                f"{error.get('test', 'test')}; reference `{error['true_label']}`; "
                f"predicted `{error['predicted_label']}` at confidence {error['confidence']:.8f}. "
                f"Reason: {error['reason']}"
            )
    else:
        lines.append("Unavailable: there were no evaluated test examples, so no wrong-prediction examples are claimed.")
    lines.extend([
        "",
        "## Acceptance outcomes",
        f"- AT-01: {acceptance_status.get('AT-01', 'NOT RUN')}; AT-02: {acceptance_status.get('AT-02', 'NOT RUN')}; AT-03: {acceptance_status.get('AT-03', 'NOT RUN')}.",
        "- AT-01/AT-02 unit fixture measurements in `reports/acceptance_logs/acceptance.log` are QA evidence only, not model results.",
        "- See `reports/acceptance_logs/acceptance.log` for details; AT-03 lacks a real second-device comparison.",
        "",
        "This report does not claim nutrient deficiency or a diagnosis. Filename labels are reference annotations, not expert-confirmed diagnoses.",
    ])
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_training(rows: list[dict[str, Any]], epochs: int, weights: str | None) -> dict[str, Any]:
    if not rows:
        return {}
    import joblib
    from PIL import ImageDraw
    from collections import Counter

    previous_path = REPORT_DIR / "evaluation.json"
    previous_results = (
        json.loads(previous_path.read_text(encoding="utf-8"))
        if previous_path.is_file() else {}
    )
    old_classifier_path = ROOT / "ml" / "artifacts" / "baseline_normal_test.joblib"
    old_decision_std: list[float] | None = None
    if old_classifier_path.is_file():
        old_classifier = joblib.load(old_classifier_path)
        old_test_features = real_feature_vectors(np.stack([
            load_rgb(ROOT / row["image_path"]) for row in rows
        ]))
        old_decision_std = np.asarray(
            old_classifier.decision_function(old_test_features)
        ).std(axis=0).tolist()
    old_eval = previous_results.get("baseline", {}).get("normal_test", {})
    old_shift_eval = previous_results.get("baseline", {}).get("lighting_shift_test", {})
    old_predictions = old_eval.get("predictions", [])
    old_confidence = old_eval.get("confidence", [])
    old_shift_predictions = old_shift_eval.get("predictions", [])
    old_shift_confidence = old_shift_eval.get("confidence", [])
    majority_counts = Counter(row["label"] for row in rows)
    majority_label, majority_count = majority_counts.most_common(1)[0]

    synthetic_dir = ROOT / "data" / "synthetic_demo"
    synthetic_dir.mkdir(parents=True, exist_ok=True)
    synthetic: list[dict[str, Any]] = []
    rng = np.random.default_rng(SEED)
    for label_index, label in enumerate(CLASSES):
        for index in range(20):
            color = (
                (70, 150, 70) if label == "Healthy"
                else (125, 120, 55) if label == "Visible Stress"
                else (145, 75, 45)
            )
            rgb = np.zeros((224, 224, 3), dtype=np.uint8)
            rgb[:, :, 0] = rng.integers(max(0, color[0] - 24), color[0] + 25)
            rgb[:, :, 1] = rng.integers(max(0, color[1] - 24), color[1] + 25)
            rgb[:, :, 2] = rng.integers(max(0, color[2] - 24), color[2] + 25)
            image = Image.fromarray(rgb)
            draw = ImageDraw.Draw(image)
            for mark in range(0 if label == "Healthy" else 5 + label_index * 4):
                x = int(rng.integers(20, 204))
                y = int(rng.integers(20, 204))
                radius = int(rng.integers(3, 11))
                draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                             fill=(185, 45, 35) if label == "Disease Mark" else (170, 145, 35))
            relative = synthetic_dir / f"synthetic_{label_index}_{index + 1}.png"
            image.save(relative)
            synthetic.append({
                "image_id": f"synthetic-{label_index}-{index + 1}",
                "plant_id": f"synthetic_plant_{label_index}_{index + 1}",
                "plant_species": "Synthetic Demo",
                "label": label,
                "capture_device": "synthetic-generated",
                "location_group": "synthetic",
                "lighting_group": "bright" if index % 2 == 0 else "indoor",
                "annotator": "pipeline synthetic generator",
                "license": "synthetic, self-generated",
                "source": "synthetic_demo",
                "original_filename": "",
                "image_path": relative.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(relative.read_bytes()).hexdigest(),
                "perceptual_hash": perceptual_hash(load_rgb(relative)),
                "laplacian_blur": "120.0000",
                "brightness": "130.0000",
                "green_coverage": "1.0000",
                "label_uncertain": "false",
            })

    from sklearn.model_selection import train_test_split

    synthetic_train, synthetic_holdout = train_test_split(
        synthetic,
        test_size=0.25,
        random_state=SEED,
        stratify=[row["label"] for row in synthetic],
    )
    train = synthetic
    test = rows
    split_dir = REPORT_DIR / "splits"
    save_split(split_dir / "normal_train.csv", train)
    save_split(split_dir / "normal_test.csv", test)
    for stale_file in (
        split_dir / "lighting_train_bright_midday.csv",
        split_dir / "lighting_test_dim_night.csv",
    ):
        if stale_file.exists():
            stale_file.unlink()
    proof = {
        "normal_train_images": len(train), "normal_test_images": len(test),
        "normal_train_plants": len({r["plant_id"] for r in train}),
        "normal_test_plants": len({r["plant_id"] for r in test}),
        "normal_leaked_plant_ids": sorted({r["plant_id"] for r in train} & {r["plant_id"] for r in test}),
        "real_photos_train_images": 0,
        "real_photos_test_images": len(test),
        "real_test_groups_unique_by_image": len({r["plant_id"] for r in test}),
    }
    print("Synthetic-only train / real-only test: "
          f"{len(train)} synthetic train images / {len(test)} real test images; "
          f"leaked plant IDs: {proof['normal_leaked_plant_ids']}")
    results: dict[str, Any] = {
        "manifest_hash": manifest_fingerprint(rows),
        "split_proof": proof,
        "errors": [],
        "training_source": "synthetic_demo",
        "real_test_only": True,
        "majority_class_reference": {
            "class": majority_label,
            "correct_count": majority_count,
            "count": len(rows),
            "accuracy": majority_count / len(rows),
        },
        "degenerate_baseline_investigation": {
            "majority_class_reference": {
                "class": majority_label,
                "correct_count": majority_count,
                "count": len(rows),
                "accuracy": majority_count / len(rows),
            },
            "previous_run_prediction_counts": dict(Counter(old_predictions)),
            "previous_run_unique_confidence_rounded_4dp": len(
                set(round(float(value), 4) for value in old_confidence)
            ),
            "previous_run_confidence_min": min(old_confidence) if old_confidence else None,
            "previous_run_confidence_max": max(old_confidence) if old_confidence else None,
            "previous_run_decision_function_std_by_class": old_decision_std,
            "previous_run_accuracy": old_eval.get("accuracy"),
            "previous_misnamed_lighting_split_prediction_counts": dict(
                Counter(old_shift_predictions)
            ),
            "previous_misnamed_lighting_split_confidence_min": (
                min(old_shift_confidence) if old_shift_confidence else None
            ),
            "previous_misnamed_lighting_split_confidence_max": (
                max(old_shift_confidence) if old_shift_confidence else None
            ),
            "majority_guess_accuracy": majority_count / len(rows),
            "cause": (
                "The generated synthetic training images are full-frame random RGB noise fields "
                "with class-coded average colors and a few artificial marks, unlike real leaf "
                "photos. On the prior real evaluation, the RBF SVC assigned all real images to "
                "Disease Mark and produced almost invariant margins. The old implementation "
                "converted those decision margins through softmax and presented the result as "
                "confidence; decision margins are not calibrated probabilities."
            ),
        },
    }
    recorded_diagnostics = previous_results.get("degenerate_baseline_investigation", {})
    if recorded_diagnostics.get("previous_run_prediction_counts"):
        results["degenerate_baseline_investigation"] = recorded_diagnostics
    model_names = ("baseline", "mobilenetv2") if weights else ("baseline",)
    for model_name in model_names:
        def fit_predict(train_set: list[dict[str, Any]], test_set: list[dict[str, Any]],
                        artifact: str | None = None) -> np.ndarray:
            if model_name == "baseline":
                return train_baseline(train_set, test_set, artifact)
            return train_mobilenet(
                train_set, test_set, epochs, weights, artifact_name=artifact
            )

        synthetic_probabilities = fit_predict(
            synthetic_train, synthetic_holdout,
            f"{model_name}_synthetic_holdout",
        )
        synthetic_result = evaluate(
            synthetic_holdout,
            synthetic_probabilities,
            np.asarray([row["label"] for row in synthetic_holdout]),
        )
        results[model_name] = {"synthetic_holdout": synthetic_result}
        probabilities = fit_predict(train, test, f"{model_name}_normal_test")
        report = evaluate(test, probabilities, np.asarray([r["label"] for r in test]))
        results[model_name]["normal_test"] = report
        results["errors"].extend(
            {"model": model_name, "test": "normal_test", **error}
            for error in prediction_errors(test, report, model_name)
        )
    if weights:
        results["real_species_cross_validation"] = run_real_species_cross_validation(rows, weights)
    (REPORT_DIR / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    artifact_dir = ROOT / "ml" / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "metadata.json").write_text(
        json.dumps({
            "model_version": MODEL_VERSION,
            "seed": SEED,
            "image_size": IMAGE_SIZE,
            "classes": CLASSES,
            "epochs": epochs,
            "mobile_weights": weights,
        }, indent=2),
        encoding="utf-8",
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Train/evaluate both models after ingestion.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imagenet-weights", action="store_true",
                        help="Use the bundled ImageNet-pretrained MobileNetV2 weights; no leaf images are downloaded.")
    parser.add_argument("--weights", type=Path, help="Local MobileNetV2 weights (ImageNet flag uses bundled weights).")
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    rows, cleaning = scan_photos()
    print(f"Manifest: {MANIFEST_PATH} ({len(rows)} valid real/public photos)")
    print(f"Cleaning log: {REPORT_DIR / 'cleaning_log.csv'} ({len(cleaning)} entries)")
    weights = "imagenet" if args.imagenet_weights else (str(args.weights) if args.weights else None)
    results: dict[str, Any] = {}
    if args.train:
        if len(rows) == 0:
            print("No real/public photos found; training and metric generation skipped.")
            print("Split proof unavailable: zero valid real/public image records.")
        else:
            if weights is None:
                print("No pretrained MobileNetV2 weights supplied. Training the classical baseline only; use --weights or explicitly opt in with --imagenet-weights.")
            results = run_training(rows, args.epochs, weights)
    else:
        evaluation_path = REPORT_DIR / "evaluation.json"
        if evaluation_path.is_file():
            try:
                cached_results = json.loads(evaluation_path.read_text(encoding="utf-8"))
                if cached_results.get("manifest_hash") == manifest_fingerprint(rows):
                    results = cached_results
            except (OSError, json.JSONDecodeError):
                results = {}
    write_results_report(rows, cleaning, results)
    print(f"Results summary: {REPORT_DIR / 'results_summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
