"""Runs offline AT-01..AT-03 checks and writes an auditable acceptance log."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from real_leaf_pipeline import (
    ROOT,
    REPORT_DIR,
    make_group_split,
    quality_metrics,
    scan_photos,
    manifest_fingerprint,
    write_results_report,
)


def abstention_decision(probabilities: list[float], quality: tuple[float, float, float]) -> dict[str, object]:
    confidence = max(probabilities)
    blur, brightness, foliage = quality
    reasons = []
    if blur < 42:
        reasons.append("blur")
    if brightness < 55:
        reasons.append("dim")
    if foliage < 0.03:
        reasons.append("insufficient leaf area")
    if confidence < 0.58:
        reasons.append("unsupported confidence")
    return {
        "confidence": confidence,
        "abstained": bool(reasons),
        "reason": ", ".join(reasons) if reasons else "supported",
    }


def run_at01() -> tuple[str, dict[str, object]]:
    fixture = [
        {"plant_id": f"plant-{index}", "label": "Healthy"}
        for index in range(8)
        for _shot in range(2)
    ]
    train, test = make_group_split(fixture)
    leaked = sorted({row["plant_id"] for row in train} & {row["plant_id"] for row in test})
    proof = {
        "train_images": len(train),
        "test_images": len(test),
        "train_plants": len({row["plant_id"] for row in train}),
        "test_plants": len({row["plant_id"] for row in test}),
        "leaked_plant_ids": leaked,
    }
    return ("PASS" if not leaked and train and test else "FAIL"), proof


def run_at02() -> tuple[str, dict[str, object]]:
    rng = np.random.default_rng(2026)
    dim_clutter = np.zeros((224, 224, 3), dtype=np.uint8)
    dim_clutter[:, :, 0] = rng.integers(10, 35, size=(224, 224), dtype=np.uint8)
    dim_clutter[:, :, 1] = rng.integers(12, 38, size=(224, 224), dtype=np.uint8)
    dim_clutter[:, :, 2] = rng.integers(8, 30, size=(224, 224), dtype=np.uint8)
    quality = quality_metrics(dim_clutter)
    decision = abstention_decision([0.80, 0.12, 0.08], quality)
    passed = decision["confidence"] == 0.8 and decision["abstained"] is True
    return ("PASS" if passed else "FAIL"), {
        "fixture": "deterministic dim/cluttered unit image; not evaluation data",
        "brightness": quality[1],
        "laplacian_blur": quality[0],
        "confidence_returned": decision["confidence"],
        "abstained": decision["abstained"],
        "reason": decision["reason"],
    }


def run_at03_substitute() -> tuple[str, dict[str, object]]:
    evaluation_path = REPORT_DIR / "evaluation.json"
    if not evaluation_path.is_file():
        return "BLOCKED", {
            "reason": "No completed leave-species-out evaluation exists; run the pipeline with --imagenet-weights.",
        }
    cached = json.loads(evaluation_path.read_text(encoding="utf-8"))
    cv_results = cached.get("real_species_cross_validation")
    if not cv_results:
        return "BLOCKED", {
            "reason": "No real-data cross-validation perturbation results are present.",
        }
    return "PARTIAL", {
        "label": "synthetic perturbation of real photos, not a real second device",
        "device_comparison": "NOT RUN: only one user-specified placeholder device label is present",
        "perturbations": cv_results["perturbations"],
        "real_images": cv_results["n_images"],
        "method": (
            "Warm cast, 0.65 brightness multiplier, and horizontal 9-pixel motion-blur "
            "kernel applied to held-out fold images in memory; models fit on original "
            "training folds only. No perturbed files were written."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    rows, _cleaning = scan_photos()
    status01, evidence01 = run_at01()
    status02, evidence02 = run_at02()
    status03, evidence03 = run_at03_substitute()
    statuses = {"AT-01": status01, "AT-02": status02, "AT-03": status03}
    evidence = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_images": len(rows), "statuses": statuses,
                "AT-01": evidence01, "AT-02": evidence02, "AT-03": evidence03,
                "AT-03_device_test": "NOT RUN; no real second device is represented"}
    log_dir = REPORT_DIR / "acceptance_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "acceptance.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    lines = [
        "LeafCare AI acceptance test log",
        f"Generated (UTC): {evidence['generated_at_utc']}",
        f"Real/public manifest images available: {len(rows)}",
        f"AT-01 {status01}: plant_id groups do not cross train/test in deterministic fixture; evidence: {json.dumps(evidence01, sort_keys=True)}",
        f"AT-02 {status02}: confidence is preserved and dim/low-leaf quality causes abstention in deterministic QA fixture (not a model evaluation); evidence: {json.dumps(evidence02, sort_keys=True)}",
        f"AT-03 {status03}: {json.dumps(evidence03, sort_keys=True)}",
        "AT-03 real-device comparison: NOT RUN; synthetic perturbations are not device evidence.",
        "Unit fixtures above are QA only and are not included in any reported model results.",
    ]
    (log_dir / "acceptance.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    results: dict[str, object] = {}
    evaluation_file = REPORT_DIR / "evaluation.json"
    if evaluation_file.is_file():
        try:
            cached = json.loads(evaluation_file.read_text(encoding="utf-8"))
            if cached.get("manifest_hash") == manifest_fingerprint(rows):
                results = cached
        except (OSError, json.JSONDecodeError):
            results = {}
    write_results_report(rows, _cleaning, results)
    print("\n".join(lines))
    return 0 if status01 == "PASS" and status02 == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
