# SRS compliance audit — LeafCare AI / LeafLens

Evidence refreshed after the ImageNet MobileNetV2 run on 2026-12-08. Statuses describe only evidence present in this workspace. The requested `SRS.pdf` is not present at the project root, so T1–T7 below are evidence associations only; their original requirement text and pass criteria cannot be verified.

| Requirement | Status | Evidence | Remaining gap |
|---|---|---|---|
| FR-01 — Real-photo ingestion and image quality | PASS | `ml/real_leaf_pipeline.py`, `data/manifest.csv`, `data/real/metadata.csv`, `reports/cleaning_log.csv` | All 30 copied PNGs decode and appear in the manifest; 29 have no warning and 1 is included with a quality warning. Source photos were not changed. |
| FR-02 — Classical and transfer models | PASS | `ml/real_leaf_pipeline.py`, `ml/extract_mobilenet_embeddings.cjs`, `public/models/mobilenet_v2/model.json`, `reports/evaluation.json` | Both models ran. The classical synthetic-trained model is degenerate on the real test set. MobileNetV2 uses frozen ImageNet embeddings and a logistic-regression head. Results are exploratory, not deployment evidence. |
| FR-03 — Leakage-controlled evaluation | PASS | `reports/evaluation.json`, `reports/results_summary.md`, `reports/splits/` | The synthetic-trained/real-test-only run uses zero real photos for training. A separate five-fold GroupKFold uses `plant_species` groups. All real records have `lighting_group=mixed`; no lighting shift is measured. |
| FR-04 — Evaluation and uncertainty metrics | PASS | `reports/evaluation.json`, `reports/results_summary.md` | Reports include per-fold and mean accuracy, macro-F1, per-class recall, ECE, abstention, and pooled confusion matrices. The real CV dataset has only 30 images and 2 classes. |
| FR-05 — Safe app upload and prediction | PARTIAL | `server.ts`, `src/pages/TrainingAndAboutPage.tsx`, `src/pages/LeafScannerPage.tsx`, `src/pages/AnalysisResultsPage.tsx` | Upload quality/confidence/abstention UI exists. The browser scanner remains separate from the evaluated Python research artifacts. |
| NFR-01 — Privacy/local handling | PASS | `server.ts`, `README.md`, `AI_USAGE.md` | Photo ingestion and evaluation operate on local files. The development server should not be exposed publicly. |
| NFR-02 — Consistent preprocessing | PARTIAL | `ml/real_leaf_pipeline.py`, `ml/extract_mobilenet_embeddings.cjs`, `src/ml/preprocessing.ts` | The Python pipeline uses a shared 224x224 RGB image path and the MobileNet extractor matches the existing TFJS `[0,1]` input range. The legacy browser classifier is not wired to the Python artifacts. |
| NFR-03 — Clear version/scope/error handling | PARTIAL | `src/pages/LeafScannerPage.tsx`, `src/pages/AnalysisResultsPage.tsx`, `server.ts`, `reports/results_summary.md` | Scope notices and research limitations are documented; the measured Python classifier is not the active browser model. |
| AT-01 — Plant stays in one partition | PASS | `ml/acceptance_tests.py`, `reports/acceptance_logs/acceptance.log`, `reports/evaluation.json` | Deterministic grouping fixture passed with zero leaked groups. Real CV holds out whole species. |
| AT-02 — Dim/cluttered input abstention | PASS | `ml/acceptance_tests.py`, `reports/acceptance_logs/acceptance.log` | Deterministic QA fixture passed: low brightness triggers abstention while preserving the provided confidence. This fixture is not model-performance evidence. |
| AT-03 — Device cast and mitigation comparison | PARTIAL | `ml/real_leaf_pipeline.py`, `reports/evaluation.json`, `reports/acceptance_logs/acceptance.log` | Warm cast, reduced brightness, and motion blur were tested on in-memory held-out copies. This is **synthetic perturbation of real photos, not a real second device**. No real device comparison or lighting shift is claimed. |
| T1 — Original SRS criterion unavailable | PARTIAL | `data/manifest.csv`, `reports/cleaning_log.csv`, `ml/real_leaf_pipeline.py` | Evidence is linked, but the original T1 text and pass criteria cannot be checked because root `SRS.pdf` is missing. This is not a claim that the files satisfy T1. |
| T2 — Original SRS criterion unavailable | PARTIAL | `reports/evaluation.json`, `reports/results_summary.md` | Evidence is linked, but the original T2 text and pass criteria cannot be checked because root `SRS.pdf` is missing. |
| T3 — Original SRS criterion unavailable | PARTIAL | `ml/extract_mobilenet_embeddings.cjs`, `public/models/mobilenet_v2/model.json`, `reports/evaluation.json` | Evidence is linked, but the original T3 text and pass criteria cannot be checked because root `SRS.pdf` is missing. |
| T4 — Original SRS criterion unavailable | PARTIAL | `ml/real_leaf_pipeline.py`, `reports/evaluation.json`, `reports/results_summary.md` | Evidence is linked, but the original T4 text and pass criteria cannot be checked because root `SRS.pdf` is missing. |
| T5 — Original SRS criterion unavailable | PARTIAL | `reports/evaluation.json`, `reports/acceptance_logs/acceptance.log`, `ml/acceptance_tests.py` | Evidence is linked, but the original T5 text and pass criteria cannot be checked because root `SRS.pdf` is missing. |
| T6 — Original SRS criterion unavailable | PARTIAL | `ml/acceptance_tests.py`, `reports/acceptance_logs/acceptance.log`, `reports/acceptance_logs/acceptance.json` | Evidence is linked, but the original T6 text and pass criteria cannot be checked because root `SRS.pdf` is missing. |
| T7 — Original SRS criterion unavailable | PARTIAL | `README.md`, `src/ml/ml.test.ts`, `server.ts` | Evidence is linked, but the original T7 text and pass criteria cannot be checked because root `SRS.pdf` is missing. |

## Mandatory deliverables

| Deliverable | Status | Evidence / missing item |
|---|---|---|
| `SRS.pdf` | FAIL | No file named `SRS.pdf` exists in the project root. |
| `final_report.pdf` | FAIL | No final report PDF is present. |
| `README.md` | PASS | Setup, real-photo metadata, model run, evaluation boundaries, and limitations are documented. |
| Python environment requirements | PASS | `requirements.txt` and `ml/requirements.txt` are present. The TFJS extractor uses dependencies already in `package.json`. |
| Source code | PASS | Ingestion, synthetic baseline, local ImageNet MobileNetV2 embedding extraction, logistic head, grouped CV, perturbations, and acceptance scripts are present. The evaluated models are not wired into the browser scanner. |
| Data/source manifest | PASS | `data/manifest.csv` and `data/manifest.json` contain 30 real-photo records; `data/real/metadata.csv` retains original filenames. |
| Results table | PASS | `reports/results_summary.md` and `reports/evaluation.json` contain separate synthetic holdout, synthetic-trained/real-test-only, real-data CV, and perturbation results. |
| Acceptance-test evidence | PARTIAL | `reports/acceptance_logs/acceptance.log` and `.json`: AT-01 and AT-02 PASS; AT-03 PARTIAL because no real second device was tested. |
| 3–5 minute demo | FAIL | No demo recording or script evidence is present. |

## Model results and limitations

- The previous synthetic-trained classical baseline predicted `Disease Mark` for all 30 real photos. Since the set is balanced 15 Healthy / 15 Disease Mark, its 0.5000 accuracy is exactly a constant majority-class guess, not a working classifier. The majority-class reference is 15/30 = 0.5000.
- The observed mismatch is consistent with the training data: generated synthetic images are full-frame random RGB noise with class-coded average colors and artificial marks, not photographs of leaves. The previous RBF SVC margins varied very little across real inputs; the previous code softmaxed those margins and called them confidence.
- On the synthetic-trained/real-test-only run, the current classical baseline accuracy is 0.5000 (macro-F1 0.3333); MobileNetV2 accuracy is 0.4000 (macro-F1 0.2769, ECE 0.5951, abstention 0.0333).
- In the separate real-data GroupKFold experiment, MobileNetV2 embeddings have mean accuracy 0.9667 and macro-F1 0.9657; the classical baseline has mean accuracy 0.4333 and macro-F1 0.3805. This is exploratory only: 30 images, 2 classes, 15 species.
- `capture_device=[my phone model]` is a literal placeholder and `lighting_group=mixed` is unverified metadata. Neither indicates a verified device model or per-photo lighting condition; no lighting shift or device comparison is claimed.
- The three controlled perturbations are in-memory image modifications, not a second camera or a real-world domain shift. AT-03 therefore remains PARTIAL.
- Only Healthy and Disease Mark are represented in the 30 real photos. No disease diagnosis, pathogen determination, or nutrient-deficiency claim is supported.
- T1–T7 are not marked PASS: the table associates available evidence with each ID, but the missing SRS prevents verification of their actual definitions.
