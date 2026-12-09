# LeafCare AI — LeafLens Under Changing Light

An educational React/TypeScript + Express demo for reviewing visible leaf patterns. It is **not an agricultural diagnosis**. One photo cannot confirm disease or establish a cause such as nutrient deficiency. The generated calibration images are marked **Synthetic demo data (not used for results)** and excluded from evaluation.

## Run the application

```powershell
npm install
npm run dev
```

Open `http://localhost:3000`. Images selected for scanning are analyzed locally by the app; the real-photo bulk import endpoint stores user-selected files in this workspace only. Do not expose this development server to the public internet.

## Real-photo workflow

The local evaluation workspace contains 30 owner-provided PNG copies in `data/real/`. These photos, saved scan records, and the image-embedding cache are excluded from Git and are not included in this public repository. The copies are renamed with species/leaf/label/lighting/shot metadata; the original filenames are retained in local metadata files. The original 30 photos under `C:\Users\nnith\OneDrive\Desktop\Data` were not changed. The capture-device field is the literal placeholder `[my phone model]`; lighting is recorded as `mixed` because per-photo lighting was not verified. Neither field supports a real device or lighting comparison.

The synthetic-trained evaluation keeps all 30 real photos test-only. A separate exploratory experiment trains/evaluates within five leave-species-out folds on the real photos; it does not tune on the synthetic-trained test set. Synthetic and real-data results remain separately labelled.

1. In Training → Bulk import, select consented photos named `species_leafN_label_lighting_shotN.jpg` (PNG/JPEG also accepted). Labels are `normal`, `stress`, or `diseased`; lighting is `bright`, `midday`, `dim`, or `night`. Example: `mango_leaf2_stress_dim_shot1.jpg`.
2. The importer keeps original photo bytes unchanged in `data/real/` and refuses to overwrite a file. It validates the name, image format, and file size.
3. Optional metadata can be keyed by filename in `data/real/metadata.csv` with columns `filename,capture_device,location_group,lighting_group,annotator,label_uncertain`.
4. For images in `data/public/`, add `data/public/sources.csv` with columns `filename,dataset_name,url,license,capture_device,location_group,annotator,label_uncertain`. Only include images you downloaded and have the right to use.
5. In a Python 3.11 environment, install dependencies and build the manifest/audit:

   ```powershell
   python -m pip install -r requirements.txt
   python ml/real_leaf_pipeline.py
   ```

   This writes `data/manifest.csv`, `reports/cleaning_log.csv`, and `reports/results_summary.md`. It does not alter source photos.
6. To train/evaluate both models, including frozen ImageNet MobileNetV2 embeddings with a logistic-regression head, run:

   ```powershell
   python ml/real_leaf_pipeline.py --train --imagenet-weights
   ```

   The command uses the bundled ImageNet MobileNetV2 graph under `public/models/mobilenet_v2/`; it downloads neither weights nor leaf images. The classical baseline and transfer model are each trained on 60 generated synthetic images for the synthetic-trained/real-test-only report. The same run separately evaluates the baseline and embedding model using five-fold GroupKFold grouped by plant species on the 30 real photos. This real-data CV is exploratory only. Detailed metrics and split proof are in `reports/evaluation.json`; the report is `reports/results_summary.md`.
7. Generate acceptance evidence:

   ```powershell
   python ml/acceptance_tests.py
   ```

   Logs go to `reports/acceptance_logs/`. AT-03 is PARTIAL: warm cast, reduced brightness, and motion blur are tested on in-memory copies, but this is not a real second-device comparison.

The requested `SRS.pdf` is not present at the project root. T1–T7 are therefore mapped to available evidence files in `reports/compliance_audit.md`, but their original SRS criteria cannot be verified.

## Labels and preprocessing

The real-photo research pipeline maps `normal` → **Healthy**, `stress` → **Visible Stress**, and `diseased` → **Disease Mark**. These are visual screening labels, not clinical or agricultural diagnoses. A shared RGB resize routine feeds training and the Python prediction interface. The existing browser demo has its own legacy model path; it is not the measured Python research model and must not be presented as evaluation evidence.

## Validation

```powershell
npm run lint
npm run build
npx tsx --test src/ml/ml.test.ts
python ml/acceptance_tests.py
```

See [AI_USAGE.md](./AI_USAGE.md), [reports/results_summary.md](./reports/results_summary.md), and [reports/compliance_audit.md](./reports/compliance_audit.md) for limitations and current evidence.
