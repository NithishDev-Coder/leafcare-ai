# LeafLens Under Changing Light — Real-photo results

> Real-photo metrics and synthetic-only demo metrics are reported in separate sections. Real photos in the test-only experiment were never used for training or model selection.
> **REAL TEST:** all 30 real photos are test-only for synthetic-trained evaluation.
> **SYNTHETIC DEMO:** generated images are used for training and separate synthetic holdout metrics only.

## Dataset sources and licenses
| Source | License | Records |
|---|---|---:|
| data/real | own photos, consented, project use | 30 |

## Counts
- Total valid manifest images: 30
- Per class: `{"Disease Mark": 15, "Healthy": 15}`
- Per species: `{"almond": 2, "banana": 2, "custard apple": 2, "grapes": 2, "guava": 2, "hibiscus": 2, "jackfruit": 2, "mango": 2, "moringa": 2, "neem": 2, "papaya": 2, "pomegranate": 2, "spinach": 2, "star gooseberry": 2, "tomato": 2}`
- Per lighting group: `{"mixed": 30}`

| Class | Count |
|---|---:|
| Healthy | 15 |
| Visible Stress | 0 |
| Disease Mark | 15 |
- **Small dataset warning:** Visible Stress has 0 images (<15).

| Lighting group | Count |
|---|---:|
| bright | 0 |
| indoor | 0 |
| mixed | 30 |

## Cleaning summary
- Cleaning-log records: 30; status counts: `{"included": 29, "included_with_warning": 1}`.
- Missing from totals: none. All 30 source photos were copied, decoded, and included in the real test manifest.
- Duplicate hashes and perceptual-hash candidates, blur, brightness, and label_uncertain flags are in `reports/cleaning_log.csv`. Raw images were not changed.

## Split proof and settings
- Fixed seed: 2026; all 30 real photos are test-only; 60 synthetic demo samples are training-only.
- Normal real test: all 30 real photos, with a unique plant_id per physical file; no real photo was used for training.
- All real photos currently carry the user-specified lighting value `mixed`; no lighting-shift comparison is claimed.
- Capture device `[my phone model]` is a literal user-provided placeholder, not a verified phone model. No real device comparison is claimed.
- Image size: 224x224 RGB. Inference and training call the same `prepare_image` function.
- Quality/abstention thresholds: Laplacian variance <42, brightness <55, top confidence <0.58.
- Classical model: fixed 16-bin RGB histogram + HOG-style features with a standardized RBF SVC; probabilities use SVC probability calibration, not softmax of decision margins.
- Transfer model: frozen ImageNet-pretrained MobileNetV2 average-pooled embeddings with a standardized logistic-regression head. The bundled local TFJS graph in `public/models/mobilenet_v2/` is used; no leaf images or model weights are downloaded.
- Train/test split sizes and plant-group proof: `{"normal_leaked_plant_ids": [], "normal_test_images": 30, "normal_test_plants": 30, "normal_train_images": 60, "normal_train_plants": 60, "real_photos_test_images": 30, "real_photos_train_images": 0, "real_test_groups_unique_by_image": 30}`
- Models with evaluation runs in this report: baseline, mobilenetv2; a model/test heading with N/A indicates no eligible predictions were produced.


## Synthetic-only holdout results — SYNTHETIC DEMO (not real-world evidence)

### baseline — held-out synthetic samples
- Count: 15; accuracy: 0.8000; macro-F1: 0.7802; ECE: 0.2226; abstention: 0.1333; selective accuracy: 0.7692307692307693
- Confusion matrix (rows=true, columns=predicted; Healthy, Visible Stress, Disease Mark): `[[5, 0, 0], [0, 2, 3], [0, 0, 5]]`
| Class | Count | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 5 | 1.0000 | 1.0000 | 1.0000 |
| Visible Stress | 5 | 1.0000 | 0.4000 | 0.5714 |
| Disease Mark | 5 | 0.6250 | 1.0000 | 0.7692 |
| Lighting | Count | Accuracy | Abstention rate |
|---|---:|---:|---:|
| bright | 5 | 0.8000 | 0.0000 |
| indoor | 10 | 0.8000 | 0.2000 |

### mobilenetv2 — held-out synthetic samples
- Count: 15; accuracy: 1.0000; macro-F1: 1.0000; ECE: 0.0012; abstention: 0.0000; selective accuracy: 1.0
- Confusion matrix (rows=true, columns=predicted; Healthy, Visible Stress, Disease Mark): `[[5, 0, 0], [0, 5, 0], [0, 0, 5]]`
| Class | Count | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 5 | 1.0000 | 1.0000 | 1.0000 |
| Visible Stress | 5 | 1.0000 | 1.0000 | 1.0000 |
| Disease Mark | 5 | 1.0000 | 1.0000 | 1.0000 |
| Lighting | Count | Accuracy | Abstention rate |
|---|---:|---:|---:|
| bright | 5 | 1.0000 | 0.0000 |
| indoor | 10 | 1.0000 | 0.0000 |

## Synthetic-trained / real-photo test-only results — REAL TEST

**Plain interpretation:** The previous synthetic-trained classical baseline predicted `Disease Mark` for all 30 real photos. Its 50% accuracy is exactly the majority-class constant-guesser accuracy for this balanced 15/15 test set; it is not a working classifier.

### Degenerate baseline investigation
- Previous run predictions: `{"Disease Mark": 30}`.
- Previous normal-test confidence min/max: `0.6928710341453552` / `0.6929154992103577`; unique values rounded to four decimals: `1`.
- The earlier, incorrectly named `lighting_shift_test` also predicted `{"Disease Mark": 30}` with confidence `0.688635528087616`–`0.688635528087616`; that split was not an actual lighting comparison.
- Previous decision-function standard deviation by class across real photos: `[1.9638612424497685e-05, 3.131198433712515e-06, 2.1537873293488746e-05]`.
- Majority-class reference: always predict `Disease Mark` -> `15/30` = `0.5000` accuracy.
- Cause from observed code/data: The generated synthetic training images are full-frame random RGB noise fields with class-coded average colors and a few artificial marks, unlike real leaf photos. On the prior real evaluation, the RBF SVC assigned all real images to Disease Mark and produced almost invariant margins. The old implementation converted those decision margins through softmax and presented the result as confidence; decision margins are not calibrated probabilities.
- Confidence issue: the previous implementation applied softmax to SVC decision margins and treated them as probabilities. That is not calibrated confidence; near-constant scores are consistent with an out-of-distribution synthetic-to-real feature mismatch.

### baseline — 30 real photos (test only)
- Count: 30; accuracy: 0.5000; macro-F1: 0.3333; ECE: 0.3399; abstention: 0.0333; selective accuracy: 0.5172413793103449
- Confusion matrix (rows=true, columns=predicted; Healthy, Disease Mark): `[[0, 15], [0, 15]]`
| Class | Count | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 15 | 0.0000 | 0.0000 | 0.0000 |
| Disease Mark | 15 | 0.5000 | 1.0000 | 0.6667 |
| Lighting | Count | Accuracy | Abstention rate |
|---|---:|---:|---:|
| mixed | 30 | 0.5000 | 0.0333 |

### mobilenetv2 — 30 real photos (test only)
- Count: 30; accuracy: 0.4000; macro-F1: 0.2769; ECE: 0.5951; abstention: 0.0333; selective accuracy: 0.3793103448275862
- Confusion matrix (rows=true, columns=predicted; Healthy, Visible Stress, Disease Mark): `[[9, 0, 6], [0, 0, 0], [7, 5, 3]]`
| Class | Count | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 15 | 0.5625 | 0.6000 | 0.5806 |
| Visible Stress | 0 | 0.0000 | 0.0000 | 0.0000 |
| Disease Mark | 15 | 0.3333 | 0.2000 | 0.2500 |
| Lighting | Count | Accuracy | Abstention rate |
|---|---:|---:|---:|
| mixed | 30 | 0.4000 | 0.0333 |


## REAL-DATA leave-species-out cross-validation

> **VERY SMALL DATASET WARNING: 30 images, 2 classes. Exploratory only; not a reliable generalization estimate.**
- GroupKFold: 5 folds; group = `plant_species`; every held-out species is absent from that fold's training set. Parameters were fixed in advance; no model/threshold tuning used real test photos.

### classical_baseline

| Fold | Held-out species | N | Accuracy | Macro-F1 | Per-class recall | ECE | Abstention |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | guava, neem, tomato | 6 | 0.5000 | 0.4857 | `{"Disease Mark": 0.6666666666666666, "Healthy": 0.3333333333333333}` | 0.0073 | 1.0000 |
| 2 | grapes, moringa, star gooseberry | 6 | 0.3333 | 0.2500 | `{"Disease Mark": 0.0, "Healthy": 0.6666666666666666}` | 0.2154 | 0.8333 |
| 3 | custard apple, mango, spinach | 6 | 0.3333 | 0.2500 | `{"Disease Mark": 0.6666666666666666, "Healthy": 0.0}` | 0.1923 | 1.0000 |
| 4 | banana, jackfruit, pomegranate | 6 | 0.3333 | 0.2500 | `{"Disease Mark": 0.6666666666666666, "Healthy": 0.0}` | 0.2038 | 0.8333 |
| 5 | almond, hibiscus, papaya | 6 | 0.6667 | 0.6667 | `{"Disease Mark": 0.6666666666666666, "Healthy": 0.6666666666666666}` | 0.1474 | 1.0000 |
| **Mean** | — | — | **0.4333** | **0.3805** | — | **0.1532** | **0.9333** |
- Mean per-class recall across folds: `{"Disease Mark": 0.5333333333333333, "Healthy": 0.3333333333333333}`.

- Pooled confusion matrix (rows/columns `Healthy, Disease Mark`): `[[5, 10], [7, 8]]`.
- Pooled per-class recall: `{"Disease Mark": 0.5333333333333333, "Healthy": 0.3333333333333333}`.

### mobilenetv2_embeddings

| Fold | Held-out species | N | Accuracy | Macro-F1 | Per-class recall | ECE | Abstention |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | guava, neem, tomato | 6 | 1.0000 | 1.0000 | `{"Disease Mark": 1.0, "Healthy": 1.0}` | 0.1707 | 0.1667 |
| 2 | grapes, moringa, star gooseberry | 6 | 1.0000 | 1.0000 | `{"Disease Mark": 1.0, "Healthy": 1.0}` | 0.0740 | 0.0000 |
| 3 | custard apple, mango, spinach | 6 | 0.8333 | 0.8286 | `{"Disease Mark": 1.0, "Healthy": 0.6666666666666666}` | 0.2469 | 0.0000 |
| 4 | banana, jackfruit, pomegranate | 6 | 1.0000 | 1.0000 | `{"Disease Mark": 1.0, "Healthy": 1.0}` | 0.1157 | 0.0000 |
| 5 | almond, hibiscus, papaya | 6 | 1.0000 | 1.0000 | `{"Disease Mark": 1.0, "Healthy": 1.0}` | 0.0632 | 0.0000 |
| **Mean** | — | — | **0.9667** | **0.9657** | — | **0.1341** | **0.0333** |
- Mean per-class recall across folds: `{"Disease Mark": 1.0, "Healthy": 0.9333333333333332}`.

- Pooled confusion matrix (rows/columns `Healthy, Disease Mark`): `[[14, 1], [0, 15]]`.
- Pooled per-class recall: `{"Disease Mark": 1.0, "Healthy": 0.9333333333333333}`.

## AT-03 substitute: synthetic perturbation of real photos, not a real second device

All modifications were made to in-memory copies of held-out fold images only. Each fold model was fit on the unmodified training folds; no real test labels or perturbation results were used to tune parameters. These are controlled image perturbations, not a device comparison.
- Fixed perturbations: warm cast RGB gains `(1.18, 1.00, 0.82)`; brightness multiplier `0.65`; horizontal motion-blur kernel `1x9`.

| Perturbation | Model | Before accuracy | After accuracy | Before abstention | After abstention |
|---|---|---:|---:|---:|---:|
| warm_colour_cast | classical_baseline | 0.4333 | 0.3667 | 0.9333 | 0.9333 |
| warm_colour_cast | mobilenetv2_embeddings | 0.9667 | 0.9333 | 0.0333 | 0.0667 |
| reduced_brightness | classical_baseline | 0.4333 | 0.4667 | 0.9333 | 0.9667 |
| reduced_brightness | mobilenetv2_embeddings | 0.9667 | 0.8667 | 0.0333 | 0.0667 |
| motion_blur | classical_baseline | 0.4333 | 0.4000 | 0.9333 | 0.9667 |
| motion_blur | mobilenetv2_embeddings | 0.9667 | 0.8333 | 0.0333 | 0.3333 |
## Three most informative wrong predictions
1. ![Wrong prediction example](<../data/real/guava_leaf13_normal_mixed_shot1.png>). Image `data/real/guava_leaf13_normal_mixed_shot1.png`; baseline / normal_test; reference `Healthy`; predicted `Disease Mark` at confidence 0.83984196. Reason: The reference label is Healthy, but the synthetic-trained baseline predicted Disease Mark. It may have confused leaf texture or background patterns with the synthetic lesion examples.
2. ![Wrong prediction example](<../data/real/banana_leaf10_normal_mixed_shot1.png>). Image `data/real/banana_leaf10_normal_mixed_shot1.png`; baseline / normal_test; reference `Healthy`; predicted `Disease Mark` at confidence 0.83984214. Reason: The reference label is Healthy, but the synthetic-trained baseline predicted Disease Mark. It may have confused leaf texture or background patterns with the synthetic lesion examples.
3. ![Wrong prediction example](<../data/real/custard-apple_leaf11_normal_mixed_shot1.png>). Image `data/real/custard-apple_leaf11_normal_mixed_shot1.png`; baseline / normal_test; reference `Healthy`; predicted `Disease Mark` at confidence 0.83984423. Reason: The reference label is Healthy, but the synthetic-trained baseline predicted Disease Mark. It may have confused leaf texture or background patterns with the synthetic lesion examples.

## Acceptance outcomes
- AT-01: PASS; AT-02: PASS; AT-03: PARTIAL.
- AT-01/AT-02 unit fixture measurements in `reports/acceptance_logs/acceptance.log` are QA evidence only, not model results.
- See `reports/acceptance_logs/acceptance.log` for details; AT-03 lacks a real second-device comparison.

This report does not claim nutrient deficiency or a diagnosis. Filename labels are reference annotations, not expert-confirmed diagnoses.
