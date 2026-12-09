import test from 'node:test';
import assert from 'node:assert/strict';
import {
  extractBotanicalFeaturesFromBuffer,
  evaluateAbstention,
  MODEL_INPUT_SIZE,
} from './preprocessing';
import {
  auditDatasetManifest,
  groupAwareSplit,
  selectEvaluationRecords,
  selectSyntheticDemoRecords,
  verifyZeroGroupLeakage,
} from './datasetAudit';
import {
  evaluateLeafGate,
  evaluateStage1SpeciesDecision,
  evaluateStage2DiseaseDecision,
} from './leafGate';
import { computeEvaluationMetrics } from './metrics';
import {
  buildDiagnosticReportPayload,
  computeLesionAttentionMap,
  getVisualScreeningLabel,
  scansToCsv,
} from './lesionMap';
import { PLANT_SPECIES_CLASSES, type DatasetManifestRecord, type ScanPredictionResult } from '../types';

function makeSolidBuffer(
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
  addChecker = false
) {
  const buf = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const delta = addChecker && (x + y) % 2 === 0 ? 35 : 0;
      buf[i] = Math.min(255, r + delta);
      buf[i + 1] = Math.min(255, g + delta);
      buf[i + 2] = Math.min(255, b + delta);
      buf[i + 3] = 255;
    }
  }
  return buf;
}

test('extractBotanicalFeaturesFromBuffer computes normalized RGB and quality flags accurately', () => {
  const sharpGreen = makeSolidBuffer(64, 64, 42, 138, 48, true);
  const res = extractBotanicalFeaturesFromBuffer(sharpGreen, 64, 64);

  assert.equal(res.normalizedRgb.length, MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3);
  assert.equal(res.quality.isBlurry, false);
  assert.equal(res.quality.isDim, false);
  assert.ok(res.quality.foliageCoverage > 0.9);
  assert.equal(res.featureVector.length, 20);
});

test('extractBotanicalFeaturesFromBuffer detects dim, blurry, and warm-cast images', () => {
  const dimFlat = makeSolidBuffer(64, 64, 30, 22, 15, false);
  const res = extractBotanicalFeaturesFromBuffer(dimFlat, 64, 64);

  assert.equal(res.quality.isBlurry, true);
  assert.equal(res.quality.isDim, true);
  assert.equal(res.quality.severeQualityFailure, true);
  assert.ok(res.quality.warnings.length >= 2);
});

test('evaluateLeafGate rejects blurry images, dark images, and non-leaf subjects (dogs, humans, objects)', () => {
  const blurryBuf = makeSolidBuffer(64, 64, 45, 130, 50, false);
  const blurryQuality = extractBotanicalFeaturesFromBuffer(blurryBuf, 64, 64).quality;
  const blurryGate = evaluateLeafGate(blurryQuality, [{ className: 'leaf', probability: 0.7 }]);
  assert.equal(blurryGate.isRecognizableLeaf, false);

  const sharpBlueNonLeaf = makeSolidBuffer(64, 64, 30, 60, 195, true);
  const nonLeafQuality = extractBotanicalFeaturesFromBuffer(sharpBlueNonLeaf, 64, 64).quality;
  const dogGate = evaluateLeafGate(nonLeafQuality, [
    { className: 'Golden retriever', probability: 0.82 },
    { className: 'Labrador retriever', probability: 0.1 },
  ]);
  assert.equal(dogGate.isRecognizableLeaf, false);
  assert.match(dogGate.rejectionReason ?? '', /Unable to identify/i);

  const sharpYellowBlueChecker = makeSolidBuffer(64, 64, 210, 195, 30, true);
  const checkerQuality = extractBotanicalFeaturesFromBuffer(sharpYellowBlueChecker, 64, 64).quality;
  const checkerGate = evaluateLeafGate(checkerQuality, [
    { className: 'wall clock', probability: 0.09 },
    { className: 'crossword puzzle', probability: 0.1 },
  ]);
  assert.equal(checkerGate.isRecognizableLeaf, false);

  const sharpLeaf = makeSolidBuffer(64, 64, 42, 135, 45, true);
  const leafQuality = extractBotanicalFeaturesFromBuffer(sharpLeaf, 64, 64).quality;
  const passGate = evaluateLeafGate(leafQuality, [{ className: 'hibiscus', probability: 0.65 }]);
  assert.equal(passGate.isRecognizableLeaf, true);
});

test('evaluateStage1SpeciesDecision rejects low-confidence or out-of-distribution plants as Unknown / Unsupported Plant', () => {
  const uniformProbs = new Array(PLANT_SPECIES_CLASSES.length).fill(1 / PLANT_SPECIES_CLASSES.length);
  const lowSims = new Array(PLANT_SPECIES_CLASSES.length).fill(0.32);

  const unknownDecision = evaluateStage1SpeciesDecision(uniformProbs, lowSims, 0.35, 0.44);
  assert.equal(unknownDecision.isUnknown, true);
  assert.equal(unknownDecision.identifiedSpecies, 'Unknown / Unsupported Plant');

  const mangoProbs = new Array(PLANT_SPECIES_CLASSES.length).fill(0.01);
  mangoProbs[0] = 0.86; // Mango
  const mangoSims = new Array(PLANT_SPECIES_CLASSES.length).fill(0.3);
  mangoSims[0] = 0.78;

  const mangoDecision = evaluateStage1SpeciesDecision(mangoProbs, mangoSims, 0.35, 0.44);
  assert.equal(mangoDecision.isUnknown, false);
  assert.equal(mangoDecision.identifiedSpecies, 'Mango');
});

test('evaluateStage2DiseaseDecision returns Healthy vs Diseased accurately and respects confidence threshold', () => {
  const sharpLeaf = makeSolidBuffer(64, 64, 42, 135, 45, true);
  const goodQuality = extractBotanicalFeaturesFromBuffer(sharpLeaf, 64, 64).quality;

  const healthyRes = evaluateStage2DiseaseDecision([0.82, 0.08, 0.04, 0.03, 0.03], goodQuality, 0.45);
  assert.equal(healthyRes.abstained, false);
  assert.equal(healthyRes.healthStatus, 'Healthy');
  assert.equal(healthyRes.predictedClass, 'Healthy');

  const blightRes = evaluateStage2DiseaseDecision([0.06, 0.79, 0.07, 0.05, 0.03], goodQuality, 0.45);
  assert.equal(blightRes.abstained, false);
  assert.equal(blightRes.healthStatus, 'Diseased');
  assert.equal(blightRes.predictedClass, 'Leaf Spot & Blight');

  const uncertainRes = evaluateStage2DiseaseDecision([0.28, 0.25, 0.22, 0.15, 0.1], goodQuality, 0.45);
  assert.equal(uncertainRes.abstained, true);
  assert.equal(uncertainRes.healthStatus, 'Uncertain / Not Applicable');
});

test('evaluateAbstention defers when confidence is below threshold or quality fails severely', () => {
  const dimFlat = makeSolidBuffer(64, 64, 25, 20, 15, false);
  const { quality } = extractBotanicalFeaturesFromBuffer(dimFlat, 64, 64);

  const abstainedQuality = evaluateAbstention([0.85, 0.05, 0.05, 0.03, 0.02], quality, 0.58);
  assert.equal(abstainedQuality.abstained, true);

  const sharpGreen = makeSolidBuffer(64, 64, 40, 140, 45, true);
  const goodQuality = extractBotanicalFeaturesFromBuffer(sharpGreen, 64, 64).quality;

  const lowConf = evaluateAbstention([0.42, 0.31, 0.12, 0.1, 0.05], goodQuality, 0.58);
  assert.equal(lowConf.abstained, true);

  const highConf = evaluateAbstention([0.88, 0.05, 0.03, 0.02, 0.02], goodQuality, 0.58);
  assert.equal(highConf.abstained, false);
  assert.equal(highConf.predictedClass, 'Healthy');
});

test('groupAwareSplit enforces zero plant_group_id leakage across train and test for all 15 species', () => {
  const records: DatasetManifestRecord[] = [];
  let idx = 0;

  for (const species of PLANT_SPECIES_CLASSES) {
    for (let g = 1; g <= 4; g++) {
      const gid = `${species.slice(0, 4)}_grp_${g}`;
      for (let shot = 1; shot <= 2; shot++) {
        idx++;
        records.push({
          image_id: `img_${idx}`,
          plant_species: species,
          label: shot === 1 ? 'Healthy' : 'Leaf Spot & Blight',
          plant_group_id: gid,
          capture_device: 'Redmi_Note_12',
          location_group: 'Orchard_A',
          lighting_group: g === 4 ? 'warm_indoor' : 'daylight_outdoor',
          annotator: 'team',
          license: 'CC-BY-4.0',
          image_url: `/calibration-dataset/img_${idx}.png`,
          sha256: `hash_${idx}`,
          blur_variance: 120,
          mean_brightness: 130,
        });

      }
    }
  }

  records.push({
    ...records[0],
    image_id: 'img_dup',
  });

  const audit = auditDatasetManifest(records);
  assert.equal(audit.duplicateGroups.length, 1);
  assert.equal(Object.keys(audit.speciesCounts).length, 15);

  const split = groupAwareSplit(records, { testRatio: 0.25, deduplicate: true });
  assert.equal(split.duplicatesRemoved, 1);

  const leakage = verifyZeroGroupLeakage(split.train, split.test);
  assert.equal(leakage.isClean, true);
  assert.equal(leakage.leakedGroups.length, 0);
  assert.ok(split.train.length > 0 && split.test.length > 0);

  const testSpecies = new Set(split.test.map((r) => r.plant_species));
  assert.equal(testSpecies.size, 15);
});

test('selectEvaluationRecords excludes synthetic demos and unclassified legacy manifest records', () => {
  const base: DatasetManifestRecord = {
    image_id: 'photo_1',
    plant_species: 'Mango',
    label: 'Healthy',
    plant_group_id: 'mango_leaf1',
    capture_device: 'phone',
    location_group: 'garden',
    lighting_group: 'daylight_outdoor',
    annotator: 'owner',
    license: 'own photos, consented, project use',
    image_url: '/user-uploads/photo.jpg',
    sha256: 'hash',
  };
  const selected = selectEvaluationRecords([
    { ...base, source: 'synthetic_demo', image_id: 'synthetic' },
    { ...base, source: 'legacy_unknown', image_id: 'legacy' },
    { ...base, source: 'real_upload', image_id: 'real' },
  ]);
  assert.deepEqual(selected.map((record) => record.image_id), ['real']);
});

test('selectSyntheticDemoRecords never includes real or unclassified records', () => {
  const base: DatasetManifestRecord = {
    image_id: 'photo_1',
    plant_species: 'Mango',
    label: 'Healthy',
    plant_group_id: 'mango_leaf1',
    capture_device: 'phone',
    location_group: 'garden',
    lighting_group: 'daylight_outdoor',
    annotator: 'owner',
    license: 'own photos, consented, project use',
    image_url: '/user-uploads/photo.jpg',
    sha256: 'hash',
  };
  const selected = selectSyntheticDemoRecords([
    { ...base, source: 'synthetic_demo', image_id: 'synthetic' },
    { ...base, source: 'legacy_unknown', image_id: 'legacy' },
    { ...base, source: 'real_upload', image_id: 'real' },
  ]);
  assert.deepEqual(selected.map((record) => record.image_id), ['synthetic']);
});

test('computeEvaluationMetrics accurately calculates confusion matrix, recall, F1, and selective accuracy', () => {
  const res = computeEvaluationMetrics([
    {
      trueLabel: 'Healthy',
      probabilities: [0.9, 0.05, 0.02, 0.02, 0.01],
      lightingGroup: 'daylight_outdoor',
      abstained: false,
    },
    {
      trueLabel: 'Leaf Spot & Blight',
      probabilities: [0.1, 0.8, 0.05, 0.03, 0.02],
      lightingGroup: 'daylight_outdoor',
      abstained: false,
    },
    {
      trueLabel: 'Leaf Spot & Blight',
      probabilities: [0.45, 0.4, 0.05, 0.05, 0.05],
      lightingGroup: 'warm_indoor',
      abstained: true,
    },
  ]);

  assert.equal(res.confusionMatrix[0][0], 1);
  assert.equal(res.confusionMatrix[1][1], 1);
  assert.equal(res.confusionMatrix[1][0], 1);
  assert.ok(Math.abs(res.accuracy - 2 / 3) < 1e-6);
  assert.equal(res.selectiveAccuracy, 1);
  assert.ok(Math.abs(res.abstentionRate - 1 / 3) < 1e-6);
});

test('computeLesionAttentionMap segments healthy green vs chlorosis and necrosis accurately', () => {
  const buf = makeSolidBuffer(10, 10, 42, 138, 46, false);
  // Set top-left 2x10 (20 pixels) to yellow chlorosis and 1x10 (10 pixels) to brown necrosis
  for (let i = 0; i < 20; i++) {
    buf[i * 4] = 210;
    buf[i * 4 + 1] = 195;
    buf[i * 4 + 2] = 45;
  }
  for (let i = 20; i < 30; i++) {
    buf[i * 4] = 110;
    buf[i * 4 + 1] = 65;
    buf[i * 4 + 2] = 35;
  }

  const map = computeLesionAttentionMap(buf, 10, 10);
  assert.equal(map.healthyGreenPct, 70);
  assert.equal(map.chloroticYellowPct, 20);
  assert.equal(map.necroticBlightPct, 10);
  assert.equal(map.totalAffectedPct, 30);
  assert.equal(map.heatmapRgba.length, 400);
});

test('computeLesionAttentionMap ignores white studio background connected to edges while keeping interior mildew', () => {
  // White studio border (20x20) with centered 8x8 green leaf and a 2x2 white mildew spot inside
  const w = 20;
  const h = 20;
  const buf = makeSolidBuffer(w, h, 240, 240, 240, false);
  for (let y = 6; y < 14; y++) {
    for (let x = 6; x < 14; x++) {
      const idx = (y * w + x) * 4;
      buf[idx] = 42;
      buf[idx + 1] = 135;
      buf[idx + 2] = 46;
    }
  }
  // Interior mildew spot at (9..10, 9..10)
  for (let y = 9; y <= 10; y++) {
    for (let x = 9; x <= 10; x++) {
      const idx = (y * w + x) * 4;
      buf[idx] = 225;
      buf[idx + 1] = 226;
      buf[idx + 2] = 224;
    }
  }

  const map = computeLesionAttentionMap(buf, w, h);
  assert.ok(map.healthyGreenPct > 90);
  assert.ok(map.mildewWhitePct > 4 && map.mildewWhitePct < 10);
});

test('screening exports avoid presenting classifier labels as a diagnosis', () => {
  const sampleScan: ScanPredictionResult = {
    id: 'SCAN-100',
    timestamp: '2026-12-01T10:00:00.000Z',
    imageName: 'mango_leaf,1.jpg',
    imageDataUrl: 'data:image/jpeg;base64,abc',
    identifiedPlantId: 'mango',
    identifiedPlantName: 'Mango',
    plantConfidence: 0.91,
    plantTopCandidates: [{ species: 'Mango', probability: 0.91 }],
    isUnknownOrNonLeaf: false,
    healthStatus: 'Healthy',
    predictedClass: 'Healthy',
    diseaseConfidence: 0.94,
    diseaseProbabilities: [{ label: 'Healthy', probability: 0.94 }],
    matchedDisease: null,
    modelArchitecture: 'Two-Stage MobileNetV2 Transfer Pipeline',
    modelDataSource: 'synthetic_demo',
    quality: {
      width: 128,
      height: 128,
      blurVariance: 145,
      meanBrightness: 132,
      warmthShift: 0.02,
      foliageCoverage: 0.65,
      isBlurry: false,
      isDim: false,
      isOverexposed: false,
      isWarmCast: false,
      isLowFoliage: false,
      warnings: [],
      severeQualityFailure: false,
    },
    savedToHistory: true,
    preprocessingSpec: 'Resize 224x224',
  };

  const csv = scansToCsv([sampleScan]);
  assert.match(csv, /^Scan_ID,/);
  assert.match(csv, /"mango_leaf,1\.jpg"/);
  assert.match(csv, /SYNTHETIC DEMO/);
  assert.match(csv, /Mango,91\.0,Healthy-like appearance/);

  const report = buildDiagnosticReportPayload(sampleScan);
  assert.equal(report.stage1PlantIdentification.identifiedPlantName, 'Mango');
  assert.equal(report.scan.modelDataSource, 'synthetic_demo');
  assert.match(report.disclaimer, /not an agricultural diagnosis/i);
  assert.equal(report.visualPatternScreening.result, 'Healthy-like appearance');
  assert.equal(getVisualScreeningLabel({ ...sampleScan, healthStatus: 'Diseased' }), 'Pattern flagged for human review');
});
