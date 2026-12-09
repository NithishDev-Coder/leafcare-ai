import * as mobilenet from '@tensorflow-models/mobilenet';
import * as tf from '@tensorflow/tfjs';
import { INDIAN_PLANTS, matchDiseaseForPlantAndClass } from '../data/indianPlants';
import {
  PATHOLOGY_CLASSES,
  PLANT_SPECIES_CLASSES,
  type DatasetManifestRecord,
  type EvaluationSummary,
  type ImageNetTopPrediction,
  type ImageQualityMetrics,
  type LightingGroup,
  type ScanPredictionResult,
} from '../types';
import {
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
import { computeEvaluationMetrics, type PredictionEvalSample } from './metrics';
import { extractBotanicalFeaturesFromBuffer, PREPROCESSING_SPEC } from './preprocessing';

export const MOBILENET_LOCAL_URL = '/models/mobilenet_v2/model.json';
export const MOBILENET_EMBEDDING_DIM = 1280;
export const BOTANICAL_FEATURE_DIM = 20;

export interface TwoStageModelBundle {
  mobilenetModel: mobilenet.MobileNet;
  stage1Model: tf.LayersModel;
  stage2Model: tf.LayersModel;
  speciesCentroids: number[][];
  featureMean: number[];
  featureStd: number[];
  stage1Eval: EvaluationSummary;
  stage2Eval: EvaluationSummary;
}

interface ExtractedSample {
  record: DatasetManifestRecord;
  embedding: number[]; // L2-normalized 1280-D MobileNetV2 embedding
  featureVector: number[]; // 20-D botanical feature vector
  quality: ImageQualityMetrics;
}

let cachedMobileNetPromise: Promise<mobilenet.MobileNet> | null = null;
const cachedFeatureStore = new Map<
  string,
  { embedding: number[]; featureVector: number[]; quality: ImageQualityMetrics }
>();

export async function loadMobileNetV2Backbone(): Promise<mobilenet.MobileNet> {
  await tf.ready();
  if (!cachedMobileNetPromise) {
    cachedMobileNetPromise = mobilenet.load({
      version: 2,
      alpha: 1.0,
      modelUrl: MOBILENET_LOCAL_URL,
      inputRange: [0, 1],
    });
  }
  return cachedMobileNetPromise;
}

export async function loadImagePixelsFromSource(
  src: string,
  targetEvalSize = 128
): Promise<{
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  canvas224: HTMLCanvasElement;
}> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = targetEvalSize;
      canvas.height = targetEvalSize;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        reject(new Error('Could not initialize 2D canvas context for quality preprocessing.'));
        return;
      }
      ctx.drawImage(img, 0, 0, targetEvalSize, targetEvalSize);
      const imageData = ctx.getImageData(0, 0, targetEvalSize, targetEvalSize);

      const canvas224 = document.createElement('canvas');
      canvas224.width = 224;
      canvas224.height = 224;
      const ctx224 = canvas224.getContext('2d');
      if (!ctx224) {
        reject(new Error('Could not initialize 224x224 canvas context for MobileNetV2.'));
        return;
      }
      ctx224.drawImage(img, 0, 0, 224, 224);

      resolve({
        rgba: imageData.data,
        width: targetEvalSize,
        height: targetEvalSize,
        canvas224,
      });
    };
    img.onerror = () => reject(new Error(`Failed to decode image at ${src.slice(0, 80)}`));
    img.src = src;
  });
}

function l2Normalize(vec: ArrayLike<number>): number[] {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    normSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(normSq) || 1;
  const out = new Array<number>(vec.length);
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] / norm;
  }
  return out;
}

function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

function computeFeatureStats(vectors: number[][]): { mean: number[]; std: number[] } {
  const dims = vectors[0]?.length ?? BOTANICAL_FEATURE_DIM;
  const mean = new Array<number>(dims).fill(0);
  const std = new Array<number>(dims).fill(1);
  if (vectors.length === 0) return { mean, std };

  for (const v of vectors) {
    for (let j = 0; j < dims; j++) {
      mean[j] += v[j];
    }
  }
  for (let j = 0; j < dims; j++) {
    mean[j] /= vectors.length;
  }

  const variance = new Array<number>(dims).fill(0);
  for (const v of vectors) {
    for (let j = 0; j < dims; j++) {
      const d = v[j] - mean[j];
      variance[j] += d * d;
    }
  }
  for (let j = 0; j < dims; j++) {
    std[j] = Math.sqrt(variance[j] / vectors.length) || 1;
  }
  return { mean, std };
}

function standardizeVector(v: number[], mean: number[], std: number[]): number[] {
  return v.map((val, i) => (val - (mean[i] ?? 0)) / (std[i] ?? 1));
}

function combineStage2Features(embedding: number[], standardizedBotanical: number[]): number[] {
  // Combine MobileNetV2 embeddings with chlorophyll/lesion chromaticity cues for disease classification
  const scaledBotanical = standardizedBotanical.map((v) => Math.max(-4, Math.min(4, v)) * 0.42);
  return [...embedding, ...scaledBotanical];
}

function softmaxFromCosine(sims: number[], temperature = 12): number[] {
  const scaled = sims.map((s) => s * temperature);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((x) => Math.exp(x - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function buildStage1SpeciesHead(inputDim: number, numSpecies: number): tf.LayersModel {
  const model = tf.sequential();
  model.add(
    tf.layers.dense({
      inputShape: [inputDim],
      units: 72,
      activation: 'elu',
      kernelRegularizer: tf.regularizers.l2({ l2: 0.0005 }),
    })
  );
  model.add(tf.layers.dropout({ rate: 0.18 }));
  model.add(
    tf.layers.dense({
      units: numSpecies,
      activation: 'softmax',
    })
  );
  model.compile({
    optimizer: tf.train.adam(0.0055),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
  return model;
}

function buildStage2DiseaseHead(inputDim: number, numClasses: number): tf.LayersModel {
  const model = tf.sequential();
  model.add(
    tf.layers.dense({
      inputShape: [inputDim],
      units: 48,
      activation: 'elu',
      kernelRegularizer: tf.regularizers.l2({ l2: 0.0012 }),
    })
  );
  model.add(tf.layers.dropout({ rate: 0.2 }));
  model.add(
    tf.layers.dense({
      units: numClasses,
      activation: 'softmax',
    })
  );
  model.compile({
    optimizer: tf.train.adam(0.004),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
  return model;
}

let serverCacheLoaded = false;

async function hydrateServerEmbeddingsCache(): Promise<void> {
  if (serverCacheLoaded) return;
  serverCacheLoaded = true;
  try {
    const resp = await fetch('/api/dataset/embeddings-cache');
    if (!resp.ok) return;
    const data = (await resp.json()) as {
      version?: string;
      entries?: Record<
        string,
        { embedding: number[]; featureVector: number[]; quality: ImageQualityMetrics }
      >;
    };
    if (data?.version === 'mobilenet_v2_1.0_224_v2' && data?.entries) {
      for (const [sha, item] of Object.entries(data.entries)) {
        if (
          item &&
          Array.isArray(item.embedding) &&
          item.embedding.length === MOBILENET_EMBEDDING_DIM &&
          Array.isArray(item.featureVector) &&
          item.quality
        ) {
          cachedFeatureStore.set(sha, item);
        }
      }
    }
  } catch {
    // Cache hydration is optional
  }
}

async function persistServerEmbeddingsCache(
  newEntries: Record<
    string,
    { embedding: number[]; featureVector: number[]; quality: ImageQualityMetrics }
  >
): Promise<void> {
  if (Object.keys(newEntries).length === 0) return;
  try {
    await fetch('/api/dataset/embeddings-cache', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        version: 'mobilenet_v2_1.0_224_v2',
        entries: newEntries,
      }),
    });
  } catch {
    // Persistence is optional
  }
}

async function extractSamplesWithBackbone(
  records: DatasetManifestRecord[],
  net: mobilenet.MobileNet,
  onProgress?: (done: number, total: number) => void
): Promise<ExtractedSample[]> {
  await hydrateServerEmbeddingsCache();

  const results: ExtractedSample[] = new Array<ExtractedSample>(records.length);
  const uncachedIndices: number[] = [];

  for (let i = 0; i < records.length; i++) {
    const rec = records[i];
    const cacheKey = rec.sha256 || rec.image_url;
    const cached = cachedFeatureStore.get(cacheKey);
    if (cached) {
      results[i] = { record: rec, ...cached };
    } else {
      uncachedIndices.push(i);
    }
  }

  if (uncachedIndices.length === 0) {
    onProgress?.(records.length, records.length);
    return results;
  }

  const BATCH_SIZE = 15;
  let processed = records.length - uncachedIndices.length;

  for (let start = 0; start < uncachedIndices.length; start += BATCH_SIZE) {
    const chunkIndices = uncachedIndices.slice(start, start + BATCH_SIZE);
    const loadedChunk = await Promise.all(
      chunkIndices.map((idx) => loadImagePixelsFromSource(records[idx].image_url, 128))
    );

    const botanicalBatch = loadedChunk.map((loaded) =>
      extractBotanicalFeaturesFromBuffer(loaded.rgba, loaded.width, loaded.height)
    );

    // Run a single batched MobileNetV2 forward pass for the entire chunk
    const embTensor = tf.tidy(() => {
      const imgs = loadedChunk.map((loaded) => tf.browser.fromPixels(loaded.canvas224));
      const stacked = tf.stack(imgs); // [B, 224, 224, 3]
      return net.infer(stacked as unknown as tf.Tensor3D, true);
    });
    const embFlat = await embTensor.data();
    embTensor.dispose();

    const chunkForCache: Record<
      string,
      { embedding: number[]; featureVector: number[]; quality: ImageQualityMetrics }
    > = {};

    for (let j = 0; j < chunkIndices.length; j++) {
      const idx = chunkIndices[j];
      const rec = records[idx];
      const offset = j * MOBILENET_EMBEDDING_DIM;
      const rawEmb = embFlat.subarray(offset, offset + MOBILENET_EMBEDDING_DIM);
      const embedding = l2Normalize(rawEmb).map((v) => Number(v.toFixed(6)));
      const item = {
        embedding,
        featureVector: botanicalBatch[j].featureVector.map((v) => Number(v.toFixed(6))),
        quality: botanicalBatch[j].quality,
      };
      const cacheKey = rec.sha256 || rec.image_url;
      cachedFeatureStore.set(cacheKey, item);
      if (rec.sha256) {
        chunkForCache[rec.sha256] = item;
      }
      results[idx] = { record: rec, ...item };
    }

    await persistServerEmbeddingsCache(chunkForCache);

    processed += chunkIndices.length;
    onProgress?.(processed, records.length);
    // Yield briefly to keep UI responsive
    await new Promise((r) => setTimeout(r, 0));
  }

  return results;
}

function computeSpeciesCentroids(trainSamples: ExtractedSample[]): number[][] {
  return PLANT_SPECIES_CLASSES.map((species) => {
    const matching = trainSamples.filter((s) => s.record.plant_species === species);
    if (matching.length === 0) {
      return new Array<number>(MOBILENET_EMBEDDING_DIM).fill(0);
    }
    const sum = new Array<number>(MOBILENET_EMBEDDING_DIM).fill(0);
    for (const sample of matching) {
      for (let j = 0; j < MOBILENET_EMBEDDING_DIM; j++) {
        sum[j] += sample.embedding[j];
      }
    }
    for (let j = 0; j < MOBILENET_EMBEDDING_DIM; j++) {
      sum[j] /= matching.length;
    }
    return l2Normalize(sum);
  });
}

export async function trainAndEvaluateTwoStageModels(
  records: DatasetManifestRecord[],
  options: {
    dataSource?: 'real' | 'synthetic_demo';
    holdoutLightingGroup?: LightingGroup | 'none';
    abstentionThreshold?: number;
    stage1Epochs?: number;
    stage2Epochs?: number;
    onLog?: (msg: string) => void;
    onEpoch?: (
      modelId: 'stage1_plant_mobilenetv2' | 'stage2_disease_mobilenetv2',
      epoch: number,
      totalEpochs: number,
      loss: number,
      accuracy: number
    ) => void;
  } = {}
): Promise<TwoStageModelBundle> {
  const {
    dataSource = 'real',
    holdoutLightingGroup = 'none',
    abstentionThreshold = 0.45,
    stage1Epochs = 52,
    stage2Epochs = 36,
    onLog,
    onEpoch,
  } = options;

  const evaluationRecords =
    dataSource === 'synthetic_demo'
      ? selectSyntheticDemoRecords(records)
      : selectEvaluationRecords(records);
  if (dataSource === 'synthetic_demo' && evaluationRecords.length !== records.length) {
    throw new Error('Synthetic demo training accepts only records tagged synthetic_demo.');
  }
  if (evaluationRecords.length === 0) {
    throw new Error(
      dataSource === 'synthetic_demo'
        ? 'No synthetic demo records are available.'
        : 'No real or consented image records are available. Synthetic demo data is excluded from real-photo evaluations.'
    );
  }

  onLog?.(
    `${dataSource === 'synthetic_demo' ? 'SYNTHETIC DEMO · ' : ''}Loading local ImageNet-pretrained MobileNetV2 (v2 1.0_224) backbone...`
  );
  const net = await loadMobileNetV2Backbone();

  onLog?.('Running species-stratified plant-group split & SHA-256 deduplication...');
  const split = groupAwareSplit(evaluationRecords, {
    testRatio: 0.25,
    seed: 2026,
    deduplicate: true,
    holdoutLightingGroup,
  });

  const leakage = verifyZeroGroupLeakage(split.train, split.test);
  if (!leakage.isClean) {
    throw new Error(`Group leakage detected: ${leakage.leakedGroups.join(', ')}`);
  }

  onLog?.(
    `Split complete: ${split.train.length} train (${split.trainGroupIds.length} plant groups), ${split.test.length} test (${split.testGroupIds.length} plant groups), ${split.duplicatesRemoved} duplicates removed.`
  );

  onLog?.('Extracting 1280-D MobileNetV2 embeddings & 20-D botanical features...');
  const trainSamples = await extractSamplesWithBackbone(split.train, net, (done, total) => {
    onLog?.(`Extracted train MobileNetV2 embeddings: ${done}/${total}`);
  });
  const testSamples = await extractSamplesWithBackbone(split.test, net, (done, total) => {
    onLog?.(`Extracted test MobileNetV2 embeddings: ${done}/${total}`);
  });

  if (trainSamples.length < 15 || testSamples.length < 5) {
    throw new Error('Insufficient train/test specimens in dataset manifest.');
  }

  // Stage 1: Automatic 15-Species Plant Identification Head
  onLog?.('Training Stage 1 Head: Automatic Plant Species Classifier (15 Indian Species)...');
  const speciesCentroids = computeSpeciesCentroids(trainSamples);
  const numSpecies = PLANT_SPECIES_CLASSES.length;
  const trainS1YIdx = trainSamples.map((s) => {
    const idx = PLANT_SPECIES_CLASSES.indexOf(s.record.plant_species);
    return idx >= 0 ? idx : 0;
  });
  const testS1YIdx = testSamples.map((s) => {
    const idx = PLANT_SPECIES_CLASSES.indexOf(s.record.plant_species);
    return idx >= 0 ? idx : 0;
  });

  const trainS1X = tf.tensor2d(trainSamples.map((s) => s.embedding));
  const testS1X = tf.tensor2d(testSamples.map((s) => s.embedding));
  const trainS1Y = tf.oneHot(tf.tensor1d(trainS1YIdx, 'int32'), numSpecies);
  const testS1Y = tf.oneHot(tf.tensor1d(testS1YIdx, 'int32'), numSpecies);

  const stage1Model = buildStage1SpeciesHead(MOBILENET_EMBEDDING_DIM, numSpecies);
  const stage1History: EvaluationSummary['trainingHistory'] = [];

  await stage1Model.fit(trainS1X, trainS1Y, {
    epochs: stage1Epochs,
    batchSize: Math.min(16, trainSamples.length),
    shuffle: true,
    validationData: [testS1X, testS1Y],
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        const loss = Number(logs?.loss ?? 0);
        const acc = Number(logs?.acc ?? logs?.accuracy ?? 0);
        const valLoss = logs?.val_loss !== undefined ? Number(logs.val_loss) : undefined;
        const valAcc =
          logs?.val_acc !== undefined
            ? Number(logs.val_acc)
            : logs?.val_accuracy !== undefined
            ? Number(logs.val_accuracy)
            : undefined;
        stage1History.push({ epoch: epoch + 1, loss, accuracy: acc, valLoss, valAccuracy: valAcc });
        onEpoch?.('stage1_plant_mobilenetv2', epoch + 1, stage1Epochs, loss, acc);
      },
    },
  });

  const s1PredTensor = stage1Model.predict(testS1X) as tf.Tensor;
  const s1PredArray = (await s1PredTensor.array()) as number[][];
  s1PredTensor.dispose();

  const stage1EvalSamples: PredictionEvalSample[] = testSamples.map((s, idx) => {
    const probs = s1PredArray[idx];
    const sims = speciesCentroids.map((c) => cosineSimilarity(s.embedding, c));
    const cosProbs = softmaxFromCosine(sims, 12);
    const blendedProbs = probs.map((p, i) => 0.72 * p + 0.28 * (cosProbs[i] ?? 0));
    const decision = evaluateStage1SpeciesDecision(blendedProbs, sims, 0.35, 0.34);
    return {
      trueLabel: s.record.plant_species,
      probabilities: blendedProbs,
      lightingGroup: s.record.lighting_group,
      abstained: decision.isUnknown,
    };
  });
  const stage1Metrics = computeEvaluationMetrics(stage1EvalSamples, PLANT_SPECIES_CLASSES);

  trainS1X.dispose();
  testS1X.dispose();
  trainS1Y.dispose();
  testS1Y.dispose();

  // Stage 2: Automatic Leaf Health & Disease Classification Head
  onLog?.('Training Stage 2 Head: Leaf Health & Disease Classifier (5 Pathology Classes)...');
  const { mean, std } = computeFeatureStats(trainSamples.map((s) => s.featureVector));
  const trainCombined = trainSamples.map((s) =>
    combineStage2Features(s.embedding, standardizeVector(s.featureVector, mean, std))
  );
  const testCombined = testSamples.map((s) =>
    combineStage2Features(s.embedding, standardizeVector(s.featureVector, mean, std))
  );

  const numDiseaseClasses = PATHOLOGY_CLASSES.length;
  const trainS2YIdx = trainSamples.map((s) => PATHOLOGY_CLASSES.indexOf(s.record.label));
  const testS2YIdx = testSamples.map((s) => PATHOLOGY_CLASSES.indexOf(s.record.label));

  const trainS2X = tf.tensor2d(trainCombined);
  const testS2X = tf.tensor2d(testCombined);
  const trainS2Y = tf.oneHot(tf.tensor1d(trainS2YIdx, 'int32'), numDiseaseClasses);
  const testS2Y = tf.oneHot(tf.tensor1d(testS2YIdx, 'int32'), numDiseaseClasses);

  const stage2Model = buildStage2DiseaseHead(
    MOBILENET_EMBEDDING_DIM + BOTANICAL_FEATURE_DIM,
    numDiseaseClasses
  );
  const stage2History: EvaluationSummary['trainingHistory'] = [];

  await stage2Model.fit(trainS2X, trainS2Y, {
    epochs: stage2Epochs,
    batchSize: Math.min(16, trainSamples.length),
    shuffle: true,
    validationData: [testS2X, testS2Y],
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        const loss = Number(logs?.loss ?? 0);
        const acc = Number(logs?.acc ?? logs?.accuracy ?? 0);
        const valLoss = logs?.val_loss !== undefined ? Number(logs.val_loss) : undefined;
        const valAcc =
          logs?.val_acc !== undefined
            ? Number(logs.val_acc)
            : logs?.val_accuracy !== undefined
            ? Number(logs.val_accuracy)
            : undefined;
        stage2History.push({ epoch: epoch + 1, loss, accuracy: acc, valLoss, valAccuracy: valAcc });
        onEpoch?.('stage2_disease_mobilenetv2', epoch + 1, stage2Epochs, loss, acc);
      },
    },
  });

  const s2PredTensor = stage2Model.predict(testS2X) as tf.Tensor;
  const s2PredArray = (await s2PredTensor.array()) as number[][];
  s2PredTensor.dispose();

  const stage2EvalSamples: PredictionEvalSample[] = testSamples.map((s, idx) => {
    const probs = s2PredArray[idx];
    const decision = evaluateStage2DiseaseDecision(probs, s.quality, abstentionThreshold);
    return {
      trueLabel: s.record.label,
      probabilities: probs,
      lightingGroup: s.record.lighting_group,
      abstained: decision.abstained,
    };
  });
  const stage2Metrics = computeEvaluationMetrics(stage2EvalSamples, PATHOLOGY_CLASSES);

  trainS2X.dispose();
  testS2X.dispose();
  trainS2Y.dispose();
  testS2Y.dispose();

  const now = new Date().toISOString();

  onLog?.(
    `Training Complete — Stage 1 Species Acc: ${(stage1Metrics.accuracy * 100).toFixed(1)}% | Stage 2 Disease Acc: ${(stage2Metrics.accuracy * 100).toFixed(1)}%`
  );

  return {
    mobilenetModel: net,
    stage1Model,
    stage2Model,
    speciesCentroids,
    featureMean: mean,
    featureStd: std,
    stage1Eval: {
      dataSource,
      modelId: 'stage1_plant_mobilenetv2',
      modelName: 'Stage 1: MobileNetV2 Plant Identifier (15 Species)',
      taskType: 'plant_identification',
      trainedAt: now,
      trainSamples: trainSamples.length,
      testSamples: testSamples.length,
      trainGroups: split.trainGroupIds.length,
      testGroups: split.testGroupIds.length,
      groupLeakageCount: leakage.leakedGroups.length,
      abstentionThreshold: 0.35,
      classLabels: [...PLANT_SPECIES_CLASSES],
      ...stage1Metrics,
      trainingHistory: stage1History,
    },
    stage2Eval: {
      dataSource,
      modelId: 'stage2_disease_mobilenetv2',
      modelName: 'Stage 2: MobileNetV2 + Botanical Pathology Detector (5 Classes)',
      taskType: 'disease_detection',
      trainedAt: now,
      trainSamples: trainSamples.length,
      testSamples: testSamples.length,
      trainGroups: split.trainGroupIds.length,
      testGroups: split.testGroupIds.length,
      groupLeakageCount: leakage.leakedGroups.length,
      abstentionThreshold,
      classLabels: [...PATHOLOGY_CLASSES],
      ...stage2Metrics,
      trainingHistory: stage2History,
    },
  };
}

interface SerializedModelArtifacts {
  modelTopology: object;
  weightSpecs: tf.io.WeightsManifestEntry[];
  weightDataBase64: string;
}

function arrayBufferToBase64(weightData: tf.io.WeightData | undefined): string {
  if (!weightData) return '';
  const buffers = Array.isArray(weightData) ? weightData : [weightData];
  let totalBytes = 0;
  for (const buf of buffers) totalBytes += buf.byteLength;
  const merged = new Uint8Array(totalBytes);
  let offset = 0;
  for (const buf of buffers) {
    merged.set(new Uint8Array(buf), offset);
    offset += buf.byteLength;
  }
  let binary = '';
  const chunkSize = 8192;
  for (let i = 0; i < merged.length; i += chunkSize) {
    binary += String.fromCharCode(...merged.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function base64ToArrayBuffer(base64: string): ArrayBuffer {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}

async function serializeLayersModel(model: tf.LayersModel): Promise<SerializedModelArtifacts> {
  let captured: SerializedModelArtifacts | null = null;
  await model.save(
    tf.io.withSaveHandler(async (artifacts) => {
      captured = {
        modelTopology: (artifacts.modelTopology as object) || {},
        weightSpecs: artifacts.weightSpecs || [],
        weightDataBase64: arrayBufferToBase64(artifacts.weightData),
      };
      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelTopologyType: 'JSON',
        },
      };
    })
  );
  if (!captured) {
    throw new Error('Failed to serialize TF.js layers model.');
  }
  return captured;
}

async function deserializeLayersModel(data: SerializedModelArtifacts): Promise<tf.LayersModel> {
  const weightData = base64ToArrayBuffer(data.weightDataBase64);
  return tf.loadLayersModel(
    tf.io.fromMemory({
      modelTopology: data.modelTopology,
      weightSpecs: data.weightSpecs,
      weightData,
    })
  );
}

export async function saveTwoStageModelBundleToServer(
  bundle: TwoStageModelBundle,
  manifestHash: string,
  holdoutLightingGroup: LightingGroup | 'none',
  abstentionThreshold: number
): Promise<void> {
  const [stage1Artifacts, stage2Artifacts] = await Promise.all([
    serializeLayersModel(bundle.stage1Model),
    serializeLayersModel(bundle.stage2Model),
  ]);
  const response = await fetch('/api/models/bundle', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      version: 'two_stage_mobilenetv2_v2',
      manifestHash,
      holdoutLightingGroup,
      abstentionThreshold,
      speciesCentroids: bundle.speciesCentroids,
      featureMean: bundle.featureMean,
      featureStd: bundle.featureStd,
      stage1Eval: bundle.stage1Eval,
      stage2Eval: bundle.stage2Eval,
      stage1Artifacts,
      stage2Artifacts,
    }),
  });
  if (!response.ok) {
    throw new Error(`Could not persist the synthetic model bundle (HTTP ${response.status}).`);
  }
}

export async function loadTwoStageModelBundleFromServer(
  expectedManifestHash: string,
  expectedHoldout: LightingGroup | 'none',
  expectedThreshold: number
): Promise<TwoStageModelBundle | null> {
  try {
    const resp = await fetch('/api/models/bundle');
    if (!resp.ok) return null;
    const saved = (await resp.json()) as {
      exists?: boolean;
      version?: string;
      manifestHash?: string;
      holdoutLightingGroup?: string;
      abstentionThreshold?: number;
      speciesCentroids?: number[][];
      featureMean?: number[];
      featureStd?: number[];
      stage1Eval?: EvaluationSummary;
      stage2Eval?: EvaluationSummary;
      stage1Artifacts?: SerializedModelArtifacts;
      stage2Artifacts?: SerializedModelArtifacts;
    };

    if (
      saved.exists === false ||
      saved.version !== 'two_stage_mobilenetv2_v2' ||
      saved.manifestHash !== expectedManifestHash ||
      saved.holdoutLightingGroup !== expectedHoldout ||
      Math.abs((saved.abstentionThreshold ?? 0) - expectedThreshold) > 1e-4 ||
      !saved.stage1Artifacts ||
      !saved.stage2Artifacts ||
      !saved.stage1Eval ||
      !saved.stage2Eval ||
      saved.stage1Eval.dataSource !== 'synthetic_demo' ||
      saved.stage2Eval.dataSource !== 'synthetic_demo' ||
      !Array.isArray(saved.speciesCentroids) ||
      !Array.isArray(saved.featureMean) ||
      !Array.isArray(saved.featureStd)
    ) {
      return null;
    }

    const [mobilenetModel, stage1Model, stage2Model] = await Promise.all([
      loadMobileNetV2Backbone(),
      deserializeLayersModel(saved.stage1Artifacts),
      deserializeLayersModel(saved.stage2Artifacts),
    ]);

    return {
      mobilenetModel,
      stage1Model,
      stage2Model,
      speciesCentroids: saved.speciesCentroids,
      featureMean: saved.featureMean,
      featureStd: saved.featureStd,
      stage1Eval: saved.stage1Eval,
      stage2Eval: saved.stage2Eval,
    };
  } catch {
    return null;
  }
}

export async function runAutomaticTwoStageInference(
  imageDataUrl: string,
  imageName: string,
  bundle: TwoStageModelBundle,
  options: {
    speciesThreshold?: number;
    diseaseThreshold?: number;
    saveToHistory?: boolean;
  } = {}
): Promise<ScanPredictionResult> {
  const { speciesThreshold = 0.35, diseaseThreshold = 0.45, saveToHistory = true } = options;

  const loaded = await loadImagePixelsFromSource(imageDataUrl, 128);
  const extracted = extractBotanicalFeaturesFromBuffer(loaded.rgba, loaded.width, loaded.height);

  // Extract Stage 0 semantic ImageNet hints + 1280-D MobileNetV2 embedding
  const imageNetHintsRaw = await bundle.mobilenetModel.classify(loaded.canvas224, 5);
  const imageNetHints: ImageNetTopPrediction[] = imageNetHintsRaw.map((p) => ({
    className: p.className,
    probability: Number(p.probability.toFixed(4)),
  }));

  const embTensor = bundle.mobilenetModel.infer(loaded.canvas224, true);
  const embData = await embTensor.data();
  embTensor.dispose();
  const embedding = l2Normalize(embData);

  // STAGE 0: Non-Leaf & Image Quality Gate
  const gateDecision = evaluateLeafGate(extracted.quality, imageNetHints);
  if (!gateDecision.isRecognizableLeaf) {
    return {
      id: `SCAN-${Date.now()}`,
      timestamp: new Date().toISOString(),
      imageName,
      imageDataUrl,
      identifiedPlantId: 'unknown',
      identifiedPlantName: 'Unknown / Unsupported Plant',
      plantConfidence: 0,
      plantTopCandidates: [],
      isUnknownOrNonLeaf: true,
      rejectionReason:
        gateDecision.rejectionReason ||
        'Unable to identify this image. Please upload a clear plant leaf photograph.',
      imageNetHints,
      healthStatus: 'Uncertain / Not Applicable',
      predictedClass: 'Unknown',
      diseaseConfidence: 0,
      diseaseProbabilities: [],
      matchedDisease: null,
      modelArchitecture: 'SYNTHETIC demo · Legacy browser model v2 · 5-class (not SRS model)',
      modelDataSource: 'synthetic_demo',
      quality: extracted.quality,
      savedToHistory: saveToHistory,
      preprocessingSpec: PREPROCESSING_SPEC,
    };
  }

  // STAGE 1: Automatic Plant Identification
  const s1Input = tf.tensor2d([embedding]);
  const s1Out = bundle.stage1Model.predict(s1Input) as tf.Tensor;
  const s1Probs = ((await s1Out.array()) as number[][])[0];
  s1Input.dispose();
  s1Out.dispose();

  const cosineSims = bundle.speciesCentroids.map((centroid) =>
    cosineSimilarity(embedding, centroid)
  );
  const cosProbs = softmaxFromCosine(cosineSims, 12);
  const blendedS1Probs = s1Probs.map((p, i) => 0.72 * p + 0.28 * (cosProbs[i] ?? 0));

  // Adjust cosine threshold thoughtfully for real photographs vs calibration drawings:
  // If semantic ImageNet confirms botanical foliage strongly, allow lower cosine OOD floor (0.34),
  // otherwise keep stricter floor (0.44) so arbitrary textures still reject cleanly.
  const hasStrongBotanicalSemantics = gateDecision.botanicalSupportScore >= 0.45;
  const effectiveCosineFloor = hasStrongBotanicalSemantics ? 0.34 : 0.44;

  const speciesDecision = evaluateStage1SpeciesDecision(
    blendedS1Probs,
    cosineSims,
    speciesThreshold,
    effectiveCosineFloor
  );

  if (speciesDecision.isUnknown || speciesDecision.identifiedSpecies === 'Unknown / Unsupported Plant') {
    return {
      id: `SCAN-${Date.now()}`,
      timestamp: new Date().toISOString(),
      imageName,
      imageDataUrl,
      identifiedPlantId: 'unknown',
      identifiedPlantName: 'Unknown / Unsupported Plant',
      plantConfidence: speciesDecision.confidence,
      plantTopCandidates: speciesDecision.topCandidates,
      isUnknownOrNonLeaf: true,
      rejectionReason:
        speciesDecision.reason ||
        'Unable to identify this image. Please upload a clear plant leaf photograph.',
      imageNetHints,
      healthStatus: 'Uncertain / Not Applicable',
      predictedClass: 'Unknown',
      diseaseConfidence: 0,
      diseaseProbabilities: [],
      matchedDisease: null,
      modelArchitecture: 'SYNTHETIC demo · Legacy browser model v2 · 5-class (not SRS model)',
      modelDataSource: 'synthetic_demo',
      quality: extracted.quality,
      savedToHistory: saveToHistory,
      preprocessingSpec: PREPROCESSING_SPEC,
    };
  }

  // STAGE 2: Automatic Health & Disease Detection
  const standardizedBotanical = standardizeVector(
    extracted.featureVector,
    bundle.featureMean,
    bundle.featureStd
  );
  const s2Features = combineStage2Features(embedding, standardizedBotanical);
  const s2Input = tf.tensor2d([s2Features]);
  const s2Out = bundle.stage2Model.predict(s2Input) as tf.Tensor;
  const s2Probs = ((await s2Out.array()) as number[][])[0];
  s2Input.dispose();
  s2Out.dispose();

  const diseaseDecision = evaluateStage2DiseaseDecision(
    s2Probs,
    extracted.quality,
    diseaseThreshold
  );

  const matchedPlant =
    INDIAN_PLANTS.find((p) => p.name === speciesDecision.identifiedSpecies) ?? INDIAN_PLANTS[0];

  const matchedDisease = diseaseDecision.abstained
    ? null
    : matchDiseaseForPlantAndClass(matchedPlant.id, diseaseDecision.predictedClass);

  return {
    id: `SCAN-${Date.now()}`,
    timestamp: new Date().toISOString(),
    imageName,
    imageDataUrl,
    identifiedPlantId: matchedPlant.id,
    identifiedPlantName: matchedPlant.name,
    plantConfidence: speciesDecision.confidence,
    plantTopCandidates: speciesDecision.topCandidates,
    isUnknownOrNonLeaf: false,
    imageNetHints,
    healthStatus: diseaseDecision.healthStatus,
    predictedClass: diseaseDecision.predictedClass,
    diseaseConfidence: diseaseDecision.confidence,
    diseaseProbabilities: diseaseDecision.probabilities,
    matchedDisease,
    modelArchitecture: 'SYNTHETIC demo · Legacy browser model v2 · 5-class (not SRS model)',
    modelDataSource: 'synthetic_demo',
    quality: extracted.quality,
    savedToHistory: saveToHistory,
    preprocessingSpec: PREPROCESSING_SPEC,
  };
}
