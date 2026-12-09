import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import express from 'express';
import { createServer as createViteServer } from 'vite';
import { INDIAN_PLANTS } from './src/data/indianPlants';
import { auditDatasetManifest } from './src/ml/datasetAudit';
import { ensureCalibrationDataset } from './src/server/datasetBuilder';
import {
  PATHOLOGY_CLASSES,
  PLANT_SPECIES_CLASSES,
  type DatasetManifestRecord,
  type EvaluationSummary,
  type LightingGroup,
  type PathologyClass,
  type PlantSpeciesClass,
  type ScanPredictionResult,
} from './src/types';

const PORT = Number(process.env.PORT || 3000);
const DATA_DIR = path.resolve(process.cwd(), 'data');
const UPLOADS_DIR = path.join(DATA_DIR, 'uploads');
const REAL_DATA_DIR = path.join(DATA_DIR, 'real');
const MODELS_DIR = path.join(DATA_DIR, 'models');
const SCANS_FILE = path.join(DATA_DIR, 'scans.json');
const EXPERIMENTS_FILE = path.join(DATA_DIR, 'experiments.json');
const SYNTHETIC_EXPERIMENTS_FILE = path.join(DATA_DIR, 'synthetic-experiments.json');
const MANIFEST_FILE = path.join(DATA_DIR, 'manifest.json');
const EMBEDDINGS_CACHE_FILE = path.join(DATA_DIR, 'embeddings_cache.json');
const MODEL_BUNDLE_FILE = path.join(MODELS_DIR, 'two_stage_bundle.json');

fs.mkdirSync(DATA_DIR, { recursive: true });
fs.mkdirSync(UPLOADS_DIR, { recursive: true });
fs.mkdirSync(REAL_DATA_DIR, { recursive: true });
fs.mkdirSync(MODELS_DIR, { recursive: true });

function readJsonArray<T>(filePath: string): T[] {
  if (!fs.existsSync(filePath)) return [];
  try {
    const parsed = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeJsonFile(filePath: string, data: unknown): void {
  fs.writeFileSync(filePath, JSON.stringify(data, null, 2), 'utf-8');
}

function computeManifestHash(records: DatasetManifestRecord[]): string {
  const hash = crypto.createHash('sha256');
  for (const r of records) {
    hash.update(`${r.image_id}:${r.sha256}:${r.plant_species}:${r.label}:${r.lighting_group}:${r.source ?? 'legacy-unknown'};`);
  }
  return hash.digest('hex').slice(0, 16);
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  // Serve generated calibration PNGs and user-consented uploads
  app.use('/calibration-dataset', express.static(path.join(DATA_DIR, 'calibration_dataset')));
  app.use('/user-uploads', express.static(UPLOADS_DIR));
  app.use('/real-photos', express.static(REAL_DATA_DIR));

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      service: 'LeafCare AI Backend',
      plantCount: INDIAN_PLANTS.length,
      hasSavedModel: fs.existsSync(MODEL_BUNDLE_FILE),
    });
  });

  app.get('/api/plants', (_req, res) => {
    res.json({ plants: INDIAN_PLANTS });
  });

  app.get('/api/dataset/manifest', (_req, res) => {
    const records = readJsonArray<DatasetManifestRecord>(MANIFEST_FILE);
    const audit = auditDatasetManifest(records);
    const manifestHash = computeManifestHash(records);
    res.json({ records, audit, manifestHash });
  });

  app.post('/api/dataset/synthetic-demo', (_req, res) => {
    const records = ensureCalibrationDataset(DATA_DIR);
    const audit = auditDatasetManifest(records);
    res.json({ records, audit, manifestHash: computeManifestHash(records) });
  });

  app.post('/api/dataset/reset-calibration', (_req, res) => {
    const existing = readJsonArray<DatasetManifestRecord>(MANIFEST_FILE);
    const records = existing.filter(
      (record) =>
        record.source !== 'synthetic_demo' &&
        !(typeof record.image_url === 'string' && record.image_url.startsWith('/calibration-dataset/'))
    );
    writeJsonFile(MANIFEST_FILE, records);
    if (fs.existsSync(EMBEDDINGS_CACHE_FILE)) {
      fs.unlinkSync(EMBEDDINGS_CACHE_FILE);
    }
    if (fs.existsSync(MODEL_BUNDLE_FILE)) {
      fs.unlinkSync(MODEL_BUNDLE_FILE);
    }
    const audit = auditDatasetManifest(records);
    const manifestHash = computeManifestHash(records);
    res.json({ records, audit, manifestHash });
  });

  app.get('/api/models/bundle', (_req, res) => {
    if (!fs.existsSync(MODEL_BUNDLE_FILE)) {
      res.json({ exists: false });
      return;
    }
    try {
      const parsed = JSON.parse(fs.readFileSync(MODEL_BUNDLE_FILE, 'utf-8'));
      res.json({ exists: true, ...parsed });
    } catch {
      res.json({ exists: false });
    }
  });

  app.post('/api/models/bundle', (req, res) => {
    const body = req.body as Record<string, unknown> | null;
    if (!body || !body.stage1Artifacts || !body.stage2Artifacts || !body.stage1Eval || !body.stage2Eval) {
      res.status(400).json({ error: 'Invalid model bundle payload.' });
      return;
    }
    const stage1Eval = body.stage1Eval as EvaluationSummary;
    const stage2Eval = body.stage2Eval as EvaluationSummary;
    if (
      stage1Eval.dataSource !== 'synthetic_demo' ||
      stage2Eval.dataSource !== 'synthetic_demo'
    ) {
      res.status(400).json({ error: 'Only synthetic-demo model bundles may be persisted here.' });
      return;
    }
    writeJsonFile(MODEL_BUNDLE_FILE, {
      ...body,
      savedAt: new Date().toISOString(),
    });
    res.status(201).json({ ok: true });
  });

  app.get('/api/dataset/embeddings-cache', (_req, res) => {
    if (!fs.existsSync(EMBEDDINGS_CACHE_FILE)) {
      res.json({ version: 'mobilenet_v2_1.0_224_v1', entries: {} });
      return;
    }
    try {
      const parsed = JSON.parse(fs.readFileSync(EMBEDDINGS_CACHE_FILE, 'utf-8'));
      res.json({
        version: parsed?.version || 'mobilenet_v2_1.0_224_v1',
        entries: parsed?.entries && typeof parsed.entries === 'object' ? parsed.entries : {},
      });
    } catch {
      res.json({ version: 'mobilenet_v2_1.0_224_v1', entries: {} });
    }
  });

  app.post('/api/dataset/embeddings-cache', (req, res) => {
    const body = req.body as {
      version?: string;
      entries?: Record<string, unknown>;
    };
    if (!body || typeof body.entries !== 'object' || !body.entries) {
      res.status(400).json({ error: 'Invalid embeddings cache payload.' });
      return;
    }
    let existingEntries: Record<string, unknown> = {};
    if (fs.existsSync(EMBEDDINGS_CACHE_FILE)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(EMBEDDINGS_CACHE_FILE, 'utf-8'));
        if (parsed?.entries && typeof parsed.entries === 'object') {
          existingEntries = parsed.entries;
        }
      } catch {
        existingEntries = {};
      }
    }
    const merged = { ...existingEntries, ...body.entries };
    writeJsonFile(EMBEDDINGS_CACHE_FILE, {
      version: body.version || 'mobilenet_v2_1.0_224_v1',
      entries: merged,
    });
    res.json({ saved: Object.keys(merged).length });
  });

  app.post('/api/dataset/upload', (req, res) => {
    const body = req.body as {
      ownerConsentGranted?: boolean;
      imageDataUrl?: string;
      plant_species?: string;
      label?: PathologyClass;
      plant_group_id?: string;
      capture_device?: string;
      location_group?: string;
      lighting_group?: LightingGroup;
      annotator?: string;
      license?: string;
      blur_variance?: number;
      mean_brightness?: number;
      label_uncertain?: boolean;
    };

    if (!body.ownerConsentGranted) {
      res.status(403).json({
        error: 'NFR-01 Violation: Owner permission consent is required before storing leaf images.',
      });
      return;
    }

    if (!body.imageDataUrl || !body.plant_species || !body.label || !body.plant_group_id) {
      res.status(400).json({
        error: 'Missing required manifest fields: imageDataUrl, plant_species, label, plant_group_id.',
      });
      return;
    }

    if (!PATHOLOGY_CLASSES.includes(body.label)) {
      res.status(400).json({ error: 'Invalid pathology label.' });
      return;
    }

    const matchedSpecies = PLANT_SPECIES_CLASSES.find((s) => s === body.plant_species);
    if (!matchedSpecies) {
      res.status(400).json({ error: 'Invalid Indian plant species.' });
      return;
    }

    const match = body.imageDataUrl.match(/^data:image\/(png|jpeg|jpg);base64,(.+)$/);
    if (!match) {
      res.status(400).json({ error: 'Only PNG, JPG, and JPEG base64 image uploads are supported.' });
      return;
    }

    const ext = match[1] === 'jpeg' ? 'jpg' : match[1];
    const imgBuffer = Buffer.from(match[2], 'base64');
    const sha256 = crypto.createHash('sha256').update(imgBuffer).digest('hex');

    const records = readJsonArray<DatasetManifestRecord>(MANIFEST_FILE);
    const nextNum = records.length + 1;
    const imageId = `USR-${String(nextNum).padStart(3, '0')}`;
    const filename = `${imageId.toLowerCase()}_${Date.now()}.${ext}`;
    fs.writeFileSync(path.join(UPLOADS_DIR, filename), imgBuffer);

    const newRecord: DatasetManifestRecord = {
      image_id: imageId,
      plant_species: matchedSpecies as PlantSpeciesClass,
      label: body.label,
      plant_group_id: body.plant_group_id.trim(),
      capture_device: (body.capture_device || 'User_Camera').trim(),
      location_group: (body.location_group || 'Local_Garden').trim(),
      lighting_group: body.lighting_group || 'daylight_outdoor',
      annotator: (body.annotator || 'user_contributor').trim(),
      license: (body.license || 'Owner Consented Local Dataset').trim(),
      image_url: `/user-uploads/${filename}`,
      sha256,
      blur_variance: body.blur_variance,
      mean_brightness: body.mean_brightness,
      label_uncertain: Boolean(body.label_uncertain),
      source: 'legacy_unknown',
      notes: 'User-contributed consented dataset specimen',
    };

    records.push(newRecord);
    writeJsonFile(MANIFEST_FILE, records);
    if (fs.existsSync(MODEL_BUNDLE_FILE)) {
      fs.unlinkSync(MODEL_BUNDLE_FILE);
    }

    res.status(201).json({
      record: newRecord,
      audit: auditDatasetManifest(records),
      manifestHash: computeManifestHash(records),
    });
  });

  app.post('/api/real-data/import', (req, res) => {
    const body = req.body as {
      fileName?: string;
      imageDataUrl?: string;
      ownerConsentGranted?: boolean;
    } | null;
    if (!body?.ownerConsentGranted) {
      res.status(403).json({ error: 'Confirm photo ownership or permission before local import.' });
      return;
    }
    const fileName = body?.fileName ?? '';
    const match = fileName.match(
      /^([A-Za-z0-9-]+)_leaf(\d+)_(normal|diseased|stress)_(bright|indoor|mixed)_shot(\d+)\.(jpg|jpeg|png)$/i
    );
    if (!match || path.basename(fileName) !== fileName) {
      res.status(400).json({
        error: 'Filename must be species_leafN_label_lighting_shotN.jpg (or .jpeg/.png), using normal|diseased|stress and bright|indoor|mixed.',
      });
      return;
    }

    const imageMatch = body?.imageDataUrl?.match(/^data:image\/(jpeg|jpg|png);base64,([A-Za-z0-9+/=]+)$/);
    if (!imageMatch) {
      res.status(400).json({ error: 'Only valid JPEG and PNG data URLs are accepted.' });
      return;
    }
    const extension = path.extname(fileName).toLowerCase().replace('.', '');
    const mimeExtension = imageMatch[1] === 'jpeg' ? 'jpg' : imageMatch[1];
    if ((extension === 'jpg' || extension === 'jpeg' ? 'jpg' : extension) !== mimeExtension) {
      res.status(400).json({ error: 'Filename extension does not match the image content type.' });
      return;
    }

    const imageBuffer = Buffer.from(imageMatch[2], 'base64');
    if (imageBuffer.length === 0 || imageBuffer.length > 10 * 1024 * 1024) {
      res.status(413).json({ error: 'Each image must be smaller than 10 MB.' });
      return;
    }
    const hasJpegSignature =
      imageBuffer.length >= 3 &&
      imageBuffer[0] === 0xff &&
      imageBuffer[1] === 0xd8 &&
      imageBuffer[2] === 0xff;
    const hasPngSignature =
      imageBuffer.length >= 8 &&
      imageBuffer.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
    if ((mimeExtension === 'png' && !hasPngSignature) || (mimeExtension !== 'png' && !hasJpegSignature)) {
      res.status(400).json({ error: 'The image bytes do not match a valid JPEG or PNG file.' });
      return;
    }
    const outputPath = path.join(REAL_DATA_DIR, fileName);
    if (fs.existsSync(outputPath)) {
      res.status(409).json({ error: `A raw file named ${fileName} already exists; it was not overwritten.` });
      return;
    }

    fs.writeFileSync(outputPath, imageBuffer, { flag: 'wx' });
    res.status(201).json({ imported: fileName, storedLocally: true });
  });

  app.get('/api/scans', (_req, res) => {
    const raw = readJsonArray<ScanPredictionResult>(SCANS_FILE);
    const scans = raw.filter(
      (s) =>
        s &&
        typeof s.identifiedPlantName === 'string' &&
        typeof s.plantConfidence === 'number' &&
        typeof s.diseaseConfidence === 'number'
    );
    res.json({ scans });
  });

  app.post('/api/scans', (req, res) => {
    const scan = req.body as ScanPredictionResult;
    if (!scan || !scan.id || !scan.identifiedPlantName) {
      res.status(400).json({ error: 'Invalid scan payload.' });
      return;
    }
    if (scan.savedToHistory === false) {
      res.status(200).json({ skipped: true });
      return;
    }

    const scans = readJsonArray<ScanPredictionResult>(SCANS_FILE);
    const updated = [scan, ...scans].slice(0, 50);
    writeJsonFile(SCANS_FILE, updated);
    res.status(201).json({ scan, total: updated.length });
  });

  app.delete('/api/scans/:id', (req, res) => {
    const scans = readJsonArray<ScanPredictionResult>(SCANS_FILE);
    const filtered = scans.filter((s) => s.id !== req.params.id);
    writeJsonFile(SCANS_FILE, filtered);
    res.json({ scans: filtered });
  });

  app.get('/api/experiments', (_req, res) => {
    const experiments = readJsonArray<EvaluationSummary>(EXPERIMENTS_FILE).filter(
      (experiment) => experiment.dataSource === 'real'
    );
    res.json({ experiments });
  });

  app.post('/api/experiments', (req, res) => {
    const { dataSource, stage1, stage2, baseline, cnn } = req.body as {
      dataSource?: string;
      stage1?: EvaluationSummary;
      stage2?: EvaluationSummary;
      baseline?: EvaluationSummary;
      cnn?: EvaluationSummary;
    };
    if (dataSource !== 'real') {
      res.status(400).json({ error: 'Only evaluations trained from real/consented photos may be recorded.' });
      return;
    }
    const items = [stage2, stage1, cnn, baseline].filter((x): x is EvaluationSummary => Boolean(x));
    if (items.length === 0) {
      res.status(400).json({ error: 'Missing experiment evaluation payloads.' });
      return;
    }
    const existing = readJsonArray<EvaluationSummary>(EXPERIMENTS_FILE);
    const next = [
      ...items.map((item) => ({ ...item, dataSource: 'real' as const })),
      ...existing.filter((item) => item.dataSource === 'real'),
    ].slice(0, 20);
    writeJsonFile(EXPERIMENTS_FILE, next);
    res.status(201).json({ experiments: next });
  });

  app.get('/api/reports/evaluation', (_req, res) => {
    const evaluationPath = path.join(DATA_DIR, '..', 'reports', 'evaluation.json');
    if (!fs.existsSync(evaluationPath)) {
      res.json({ exists: false });
      return;
    }
    try {
      res.json({ exists: true, ...JSON.parse(fs.readFileSync(evaluationPath, 'utf-8')) });
    } catch {
      res.json({ exists: false });
    }
  });

  app.get('/api/reports/summary', (_req, res) => {
    const summaryPath = path.join(DATA_DIR, '..', 'reports', 'results_summary.md');
    if (!fs.existsSync(summaryPath)) {
      res.json({ exists: false });
      return;
    }
    res.json({ exists: true, markdown: fs.readFileSync(summaryPath, 'utf-8') });
  });

  app.get('/api/results/synthetic', (_req, res) => {
    const experiments = readJsonArray<EvaluationSummary>(SYNTHETIC_EXPERIMENTS_FILE).filter(
      (experiment) => experiment.dataSource === 'synthetic_demo'
    );
    res.json({
      badge: 'SYNTHETIC DEMO',
      scope: 'Synthetic/demo results only; never used as real-photo test evidence',
      experiments,
    });
  });

  app.post('/api/results/synthetic', (req, res) => {
    const { dataSource, stage1, stage2 } = req.body as {
      dataSource?: string;
      stage1?: EvaluationSummary;
      stage2?: EvaluationSummary;
    };
    const items = [stage2, stage1].filter(
      (item): item is EvaluationSummary => Boolean(item)
    );
    if (
      dataSource !== 'synthetic_demo' ||
      items.length === 0 ||
      items.some((item) => item.dataSource !== 'synthetic_demo')
    ) {
      res.status(400).json({
        error: 'Only evaluations explicitly tagged synthetic_demo may be recorded here.',
      });
      return;
    }
    const existing = readJsonArray<EvaluationSummary>(SYNTHETIC_EXPERIMENTS_FILE).filter(
      (experiment) => experiment.dataSource === 'synthetic_demo'
    );
    const experiments = [...items, ...existing].slice(0, 20);
    writeJsonFile(SYNTHETIC_EXPERIMENTS_FILE, experiments);
    res.status(201).json({ experiments });
  });

  app.get('/api/python-pipeline', (_req, res) => {
    const scriptPath = path.resolve(process.cwd(), 'ml', 'real_leaf_pipeline.py');
    const reqPath = path.resolve(process.cwd(), 'ml', 'requirements.txt');
    res.json({
      script: fs.existsSync(scriptPath) ? fs.readFileSync(scriptPath, 'utf-8') : '',
      requirements: fs.existsSync(reqPath) ? fs.readFileSync(reqPath, 'utf-8') : '',
    });
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`LeafCare AI server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start LeafCare AI server:', err);
  process.exit(1);
});
