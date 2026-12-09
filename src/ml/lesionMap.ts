import { computeBackgroundMask } from './preprocessing';
import type { ScanPredictionResult } from '../types';

export interface LesionTissueBreakdown {
  healthyGreenPct: number;
  chloroticYellowPct: number;
  necroticBlightPct: number;
  mildewWhitePct: number;
  rustOrangePct: number;
  totalAffectedPct: number;
  heatmapRgba: Uint8ClampedArray;
  width: number;
  height: number;
}

/**
 * Computes a deterministic pixel-level botanical pathology attention overlay and tissue percentages.
 * Highlights chlorosis (amber), necrosis/blight (crimson), powdery mildew (cyan-white), and rust (orange),
 * while excluding border-connected studio backgrounds.
 */
export function computeLesionAttentionMap(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): LesionTissueBreakdown {
  const totalPixels = Math.max(1, width * height);
  const bgMask = computeBackgroundMask(rgba, width, height);
  const heatmapRgba = new Uint8ClampedArray(width * height * 4);

  let healthyCount = 0;
  let chloroticCount = 0;
  let necroticCount = 0;
  let mildewCount = 0;
  let rustCount = 0;

  for (let i = 0; i < totalPixels; i++) {
    const idx = i * 4;
    const r = rgba[idx] ?? 0;
    const g = rgba[idx + 1] ?? 0;
    const b = rgba[idx + 2] ?? 0;

    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 0 ? (maxC - minC) / maxC : 0;

    const isGreenLeaf = g > r + 8 && g > b + 10 && g > 34;
    const isYellowChlorosis =
      r > 135 && g > 130 && b < 118 && Math.abs(r - g) < 52 && g > b + 30;
    const isRustOrange = r > 135 && g > 50 && g < 145 && b < 78 && r - g > 28;
    const isBrownNecrotic =
      r > 50 &&
      r < 175 &&
      g > 25 &&
      g < 128 &&
      b < 88 &&
      r >= g &&
      g >= b &&
      r - b > 16;
    const isWhiteMildew = bgMask[i] === 0 && l > 195 && sat < 0.18;

    if (isRustOrange) {
      rustCount++;
      heatmapRgba[idx] = 249;
      heatmapRgba[idx + 1] = 115;
      heatmapRgba[idx + 2] = 22;
      heatmapRgba[idx + 3] = 195;
    } else if (isBrownNecrotic) {
      necroticCount++;
      heatmapRgba[idx] = 220;
      heatmapRgba[idx + 1] = 38;
      heatmapRgba[idx + 2] = 38;
      heatmapRgba[idx + 3] = 190;
    } else if (isYellowChlorosis) {
      chloroticCount++;
      heatmapRgba[idx] = 234;
      heatmapRgba[idx + 1] = 179;
      heatmapRgba[idx + 2] = 8;
      heatmapRgba[idx + 3] = 175;
    } else if (isWhiteMildew) {
      mildewCount++;
      heatmapRgba[idx] = 56;
      heatmapRgba[idx + 1] = 189;
      heatmapRgba[idx + 2] = 248;
      heatmapRgba[idx + 3] = 165;
    } else if (isGreenLeaf) {
      healthyCount++;
      heatmapRgba[idx] = 22;
      heatmapRgba[idx + 1] = 163;
      heatmapRgba[idx + 2] = 74;
      heatmapRgba[idx + 3] = 52;
    } else {
      // Background or neutral pixel — leave transparent
      heatmapRgba[idx] = 0;
      heatmapRgba[idx + 1] = 0;
      heatmapRgba[idx + 2] = 0;
      heatmapRgba[idx + 3] = 0;
    }
  }

  const foliageTotal = Math.max(
    1,
    healthyCount + chloroticCount + necroticCount + mildewCount + rustCount
  );

  const healthyGreenPct = Number(((healthyCount / foliageTotal) * 100).toFixed(1));
  const chloroticYellowPct = Number(((chloroticCount / foliageTotal) * 100).toFixed(1));
  const necroticBlightPct = Number(((necroticCount / foliageTotal) * 100).toFixed(1));
  const mildewWhitePct = Number(((mildewCount / foliageTotal) * 100).toFixed(1));
  const rustOrangePct = Number(((rustCount / foliageTotal) * 100).toFixed(1));
  const totalAffectedPct = Number(
    Math.min(
      100,
      chloroticYellowPct + necroticBlightPct + mildewWhitePct + rustOrangePct
    ).toFixed(1)
  );

  return {
    healthyGreenPct,
    chloroticYellowPct,
    necroticBlightPct,
    mildewWhitePct,
    rustOrangePct,
    totalAffectedPct,
    heatmapRgba,
    width,
    height,
  };
}

function escapeCsvCell(val: string | number | boolean | undefined): string {
  const str = val === undefined ? '' : String(val);
  if (str.includes(',') || str.includes('"') || str.includes('\n')) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function scansToCsv(scans: ScanPredictionResult[]): string {
  const headers = [
    'Scan_ID',
    'Timestamp',
    'Image_Name',
    'Model_Data_Source',
    'Identified_Plant',
    'Plant_Confidence_Pct',
    'Visual_Screening_Result',
    'Visual_Pattern_Score_Pct',
    'Blur_Variance',
    'Mean_Brightness',
    'Foliage_Coverage_Pct',
  ];

  const rows = scans.map((s) => [
    s.id,
    s.timestamp,
    s.imageName,
    s.modelDataSource === 'synthetic_demo' ? 'SYNTHETIC DEMO' : '',
    s.identifiedPlantName,
    (s.plantConfidence * 100).toFixed(1),
    getVisualScreeningLabel(s),
    (s.diseaseConfidence * 100).toFixed(1),
    s.quality.blurVariance,
    s.quality.meanBrightness,
    (s.quality.foliageCoverage * 100).toFixed(1),
  ]);

  return [headers, ...rows].map((row) => row.map(escapeCsvCell).join(',')).join('\n');
}

export function getVisualScreeningLabel(result: ScanPredictionResult): string {
  if (result.isUnknownOrNonLeaf || result.healthStatus === 'Uncertain / Not Applicable') {
    return 'Uncertain / not assessed';
  }
  return result.healthStatus === 'Healthy'
    ? 'Healthy-like appearance'
    : 'Pattern flagged for human review';
}

export function buildDiagnosticReportPayload(result: ScanPredictionResult) {
  return {
    reportVersion: '1.0',
    generatedAt: new Date().toISOString(),
    disclaimer:
      'Educational visual screening only. This is not an agricultural diagnosis; one photo cannot confirm disease. No cause or nutrient status is determined.',
    scan: {
      id: result.id,
      timestamp: result.timestamp,
      imageName: result.imageName,
      modelArchitecture: result.modelArchitecture,
      modelDataSource: result.modelDataSource ?? null,
      preprocessingSpec: result.preprocessingSpec,
    },
    stage1PlantIdentification: {
      identifiedPlantName: result.identifiedPlantName,
      confidence: result.plantConfidence,
      isUnknownOrNonLeaf: result.isUnknownOrNonLeaf,
      rejectionReason: result.rejectionReason ?? null,
      topCandidates: result.plantTopCandidates,
    },
    visualPatternScreening: {
      result: getVisualScreeningLabel(result),
      confidence: result.diseaseConfidence,
      abstained: result.healthStatus === 'Uncertain / Not Applicable' || result.isUnknownOrNonLeaf,
    },
    imageQualityAudit: result.quality,
  };
}
