import { PATHOLOGY_CLASSES, type ImageQualityMetrics, type PathologyClass } from '../types';

export const MODEL_INPUT_SIZE = 32;
export const PREPROCESSING_SPEC =
  'Resize bilinear 32x32 RGB (identical training & inference pipeline, normalized [0,1]); quality gate evaluated at 128x128 luminance & Laplacian gradient.';

export interface ExtractedImageFeatures {
  featureVector: number[]; // 20-D standardized botanical & color-shift feature vector
  quality: ImageQualityMetrics;
  normalizedRgb: Float32Array; // MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3 in [0, 1]
}

/**
 * Identifies non-foliage outer background pixels via 4-edge BFS flood fill so pale/white
 * studio backgrounds are never mistaken for powdery mildew patches inside the leaf blade.
 */
export function computeBackgroundMask(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): Uint8Array {
  const totalPixels = Math.max(1, width * height);
  const bgMask = new Uint8Array(totalPixels);
  if (width < 3 || height < 3) return bgMask;

  const isNonFoliageCandidate = (i: number): boolean => {
    const idx = i * 4;
    const r = rgba[idx] ?? 0;
    const g = rgba[idx + 1] ?? 0;
    const b = rgba[idx + 2] ?? 0;

    const isChlorophyll = g > r + 4 && g > b + 4 && g > 24;
    const isYellowChlorosis =
      r > 135 && g > 130 && b < 118 && Math.abs(r - g) < 52 && g > b + 30;
    const isBrownNecrotic =
      r > 50 &&
      r < 175 &&
      g > 25 &&
      g < 128 &&
      b < 88 &&
      r >= g &&
      g >= b &&
      r - b > 16;
    const isRustOrange = r > 135 && g > 50 && g < 145 && b < 78 && r - g > 28;

    return !(isChlorophyll || isYellowChlorosis || isBrownNecrotic || isRustOrange);
  };

  const queue = new Int32Array(totalPixels);
  let head = 0;
  let tail = 0;

  const trySeed = (i: number) => {
    if (bgMask[i] === 0 && isNonFoliageCandidate(i)) {
      bgMask[i] = 1;
      queue[tail++] = i;
    }
  };

  for (let x = 0; x < width; x++) {
    trySeed(x);
    trySeed((height - 1) * width + x);
  }
  for (let y = 1; y < height - 1; y++) {
    trySeed(y * width);
    trySeed(y * width + (width - 1));
  }

  while (head < tail) {
    const curr = queue[head++];
    const x = curr % width;
    const y = (curr - x) / width;

    if (x > 0) trySeed(curr - 1);
    if (x < width - 1) trySeed(curr + 1);
    if (y > 0) trySeed(curr - width);
    if (y < height - 1) trySeed(curr + width);
  }

  return bgMask;
}

/**
 * Pure deterministic feature + quality extraction from an RGBA pixel buffer.
 * Identical logic runs in browser Canvas and Node.js unit tests (NFR-02).
 */
export function extractBotanicalFeaturesFromBuffer(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): ExtractedImageFeatures {
  const totalPixels = Math.max(1, width * height);
  const bgMask = computeBackgroundMask(rgba, width, height);

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumSqR = 0;
  let sumSqG = 0;
  let sumSqB = 0;

  let greenCount = 0;
  let yellowChlorosisCount = 0;
  let brownNecroticCount = 0;
  let whitePowderyCount = 0;
  let rustOrangeCount = 0;
  let darkSpotCount = 0;
  let foliagePixelCount = 0;
  let chlorophyllCount = 0;

  // Luminance buffer for Laplacian blur variance
  const lum = new Float32Array(totalPixels);

  for (let i = 0; i < totalPixels; i++) {
    const idx = i * 4;
    const r = rgba[idx] ?? 0;
    const g = rgba[idx + 1] ?? 0;
    const b = rgba[idx + 2] ?? 0;

    sumR += r;
    sumG += g;
    sumB += b;
    sumSqR += r * r;
    sumSqG += g * g;
    sumSqB += b * b;

    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    lum[i] = l;

    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 0 ? (maxC - minC) / maxC : 0;

    // Botanical chromaticity masks
    const isGreenLeaf = g > r + 10 && g > b + 12 && g > 40;
    const isChlorophyllTone = g > r + 4 && g > b + 4 && g > 24;
    const isYellowChlorosis = r > 140 && g > 135 && b < 115 && Math.abs(r - g) < 48 && g > b + 35;
    const isBrownNecrotic = r > 55 && r < 175 && g > 30 && g < 130 && b < 90 && r >= g && g >= b && r - b > 18;
    const isWhitePowdery = bgMask[i] === 0 && l > 195 && sat < 0.18;
    const isRustOrange = r > 135 && g > 55 && g < 145 && b < 75 && r - g > 30;
    const isDarkSpot = bgMask[i] === 0 && l < 65 && sat < 0.45 && (r > b || g > b);

    if (isGreenLeaf) greenCount++;
    if (isChlorophyllTone) chlorophyllCount++;
    if (isYellowChlorosis) yellowChlorosisCount++;
    if (isBrownNecrotic) brownNecroticCount++;
    if (isWhitePowdery) whitePowderyCount++;
    if (isRustOrange) rustOrangeCount++;
    if (isDarkSpot) darkSpotCount++;

    if (isGreenLeaf || isYellowChlorosis || isBrownNecrotic || isRustOrange) {
      foliagePixelCount++;
    }
  }

  const meanR = sumR / totalPixels;
  const meanG = sumG / totalPixels;
  const meanB = sumB / totalPixels;

  const stdR = Math.sqrt(Math.max(0, sumSqR / totalPixels - meanR * meanR));
  const stdG = Math.sqrt(Math.max(0, sumSqG / totalPixels - meanG * meanG));
  const stdB = Math.sqrt(Math.max(0, sumSqB / totalPixels - meanB * meanB));

  const meanBrightness = (0.299 * meanR + 0.587 * meanG + 0.114 * meanB);
  const warmthShift = (meanR - meanB) / 255;

  // Discrete 3x3 Laplacian variance for focus/motion blur detection (FR-01, AT-02)
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  if (width >= 3 && height >= 3) {
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const c = y * width + x;
        const lap =
          4 * lum[c] -
          lum[c - 1] -
          lum[c + 1] -
          lum[c - width] -
          lum[c + width];
        lapSum += lap;
        lapSqSum += lap * lap;
        lapCount++;
      }
    }
  }
  const lapMean = lapCount > 0 ? lapSum / lapCount : 0;
  const blurVariance = lapCount > 0 ? Math.max(0, lapSqSum / lapCount - lapMean * lapMean) : 0;

  // Bilinear downsample to MODEL_INPUT_SIZE x MODEL_INPUT_SIZE RGB [0,1] (NFR-02)
  const normalizedRgb = new Float32Array(MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3);
  for (let ty = 0; ty < MODEL_INPUT_SIZE; ty++) {
    const sy = Math.min(height - 1, Math.floor((ty / MODEL_INPUT_SIZE) * height));
    for (let tx = 0; tx < MODEL_INPUT_SIZE; tx++) {
      const sx = Math.min(width - 1, Math.floor((tx / MODEL_INPUT_SIZE) * width));
      const srcIdx = (sy * width + sx) * 4;
      const dstIdx = (ty * MODEL_INPUT_SIZE + tx) * 3;
      normalizedRgb[dstIdx] = (rgba[srcIdx] ?? 0) / 255;
      normalizedRgb[dstIdx + 1] = (rgba[srcIdx + 1] ?? 0) / 255;
      normalizedRgb[dstIdx + 2] = (rgba[srcIdx + 2] ?? 0) / 255;
    }
  }

  // Regional center-vs-border foliage contrast (helps separate leaf from background clutter)
  let centerGreen = 0;
  let centerPixels = 0;
  const yStart = Math.floor(height * 0.25);
  const yEnd = Math.ceil(height * 0.75);
  const xStart = Math.floor(width * 0.25);
  const xEnd = Math.ceil(width * 0.75);
  for (let y = yStart; y < yEnd; y++) {
    for (let x = xStart; x < xEnd; x++) {
      const idx = (y * width + x) * 4;
      const r = rgba[idx] ?? 0;
      const g = rgba[idx + 1] ?? 0;
      const b = rgba[idx + 2] ?? 0;
      if (g > r + 5 && g > b + 5) centerGreen++;
      centerPixels++;
    }
  }

  const exG = (2 * meanG - meanR - meanB) / 255;
  const grvi = (meanG - meanR) / Math.max(1, meanG + meanR);
  const greenRatio = greenCount / totalPixels;
  const yellowRatio = yellowChlorosisCount / totalPixels;
  const brownRatio = brownNecroticCount / totalPixels;
  const whiteRatio = whitePowderyCount / totalPixels;
  const rustRatio = rustOrangeCount / totalPixels;
  const darkSpotRatio = darkSpotCount / totalPixels;
  const foliageCoverage = foliagePixelCount / totalPixels;
  const chlorophyllRatio = chlorophyllCount / totalPixels;
  const centerGreenRatio = centerPixels > 0 ? centerGreen / centerPixels : 0;

  // Quality thresholds (FR-01, FR-05, AT-02, AT-03)
  const isBlurry = blurVariance < 42;
  const isDim = meanBrightness < 55;
  const isOverexposed = meanBrightness > 225;
  const isWarmCast = warmthShift > 0.14;
  const isLowFoliage = foliageCoverage < 0.08 && whiteRatio < 0.35;

  const warnings: string[] = [];
  if (isBlurry) {
    warnings.push(`Low sharpness detected (Laplacian variance ${blurVariance.toFixed(1)} < 42). Focus or motion blur may reduce reliability.`);
  }
  if (isDim) {
    warnings.push(`Underexposed / dim lighting (mean luminance ${meanBrightness.toFixed(0)}/255). Retake in diffuse daylight.`);
  }
  if (isOverexposed) {
    warnings.push(`Overexposed highlights (${meanBrightness.toFixed(0)}/255) may wash out chlorosis or powdery mildew details.`);
  }
  if (isWarmCast) {
    warnings.push(`Warm color temperature shift detected (R-B bias +${(warmthShift * 100).toFixed(1)}%). Indoor tungsten light can shift green-yellow tones.`);
  }
  if (isLowFoliage) {
    warnings.push(`Low botanical leaf area (${(foliageCoverage * 100).toFixed(1)}%). Background clutter may dominate features.`);
  }

  const severeQualityFailure = (isBlurry && isDim) || (isLowFoliage && isBlurry) || meanBrightness < 32 || foliageCoverage < 0.03;

  const featureVector = [
    meanR / 255,
    meanG / 255,
    meanB / 255,
    stdR / 128,
    stdG / 128,
    stdB / 128,
    exG,
    grvi,
    warmthShift,
    meanBrightness / 255,
    Math.min(1, blurVariance / 600),
    greenRatio,
    yellowRatio * 4,
    brownRatio * 6,
    whiteRatio * 4,
    rustRatio * 6,
    darkSpotRatio * 6,
    foliageCoverage,
    centerGreenRatio,
    (yellowRatio + brownRatio + rustRatio) * 4,
  ];

  return {
    featureVector,
    normalizedRgb,
    quality: {
      width,
      height,
      blurVariance: Number(blurVariance.toFixed(2)),
      meanBrightness: Number(meanBrightness.toFixed(1)),
      warmthShift: Number(warmthShift.toFixed(3)),
      foliageCoverage: Number(foliageCoverage.toFixed(3)),
      chlorophyllRatio: Number(chlorophyllRatio.toFixed(3)),
      isBlurry,
      isDim,
      isOverexposed,
      isWarmCast,
      isLowFoliage,
      warnings,
      severeQualityFailure,
    },
  };
}

export function evaluateAbstention(
  probabilities: number[],
  quality: ImageQualityMetrics,
  confidenceThreshold = 0.58
): {
  predictedIndex: number;
  predictedClass: PathologyClass;
  confidence: number;
  abstained: boolean;
  abstentionReason?: string;
} {
  let bestIdx = 0;
  let bestProb = -1;
  let secondProb = -1;

  for (let i = 0; i < probabilities.length; i++) {
    const p = probabilities[i] ?? 0;
    if (p > bestProb) {
      secondProb = bestProb;
      bestProb = p;
      bestIdx = i;
    } else if (p > secondProb) {
      secondProb = p;
    }
  }

  const margin = bestProb - Math.max(0, secondProb);

  if (quality.severeQualityFailure) {
    return {
      predictedIndex: bestIdx,
      predictedClass: PATHOLOGY_CLASSES[bestIdx],
      confidence: bestProb,
      abstained: true,
      abstentionReason:
        'Model abstained: severe image quality defect (excessive blur, dim exposure, or insufficient leaf area). Please capture a clearer close-up.',
    };
  }

  if (bestProb < confidenceThreshold) {
    return {
      predictedIndex: bestIdx,
      predictedClass: PATHOLOGY_CLASSES[bestIdx],
      confidence: bestProb,
      abstained: true,
      abstentionReason: `Model abstained: top confidence (${(bestProb * 100).toFixed(1)}%) is below calibration threshold (${(confidenceThreshold * 100).toFixed(0)}%).`,
    };
  }

  if (quality.isBlurry && margin < 0.18) {
    return {
      predictedIndex: bestIdx,
      predictedClass: PATHOLOGY_CLASSES[bestIdx],
      confidence: bestProb,
      abstained: true,
      abstentionReason:
        'Model abstained: image blur combined with narrow class separation margin prevents reliable screening.',
    };
  }

  return {
    predictedIndex: bestIdx,
    predictedClass: PATHOLOGY_CLASSES[bestIdx],
    confidence: bestProb,
    abstained: false,
  };
}
