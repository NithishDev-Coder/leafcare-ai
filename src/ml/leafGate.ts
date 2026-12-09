import type {
  ImageNetTopPrediction,
  ImageQualityMetrics,
  PathologyClass,
  PlantSpeciesClass,
} from '../types';
import { PATHOLOGY_CLASSES, PLANT_SPECIES_CLASSES } from '../types';

export interface LeafValidationDecision {
  isRecognizableLeaf: boolean;
  rejectionReason?: string;
  botanicalSupportScore: number;
}

const BOTANICAL_IMAGENET_KEYWORDS = [
  'leaf',
  'leaves',
  'foliage',
  'plant',
  'tree',
  'bush',
  'shrub',
  'flower',
  'blossom',
  'petal',
  'pot',
  'vase',
  'greenhouse',
  'garden',
  'herb',
  'fern',
  'ivy',
  'vine',
  'clover',
  'daisy',
  'hibiscus',
  'rose',
  'lemon',
  'orange',
  'fig',
  'pomegranate',
  'strawberry',
  'cucumber',
  'zucchini',
  'bell pepper',
  'broccoli',
  'cauliflower',
  'cabbage',
  'artichoke',
  'cardoon',
  'corn',
  'rapeseed',
  'buckeye',
  'acorn',
  'hay',
  'lawn',
  'moss',
  'ear',
  'custard apple',
  'mango',
  'jackfruit',
  'banana',
  'pineapple',
  'spindle',
  'syringe', // avoid false positive? wait no, syringe is medical!
].filter((k) => k !== 'syringe');

const ARTIFACT_BACKGROUND_KEYWORDS = [
  'envelope',
  'menu',
  'web site',
  'crossword',
  'jigsaw',
  'quilt',
  'maze',
  'labyrinth',
  'handkerchief',
  'mosaic',
  'prayer rug',
  'doormat',
  'scoreboard',
  'honeycomb',
  'wall clock',
  'windsor tie',
  'shoji',
];

const EXPLICIT_NON_LEAF_KEYWORDS = [
  'dog',
  'retriever',
  'terrier',
  'spaniel',
  'poodle',
  'pug',
  'beagle',
  'husky',
  'shepherd',
  'cat',
  'tabby',
  'persian',
  'siamese',
  'bird',
  'parrot',
  'eagle',
  'owl',
  'hen',
  'rooster',
  'duck',
  'fish',
  'shark',
  'whale',
  'turtle',
  'lizard',
  'snake',
  'frog',
  'horse',
  'cow',
  'ox',
  'sheep',
  'goat',
  'elephant',
  'tiger',
  'lion',
  'bear',
  'monkey',
  'gorilla',
  'person',
  'man',
  'woman',
  'boy',
  'girl',
  'suit',
  'jersey',
  't-shirt',
  'sweatshirt',
  'kimono',
  'gown',
  'bikini',
  'sunglass',
  'wig',
  'mask',
  'hat',
  'shoe',
  'sneaker',
  'sandal',
  'boot',
  'car',
  'cab',
  'taxi',
  'minivan',
  'truck',
  'bus',
  'motorcycle',
  'bicycle',
  'scooter',
  'airplane',
  'boat',
  'train',
  'laptop',
  'notebook',
  'computer',
  'keyboard',
  'mouse',
  'monitor',
  'screen',
  'television',
  'telephone',
  'cellular',
  'ipod',
  'camera',
  'watch',
  'clock',
  'chair',
  'sofa',
  'couch',
  'desk',
  'table',
  'bed',
  'bookcase',
  'bottle',
  'cup',
  'mug',
  'plate',
  'bowl',
  'fork',
  'knife',
  'spoon',
  'pizza',
  'burger',
  'sandwich',
  'cake',
  'bread',
  'ice cream',
  'building',
  'church',
  'castle',
  'palace',
  'house',
  'bridge',
  'street',
  'traffic light',
  'comic book',
];

/**
 * Stage 0: Evaluates whether an image is a clear, recognizable plant leaf photograph.
 * Rejects animals, humans, unrelated objects, blank/uniform images, and severely blurry photos.
 */
export function evaluateLeafGate(
  quality: ImageQualityMetrics,
  imageNetTop: ImageNetTopPrediction[]
): LeafValidationDecision {
  // 1. Check severe quality defects (blurry, extremely dark, or overexposed blank)
  if (quality.isBlurry && quality.blurVariance < 35) {
    return {
      isRecognizableLeaf: false,
      rejectionReason:
        'Unable to identify this image. Please upload a clear plant leaf photograph (photo is too blurry for reliable leaf identification).',
      botanicalSupportScore: 0,
    };
  }

  if (quality.meanBrightness < 30) {
    return {
      isRecognizableLeaf: false,
      rejectionReason:
        'Unable to identify this image. Please upload a clear plant leaf photograph (lighting is too dark to inspect leaf morphology).',
      botanicalSupportScore: 0,
    };
  }

  if (quality.isOverexposed && quality.foliageCoverage < 0.04) {
    return {
      isRecognizableLeaf: false,
      rejectionReason:
        'Unable to identify this image. Please upload a clear plant leaf photograph (image appears blank or overexposed).',
      botanicalSupportScore: 0,
    };
  }

  // 2. Semantic MobileNetV2 ImageNet check for non-plant objects (animals, humans, vehicles, gadgets)
  let nonLeafProbSum = 0;
  let artifactProbSum = 0;
  let botanicalProbSum = 0;
  let topNonLeafLabel = '';

  for (const pred of imageNetTop) {
    const lower = pred.className.toLowerCase();
    const isNonLeaf = EXPLICIT_NON_LEAF_KEYWORDS.some((kw) => lower.includes(kw));
    const isArtifact = ARTIFACT_BACKGROUND_KEYWORDS.some((kw) => lower.includes(kw));
    const isBotanical = BOTANICAL_IMAGENET_KEYWORDS.some((kw) => lower.includes(kw));

    if (isNonLeaf && !isBotanical) {
      nonLeafProbSum += pred.probability;
      if (!topNonLeafLabel) topNonLeafLabel = pred.className;
    }
    if (isArtifact && !isBotanical) {
      artifactProbSum += pred.probability;
    }
    if (isBotanical) {
      botanicalProbSum += pred.probability;
    }
  }

  // Strong semantic detection of a non-leaf subject (human, animal, car, gadget, etc.)
  if (nonLeafProbSum >= 0.24 && botanicalProbSum < 0.18) {
    return {
      isRecognizableLeaf: false,
      rejectionReason: `Unable to identify this image. Please upload a clear plant leaf photograph (detected non-leaf subject: "${topNonLeafLabel}").`,
      botanicalSupportScore: 0,
    };
  }

  // Flat screenshot/document/paper artifact with minimal foliage
  if (artifactProbSum >= 0.25 && quality.foliageCoverage < 0.08 && botanicalProbSum < 0.15) {
    return {
      isRecognizableLeaf: false,
      rejectionReason:
        'Unable to identify this image. Please upload a clear plant leaf photograph.',
      botanicalSupportScore: 0,
    };
  }

  // Moderate non-leaf semantic signal combined with low leaf color/chlorophyll coverage
  if (nonLeafProbSum >= 0.12 && quality.foliageCoverage < 0.22) {
    return {
      isRecognizableLeaf: false,
      rejectionReason:
        'Unable to identify this image. Please upload a clear plant leaf photograph.',
      botanicalSupportScore: 0,
    };
  }

  // Combined non-leaf/artifact signal with zero botanical support
  if (nonLeafProbSum + artifactProbSum >= 0.18 && botanicalProbSum < 0.05) {
    return {
      isRecognizableLeaf: false,
      rejectionReason:
        'Unable to identify this image. Please upload a clear plant leaf photograph.',
      botanicalSupportScore: 0,
    };
  }

  // Near-zero chlorophyll green leaf pixels (catches colorful non-leaf objects/patterns)
  if (
    quality.chlorophyllRatio !== undefined &&
    quality.chlorophyllRatio < 0.015 &&
    botanicalProbSum < 0.15
  ) {
    return {
      isRecognizableLeaf: false,
      rejectionReason:
        'Unable to identify this image. Please upload a clear plant leaf photograph (no green leaf tissue detected).',
      botanicalSupportScore: 0,
    };
  }

  // Extremely low botanical foliage pixels (e.g., indoor wall, text screenshot, abstract object)
  if (quality.foliageCoverage < 0.05 && botanicalProbSum < 0.12) {
    return {
      isRecognizableLeaf: false,
      rejectionReason:
        'Unable to identify this image. Please upload a clear plant leaf photograph with visible leaf blade and venation.',
      botanicalSupportScore: 0,
    };
  }

  const botanicalSupportScore = Math.min(
    1,
    quality.foliageCoverage * 1.4 + botanicalProbSum * 0.9 - nonLeafProbSum * 0.8
  );

  return {
    isRecognizableLeaf: true,
    botanicalSupportScore: Number(Math.max(0, botanicalSupportScore).toFixed(3)),
  };
}

export function evaluateStage1SpeciesDecision(
  probabilities: number[],
  cosineSimilarities: number[],
  confidenceThreshold = 0.42,
  minCosineSimilarity = 0.48
): {
  identifiedSpecies: PlantSpeciesClass | 'Unknown / Unsupported Plant';
  confidence: number;
  bestSimilarity: number;
  isUnknown: boolean;
  reason?: string;
  topCandidates: Array<{ species: PlantSpeciesClass; probability: number }>;
} {
  const candidates = PLANT_SPECIES_CLASSES.map((species, idx) => ({
    species,
    probability: Number((probabilities[idx] ?? 0).toFixed(4)),
    similarity: cosineSimilarities[idx] ?? 0,
  })).sort((a, b) => b.probability - a.probability);

  const top = candidates[0];
  const second = candidates[1];
  const margin = top.probability - (second?.probability ?? 0);

  if (top.probability < confidenceThreshold || (top.similarity < minCosineSimilarity && top.probability < 0.72)) {
    return {
      identifiedSpecies: 'Unknown / Unsupported Plant',
      confidence: top.probability,
      bestSimilarity: top.similarity,
      isUnknown: true,
      reason: `Unable to identify this image reliably among the 15 supported Indian plants (top match ${top.species} at ${(top.probability * 100).toFixed(1)}% is below threshold). Please upload a clear plant leaf photograph.`,
      topCandidates: candidates.slice(0, 5).map(({ species, probability }) => ({ species, probability })),
    };
  }

  if (margin < 0.06 && top.probability < 0.52) {
    return {
      identifiedSpecies: 'Unknown / Unsupported Plant',
      confidence: top.probability,
      bestSimilarity: top.similarity,
      isUnknown: true,
      reason: `Ambiguous leaf morphology between ${top.species} and ${second?.species}. Unable to confirm plant species reliably.`,
      topCandidates: candidates.slice(0, 5).map(({ species, probability }) => ({ species, probability })),
    };
  }

  return {
    identifiedSpecies: top.species,
    confidence: top.probability,
    bestSimilarity: top.similarity,
    isUnknown: false,
    topCandidates: candidates.slice(0, 5).map(({ species, probability }) => ({ species, probability })),
  };
}

export function evaluateStage2DiseaseDecision(
  probabilities: number[],
  quality: ImageQualityMetrics,
  confidenceThreshold = 0.45
): {
  predictedClass: PathologyClass;
  healthStatus: 'Healthy' | 'Diseased' | 'Uncertain / Not Applicable';
  confidence: number;
  abstained: boolean;
  probabilities: Array<{ label: PathologyClass; probability: number }>;
} {
  const sorted = PATHOLOGY_CLASSES.map((label, idx) => ({
    label,
    probability: Number((probabilities[idx] ?? 0).toFixed(4)),
  })).sort((a, b) => b.probability - a.probability);

  const top = sorted[0];
  if (quality.severeQualityFailure || top.probability < confidenceThreshold) {
    return {
      predictedClass: top.label,
      healthStatus: 'Uncertain / Not Applicable',
      confidence: top.probability,
      abstained: true,
      probabilities: sorted,
    };
  }

  return {
    predictedClass: top.label,
    healthStatus: top.label === 'Healthy' ? 'Healthy' : 'Diseased',
    confidence: top.probability,
    abstained: false,
    probabilities: sorted,
  };
}
