export const PATHOLOGY_CLASSES = [
  'Healthy',
  'Leaf Spot & Blight',
  'Powdery & Sooty Mildew',
  'Chlorosis & Leaf Curl',
  'Bacterial Canker & Rust',
] as const;

export type PathologyClass = (typeof PATHOLOGY_CLASSES)[number];

export const PLANT_SPECIES_CLASSES = [
  'Mango',
  'Guava',
  'Hibiscus',
  'Rose',
  'Almond',
  'Pomegranate',
  'Jackfruit',
  'Neem',
  'Jasmine',
  'Indian Gooseberry (Amla)',
  'Tomato',
  'Chilli',
  'Brinjal',
  'Banana',
  'Curry Leaves',
] as const;

export type PlantSpeciesClass = (typeof PLANT_SPECIES_CLASSES)[number];
export type IdentifiedPlantResult = PlantSpeciesClass | 'Unknown / Unsupported Plant';

export type LightingGroup = 'daylight_outdoor' | 'warm_indoor' | 'dim_cluttered' | 'mixed';

export type PlantCategoryGroup = 'Fruit & Orchard' | 'Vegetable & Spice' | 'Ornamental & Medicinal';

export interface DiseaseProfile {
  id: string;
  diseaseName: string;
  pathologyClass: PathologyClass;
  pathogenOrCause: string;
  severity: 'None' | 'Moderate' | 'High';
  symptoms: string[];
  possibleCauses: string[];
  indianTreatments: {
    organic: string[];
    chemical: string[];
    prevention: string[];
  };
}

export interface IndianPlantInfo {
  id: string;
  name: PlantSpeciesClass;
  hindiOrLocalName: string;
  botanicalName: string;
  category: PlantCategoryGroup;
  regionsInIndia: string;
  idealClimate: string;
  summary: string;
  diseases: DiseaseProfile[];
}

export interface DatasetManifestRecord {
  image_id: string;
  plant_species: PlantSpeciesClass;
  label: PathologyClass;
  plant_group_id: string;
  capture_device: string;
  location_group: string;
  lighting_group: LightingGroup;
  annotator: string;
  license: string;
  image_url: string;
  sha256: string;
  source?: 'synthetic_demo' | 'real_upload' | 'real_folder' | 'public_dataset' | 'legacy_unknown';
  blur_variance?: number;
  mean_brightness?: number;
  label_uncertain?: boolean;
  notes?: string;
}

export interface DatasetAuditReport {
  totalImages: number;
  uniquePlantGroups: number;
  classCounts: Record<PathologyClass, number>;
  speciesCounts: Record<string, number>;
  lightingCounts: Record<LightingGroup, number>;
  duplicateGroups: Array<{ sha256: string; imageIds: string[] }>;
  blurryImages: string[];
  dimImages: string[];
  uncertainLabels: string[];
  missingMetadataIds: string[];
  leakageVerified: boolean;
}

export interface ImageQualityMetrics {
  width: number;
  height: number;
  blurVariance: number;
  meanBrightness: number;
  warmthShift: number;
  foliageCoverage: number;
  chlorophyllRatio?: number;
  isBlurry: boolean;
  isDim: boolean;
  isOverexposed: boolean;
  isWarmCast: boolean;
  isLowFoliage: boolean;
  warnings: string[];
  severeQualityFailure: boolean;
}

export interface ClassMetrics {
  label: string;
  support: number;
  precision: number;
  recall: number;
  f1Score: number;
}

export interface EvaluationSummary {
  dataSource?: 'real' | 'synthetic_demo';
  modelId: 'stage1_plant_mobilenetv2' | 'stage2_disease_mobilenetv2' | 'baseline_mlp';
  modelName: string;
  taskType: 'plant_identification' | 'disease_detection';
  trainedAt: string;
  trainSamples: number;
  testSamples: number;
  trainGroups: number;
  testGroups: number;
  groupLeakageCount: number;
  accuracy: number;
  macroF1: number;
  ece: number;
  abstentionThreshold: number;
  abstentionRate: number;
  selectiveAccuracy: number;
  classLabels: string[];
  confusionMatrix: number[][];
  perClass: ClassMetrics[];
  byLightingGroup: Array<{
    lightingGroup: LightingGroup;
    count: number;
    accuracy: number;
    abstainedCount: number;
  }>;
  trainingHistory: Array<{
    epoch: number;
    loss: number;
    accuracy: number;
    valLoss?: number;
    valAccuracy?: number;
  }>;
}

export interface ImageNetTopPrediction {
  className: string;
  probability: number;
}

export interface ScanPredictionResult {
  id: string;
  timestamp: string;
  imageName: string;
  imageDataUrl: string;

  // Stage 1: Automatic Plant Identification
  identifiedPlantId: string;
  identifiedPlantName: IdentifiedPlantResult;
  plantConfidence: number;
  plantTopCandidates: Array<{ species: PlantSpeciesClass; probability: number }>;
  isUnknownOrNonLeaf: boolean;
  rejectionReason?: string;
  imageNetHints?: ImageNetTopPrediction[];

  // Stage 2: Leaf Health & Disease Detection
  healthStatus: 'Healthy' | 'Diseased' | 'Uncertain / Not Applicable';
  predictedClass: PathologyClass | 'Unknown';
  diseaseConfidence: number;
  diseaseProbabilities: Array<{ label: PathologyClass; probability: number }>;
  matchedDisease: DiseaseProfile | null;

  modelArchitecture: string;
  modelDataSource?: 'synthetic_demo';
  quality: ImageQualityMetrics;
  savedToHistory: boolean;
  preprocessingSpec: string;
}

export type AppPage =
  | 'dashboard'
  | 'scanner'
  | 'results'
  | 'plants'
  | 'diseases'
  | 'history'
  | 'training';
