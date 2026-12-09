import { useEffect, useRef, useState } from 'react';
import {
  Camera,
  CheckCircle2,
  ImagePlus,
  Loader2,
  ScanLine,
  ShieldAlert,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import {
  runAutomaticTwoStageInference,
  type TwoStageModelBundle,
} from '../ml/tfModels';
import type { ScanPredictionResult } from '../types';

interface LeafScannerPageProps {
  modelBundle: TwoStageModelBundle | null;
  abstentionThreshold: number;
  isTrainingModels: boolean;
  onEnsureModelReady: () => Promise<TwoStageModelBundle | null>;
  onScanComplete: (result: ScanPredictionResult, saveToHistory: boolean) => void;
}

const SAMPLE_SPECIMENS = [
  {
    id: 'mango_healthy',
    label: 'Specimen #1 (Mango)',
    url: '/src/assets/images/sample_mango_healthy_1796133759840.jpg',
  },
  {
    id: 'tomato_blight',
    label: 'Specimen #2 (Tomato)',
    url: '/src/assets/images/sample_tomato_blight_1796133760537.jpg',
  },
  {
    id: 'rose_mildew',
    label: 'Specimen #3 (Rose)',
    url: '/src/assets/images/sample_rose_mildew_1796133760943.jpg',
  },
  {
    id: 'hibiscus_chlorosis',
    label: 'Specimen #4 (Hibiscus)',
    url: '/src/assets/images/sample_hibiscus_chlorosis_1796133761299.jpg',
  },
];

export function LeafScannerPage({
  modelBundle,
  abstentionThreshold,
  isTrainingModels,
  onEnsureModelReady,
  onScanComplete,
}: LeafScannerPageProps) {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageName, setImageName] = useState<string>('');
  const [saveHistory, setSaveHistory] = useState<boolean>(true);
  const [isScanning, setIsScanning] = useState<boolean>(false);
  const [scanStageText, setScanStageText] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Camera state
  const [cameraOpen, setCameraOpen] = useState<boolean>(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const runAutomaticAnalysis = async (targetDataUrl: string, targetName: string) => {
    setErrorMsg(null);
    setIsScanning(true);
    setScanStageText('Stage 0: Checking leaf visibility, sharpness & ImageNet context...');

    try {
      let activeBundle = modelBundle;
      if (!activeBundle) {
        setScanStageText('Preparing MobileNetV2 Two-Stage AI classifier...');
        activeBundle = await onEnsureModelReady();
      }
      if (!activeBundle) {
        throw new Error('Two-Stage MobileNetV2 model could not be initialized. Check Training & About.');
      }

      await new Promise((r) => setTimeout(r, 450));
      setScanStageText('Stage 1: Identifying Indian plant species via MobileNetV2 embeddings...');
      await new Promise((r) => setTimeout(r, 450));
      setScanStageText('Stage 2: Detecting leaf health & pathology markers...');

      const scanResult = await runAutomaticTwoStageInference(
        targetDataUrl,
        targetName,
        activeBundle,
        {
          speciesThreshold: 0.35,
          diseaseThreshold: abstentionThreshold,
          saveToHistory: saveHistory,
        }
      );

      await new Promise((r) => setTimeout(r, 350));
      onScanComplete(scanResult, saveHistory);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Automatic leaf analysis failed.');
    } finally {
      setIsScanning(false);
      setScanStageText('');
    }
  };

  const handleFileSelected = (file: File | undefined) => {
    if (!file) return;
    setErrorMsg(null);
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    if (!validTypes.includes(file.type.toLowerCase())) {
      setErrorMsg('Invalid format. Please upload a JPG, JPEG, or PNG leaf image.');
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setPreviewUrl(reader.result);
        setImageName(file.name);
        void runAutomaticAnalysis(reader.result, file.name);
      }
    };
    reader.onerror = () => setErrorMsg('Could not read the selected image file.');
    reader.readAsDataURL(file);
  };

  const handlePickSample = async (sample: (typeof SAMPLE_SPECIMENS)[number]) => {
    setErrorMsg(null);
    const name = `${sample.id}.jpg`;
    setImageName(name);
    try {
      const resp = await fetch(sample.url);
      const blob = await resp.blob();
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === 'string') {
          setPreviewUrl(reader.result);
          void runAutomaticAnalysis(reader.result, name);
        }
      };
      reader.readAsDataURL(blob);
    } catch {
      setPreviewUrl(sample.url);
      void runAutomaticAnalysis(sample.url, name);
    }
  };

  const startCamera = async () => {
    setErrorMsg(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setErrorMsg('Camera capture is not supported in this browser environment. Please upload a JPG/PNG file.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
      });
      streamRef.current = stream;
      setCameraOpen(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      }, 60);
    } catch {
      setErrorMsg('Camera permission was denied or no camera device was found. Use file upload instead.');
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  };

  const captureCameraFrame = () => {
    if (!videoRef.current) return;
    const video = videoRef.current;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    const name = `camera_capture_${Date.now()}.jpg`;
    setPreviewUrl(dataUrl);
    setImageName(name);
    stopCamera();
    void runAutomaticAnalysis(dataUrl, name);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-stone-900">
            Automatic Leaf Scanner
          </h1>
          <p className="text-sm text-stone-600 mt-1">
            Upload a leaf image for an educational visual screening. A single image cannot confirm
            disease or plant health.
          </p>
        </div>
        <div className="text-xs font-mono-num text-stone-600 flex items-center gap-2 shrink-0">
          {modelBundle ? (
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700 shrink-0" />
          ) : (
            <Loader2 className="w-3.5 h-3.5 text-amber-700 animate-spin shrink-0" />
          )}
          <span>
            {modelBundle
              ? 'Browser model v2 · SYNTHETIC demo'
              : isTrainingModels
              ? 'Warming up MobileNetV2...'
              : 'Initializing Model...'}
          </span>
        </div>
      </div>

      <p className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-950">
        <strong className="mr-1">SYNTHETIC DEMO MODEL.</strong>
        Educational demo, not an agricultural diagnosis; one photo cannot confirm disease.
        Images are analyzed in this browser and are not sent to a cloud service.
      </p>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Primary Upload & Camera Viewport */}
        <div className="lg:col-span-8 bg-white border border-stone-200 rounded-2xl p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="font-display text-base font-semibold text-stone-900">
              Upload or Capture Plant Leaf
            </h2>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-800 text-white text-xs font-semibold hover:bg-emerald-900 cursor-pointer"
              >
                <Upload className="w-3.5 h-3.5" />
                <span>Upload JPG / PNG</span>
              </button>
              <button
                type="button"
                onClick={cameraOpen ? stopCamera : startCamera}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-stone-300 text-xs font-medium text-stone-700 hover:bg-stone-50 cursor-pointer"
              >
                <Camera className="w-3.5 h-3.5" />
                <span>{cameraOpen ? 'Close Camera' : 'Use Camera'}</span>
              </button>
            </div>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            aria-label="Upload leaf image file"
            className="hidden"
            onChange={(e) => {
              handleFileSelected(e.target.files?.[0]);
              e.currentTarget.value = '';
            }}
          />

          {cameraOpen ? (
            <div className="relative rounded-xl overflow-hidden bg-stone-950 border border-stone-300">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                className="w-full h-[360px] object-cover"
              />
              <div className="p-3 bg-stone-900 flex items-center justify-between">
                <span className="text-xs text-stone-300">
                  Center a single leaf in bright diffuse daylight
                </span>
                <button
                  type="button"
                  onClick={captureCameraFrame}
                  className="px-4 py-1.5 rounded-lg bg-emerald-600 text-white text-xs font-semibold hover:bg-emerald-700 cursor-pointer"
                >
                  Capture &amp; Analyze
                </button>
              </div>
            </div>
          ) : previewUrl ? (
            <div className="relative rounded-xl overflow-hidden border border-stone-200 bg-stone-100 h-[360px] flex items-center justify-center">
              <img
                src={previewUrl}
                alt={`Uploaded preview: ${imageName}`}
                referrerPolicy="no-referrer"
                className="w-full h-full object-contain"
              />

              {/* Animated Scanning Beam Overlay */}
              {isScanning && (
                <div
                  className="absolute inset-0 bg-emerald-950/25 pointer-events-none"
                  aria-live="polite"
                >
                  <div className="animate-leaf-scan w-full h-1.5 bg-gradient-to-r from-emerald-300 via-emerald-400 to-emerald-300 shadow-[0_0_18px_rgba(52,211,153,0.95)]" />
                  <div className="absolute bottom-4 left-4 right-4 bg-stone-950/90 text-white rounded-lg px-4 py-3 flex items-center gap-3">
                    <Loader2 className="w-4 h-4 animate-spin text-emerald-400 shrink-0" />
                    <span className="text-xs font-medium">{scanStageText}</span>
                  </div>
                </div>
              )}

              {!isScanning && (
                <button
                  type="button"
                  aria-label="Clear selected leaf image"
                  onClick={() => {
                    setPreviewUrl(null);
                    setImageName('');
                  }}
                  className="absolute top-3 right-3 p-1.5 rounded-lg bg-white/90 border border-stone-200 text-stone-700 hover:bg-white cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </div>
          ) : (
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleFileSelected(e.dataTransfer.files?.[0]);
              }}
              className="h-[360px] rounded-xl border-2 border-dashed border-stone-300 bg-stone-50/70 flex flex-col items-center justify-center p-6 text-center gap-3"
            >
              <div className="w-12 h-12 rounded-xl bg-emerald-50 text-emerald-800 flex items-center justify-center">
                <ImagePlus className="w-6 h-6" />
              </div>
              <div className="space-y-1">
                <p className="text-sm font-semibold text-stone-800">
                  Drag and drop any leaf photograph here
                </p>
                <p className="text-xs text-stone-500">
                  JPG, JPEG, PNG · Visual screening starts immediately
                </p>
              </div>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="mt-1 px-5 py-2.5 rounded-xl bg-emerald-800 text-white text-xs font-semibold hover:bg-emerald-900 cursor-pointer"
              >
                Choose Leaf Photo
              </button>
            </div>
          )}

          {errorMsg && (
            <div
              role="alert"
              className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800 flex items-start gap-2"
            >
              <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{errorMsg}</span>
            </div>
          )}

          {previewUrl && !isScanning && (
            <button
              type="button"
              onClick={() => void runAutomaticAnalysis(previewUrl, imageName || 'uploaded_leaf.jpg')}
              className="w-full inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-emerald-800 text-white text-sm font-semibold hover:bg-emerald-900 transition-colors cursor-pointer"
            >
              <ScanLine className="w-4 h-4" />
              <span>Run Automatic Two-Stage Analysis</span>
            </button>
          )}

          {/* Quick Reference Specimens (zero labels passed to model) */}
          <div className="space-y-2.5 pt-3 border-t border-stone-100">
            <p className="text-xs font-medium text-stone-500">
              Or click a quick sample photograph (analyzed automatically with zero hints):
            </p>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              {SAMPLE_SPECIMENS.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  disabled={isScanning}
                  onClick={() => void handlePickSample(sample)}
                  className="group text-left rounded-lg border border-stone-200 p-2 hover:border-emerald-700 hover:bg-emerald-50/40 disabled:opacity-60 transition-colors cursor-pointer"
                >
                  <img
                    src={sample.url}
                    alt={sample.label}
                    referrerPolicy="no-referrer"
                    className="w-full h-16 object-cover rounded-md mb-1.5"
                  />
                  <p className="text-[11px] font-medium text-stone-800 truncate">
                    {sample.label}
                  </p>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right: Autonomous Pipeline Summary (Zero Manual Input) */}
        <div className="lg:col-span-4 bg-white border border-stone-200 rounded-2xl p-6 space-y-5">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-emerald-700" />
            <h2 className="font-display text-base font-semibold text-stone-900">
              Autonomous Two-Stage AI
            </h2>
          </div>

          <div className="rounded-xl bg-stone-50 divide-y divide-stone-200/70 text-xs text-stone-600 leading-relaxed">
            <div className="p-3.5 space-y-1">
              <p className="font-semibold text-stone-900">Stage 0 · Leaf &amp; Quality Gate</p>
              <p>
                Rejects animals, humans, unrelated objects, blank frames, and severely blurry photos
                instead of guessing a plant.
              </p>
            </div>
            <div className="p-3.5 space-y-1">
              <p className="font-semibold text-stone-900">Stage 1 · Plant Species ID</p>
              <p>
                MobileNetV2 embeddings identify the crop automatically across 15 Indian plants or
                flag <strong>Unknown / Unsupported Plant</strong>.
              </p>
            </div>
            <div className="p-3.5 space-y-1">
              <p className="font-semibold text-stone-900">Visual pattern screening</p>
              <p>
                Displays a legacy model score only. It cannot confirm disease, cause, or nutrient status.
              </p>
            </div>
          </div>

          <label className="flex items-center gap-2.5 pt-2 border-t border-stone-100 cursor-pointer">
            <input
              type="checkbox"
              checked={saveHistory}
              onChange={(e) => setSaveHistory(e.target.checked)}
              className="h-4 w-4 rounded border-stone-300 text-emerald-800 focus:ring-emerald-700"
            />
            <span className="text-xs text-stone-700">
              Save completed scan report to Scan History
            </span>
          </label>

          <div className="pt-2 border-t border-stone-100 text-[11px] text-stone-500 space-y-1.5">
            <p className="flex items-center gap-1.5 text-stone-700 font-medium">
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700 shrink-0" />
              <span>Educational demo · no agricultural diagnosis</span>
            </p>
            <p>
              AI predictions are preliminary and should be verified with an agronomist or local KVK
              for important crop decisions.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
