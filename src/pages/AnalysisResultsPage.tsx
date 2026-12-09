import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  HelpCircle,
  Layers,
  Printer,
  ScanLine,
  ShieldAlert,
  Stethoscope,
} from 'lucide-react';
import {
  buildDiagnosticReportPayload,
  computeLesionAttentionMap,
  getVisualScreeningLabel,
  type LesionTissueBreakdown,
} from '../ml/lesionMap';
import type { AppPage, ScanPredictionResult } from '../types';

interface AnalysisResultsPageProps {
  result: ScanPredictionResult | null;
  onNavigate: (page: AppPage) => void;
}

export function AnalysisResultsPage({ result, onNavigate }: AnalysisResultsPageProps) {
  const [viewMode, setViewMode] = useState<'original' | 'heatmap'>('original');
  const [tissueStats, setTissueStats] = useState<LesionTissueBreakdown | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    setViewMode('original');
    setTissueStats(null);
    if (!result?.imageDataUrl) return;

    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const w = 160;
      const h = 160;
      const offscreen = document.createElement('canvas');
      offscreen.width = w;
      offscreen.height = h;
      const ctx = offscreen.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, w, h);
      const imageData = ctx.getImageData(0, 0, w, h);
      const breakdown = computeLesionAttentionMap(imageData.data, w, h);
      if (!cancelled) {
        setTissueStats(breakdown);
      }
    };
    img.src = result.imageDataUrl;
    return () => {
      cancelled = true;
    };
  }, [result?.id, result?.imageDataUrl]);

  useEffect(() => {
    if (viewMode !== 'heatmap' || !tissueStats || !overlayCanvasRef.current) return;
    const canvas = overlayCanvasRef.current;
    canvas.width = tissueStats.width;
    canvas.height = tissueStats.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const imgData = new ImageData(
      new Uint8ClampedArray(tissueStats.heatmapRgba),
      tissueStats.width,
      tissueStats.height
    );
    ctx.putImageData(imgData, 0, 0);
  }, [viewMode, tissueStats]);

  if (!result) {
    return (
      <div className="bg-white border border-stone-200 rounded-2xl p-10 text-center space-y-4">
        <div className="w-12 h-12 rounded-xl bg-stone-100 text-stone-600 flex items-center justify-center mx-auto">
          <Stethoscope className="w-6 h-6" />
        </div>
        <div className="space-y-1 max-w-md mx-auto">
          <h1 className="font-display text-xl font-bold text-stone-900">
            No Leaf Analysis Selected
          </h1>
          <p className="text-sm text-stone-600">
            Upload or capture a plant leaf photo in the Leaf Scanner to view a non-diagnostic
            visual screening summary.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('scanner')}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-800 text-white text-sm font-semibold hover:bg-emerald-900 cursor-pointer"
        >
          <ScanLine className="w-4 h-4" />
          <span>Go to Leaf Scanner</span>
        </button>
      </div>
    );
  }

  const plantConfPct = (result.plantConfidence * 100).toFixed(1);
  const diseaseConfPct = (result.diseaseConfidence * 100).toFixed(1);
  const handleDownloadJsonReport = () => {
    const payload = buildDiagnosticReportPayload(result);
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${result.id.toLowerCase()}_screening_summary.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-stone-900">
            Automatic Two-Stage Analysis Report
          </h1>
          {result.modelDataSource === 'synthetic_demo' && (
            <span className="inline-flex mt-1 rounded-full bg-amber-100 px-2.5 py-1 text-[10px] font-bold text-amber-900">
              SYNTHETIC DEMO MODEL
            </span>
          )}
          <p className="text-xs text-stone-500 mt-1 font-mono-num">
            {result.id} · {new Date(result.timestamp).toLocaleString()} · {result.modelArchitecture}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 no-print">
          <button
            type="button"
            onClick={handleDownloadJsonReport}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-stone-300 bg-white text-stone-800 text-xs font-semibold hover:bg-stone-50 cursor-pointer whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export Report JSON</span>
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-stone-300 bg-white text-stone-800 text-xs font-semibold hover:bg-stone-50 cursor-pointer whitespace-nowrap shrink-0"
          >
            <Printer className="w-3.5 h-3.5" />
            <span>Print Report</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('scanner')}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-emerald-800 text-white text-xs font-semibold hover:bg-emerald-900 cursor-pointer whitespace-nowrap shrink-0"
          >
            <ScanLine className="w-3.5 h-3.5" />
            <span>Scan Another Image</span>
          </button>
        </div>
      </div>

      <p className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-950">
        Educational demo, not an agricultural diagnosis; one photo cannot confirm disease.
      </p>
      {result.quality.warnings.length > 0 && (
        <p role="alert" className="rounded-lg border border-orange-200 bg-orange-50 px-4 py-3 text-xs text-orange-950">
          Image quality warning: {result.quality.warnings.join(' ')}
        </p>
      )}

      {/* Top Outcome Banner */}
      {result.isUnknownOrNonLeaf ? (
        <div
          role="alert"
          className="rounded-xl border border-amber-300 bg-amber-50 p-5 flex items-start gap-3.5"
        >
          <HelpCircle className="w-6 h-6 text-amber-800 shrink-0 mt-0.5" />
          <div className="space-y-1.5">
            <p className="font-display text-base font-bold text-amber-950">
              Unknown / Unsupported Plant — Unable to Identify Leaf
            </p>
            <p className="text-sm text-amber-900 leading-relaxed">
              Unable to identify this image. Please upload a clear plant leaf photograph.
            </p>
            {result.rejectionReason && (
              <p className="text-xs text-amber-800">
                Screening detail: {result.rejectionReason}
              </p>
            )}
          </div>
        </div>
      ) : result.healthStatus === 'Uncertain / Not Applicable' ? (
        <div className="rounded-xl border border-amber-300 bg-amber-50 p-5 flex items-start gap-3.5">
          <AlertTriangle className="w-6 h-6 text-amber-800 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-display text-base font-bold text-amber-950">
              Plant match: {result.identifiedPlantName} ({plantConfPct}%) · Screening inconclusive
            </p>
            <p className="text-sm text-amber-900 leading-relaxed">
              Pattern confidence ({diseaseConfPct}%) or image quality was insufficient for a
              supported visual match. Please capture a clearer daylight close-up.
            </p>
          </div>
        </div>
      ) : result.healthStatus === 'Healthy' ? (
        <div className="rounded-xl border border-emerald-300 bg-emerald-50 p-5 flex items-start gap-3.5">
          <CheckCircle2 className="w-6 h-6 text-emerald-800 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-display text-base font-bold text-emerald-950">
              {result.identifiedPlantName} · Visual pattern resembles the healthy reference
            </p>
            <p className="text-sm text-emerald-900">
              Plant match confidence:{' '}
              <span className="font-mono-num font-semibold">{plantConfPct}%</span> · Visual pattern
              Pattern score: <span className="font-mono-num font-semibold">{diseaseConfPct}%</span>
            </p>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-red-200 bg-red-50/85 p-5 flex items-start gap-3.5">
          <ShieldAlert className="w-6 h-6 text-red-700 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-display text-base font-bold text-red-950">
              {result.identifiedPlantName} · Visible pattern flagged for review
            </p>
            <p className="text-sm text-red-900">
              This is a screening output, not a diagnosis. Pattern score:{' '}
              <span className="font-mono-num font-semibold">{diseaseConfPct}%</span>
            </p>
          </div>
        </div>
      )}

      {/* Main Two-Column Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Image + Lesion Overlay + Stage 1/2 Confidence + Quality Audit */}
        <div className="lg:col-span-5 space-y-5">
          <div className="bg-white border border-stone-200 rounded-2xl p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-stone-800 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-emerald-700" />
                <span>Specimen Inspection</span>
              </span>
              {!result.isUnknownOrNonLeaf && (
                <div className="inline-flex items-center p-0.5 bg-stone-100 rounded-lg text-[11px] font-semibold no-print">
                  <button
                    type="button"
                    onClick={() => setViewMode('original')}
                    className={`px-2.5 py-1 rounded-md cursor-pointer transition-colors ${
                      viewMode === 'original'
                        ? 'bg-white text-stone-900 shadow-sm'
                        : 'text-stone-600 hover:text-stone-900'
                    }`}
                  >
                    Original
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode('heatmap')}
                    className={`px-2.5 py-1 rounded-md cursor-pointer transition-colors ${
                      viewMode === 'heatmap'
                        ? 'bg-white text-stone-900 shadow-sm'
                        : 'text-stone-600 hover:text-stone-900'
                    }`}
                  >
                    Lesion Map
                  </button>
                </div>
              )}
            </div>

            <div className="relative rounded-xl bg-stone-100 overflow-hidden h-64 flex items-center justify-center">
              <img
                src={result.imageDataUrl}
                alt={`Analyzed image: ${result.identifiedPlantName}`}
                referrerPolicy="no-referrer"
                className="w-full h-full object-contain"
              />
              {viewMode === 'heatmap' && (
                <canvas
                  ref={overlayCanvasRef}
                  aria-label="Botanical lesion and chlorosis chromaticity map overlay"
                  className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                />
              )}
            </div>

            {viewMode === 'heatmap' && tissueStats && (
              <div className="rounded-xl bg-stone-50 p-3 space-y-2 text-[11px]">
                <div className="flex items-center justify-between text-stone-700">
                  <span className="font-semibold">Surface Chromaticity Breakdown</span>
                  <span className="font-mono-num font-semibold text-stone-900">
                    Affected Markers: {tissueStats.totalAffectedPct}%
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono-num">
                  <div className="flex items-center gap-1.5 text-stone-700">
                    <span className="w-2.5 h-2.5 rounded-sm bg-emerald-600 shrink-0" />
                    <span>Leaf {tissueStats.healthyGreenPct}%</span>
                  </div>
                  <div className="flex items-center gap-1.5 text-stone-700">
                    <span className="w-2.5 h-2.5 rounded-sm bg-amber-400 shrink-0" />
                    <span>Chlorosis {tissueStats.chloroticYellowPct}%</span>
                  </div>
                  <div className="flex items-center gap-1.5 text-stone-700">
                    <span className="w-2.5 h-2.5 rounded-sm bg-red-600 shrink-0" />
                    <span>Necrosis {tissueStats.necroticBlightPct}%</span>
                  </div>
                  <div className="flex items-center gap-1.5 text-stone-700">
                    <span className="w-2.5 h-2.5 rounded-sm bg-sky-400 shrink-0" />
                    <span>Mildew {tissueStats.mildewWhitePct}%</span>
                  </div>
                </div>
              </div>
            )}

            {/* Two-Stage Summary Metrics */}
            <div className="grid grid-cols-2 gap-3 pt-1">
              <div className="p-3 rounded-xl bg-stone-50">
                <p className="text-[11px] font-medium text-stone-500">Stage 1 · Identified Plant</p>
                <p className="font-display text-sm font-bold text-stone-900 mt-0.5">
                  {result.identifiedPlantName}
                </p>
                <p className="text-xs font-mono-num text-emerald-800 font-semibold mt-0.5">
                  Confidence: {result.plantConfidence > 0 ? `${plantConfPct}%` : 'Rejected (Gate)'}
                </p>
              </div>

              <div className="p-3 rounded-xl bg-stone-50">
                <p className="text-[11px] font-medium text-stone-500">Visual pattern screen</p>
                <p className="font-display text-sm font-bold text-stone-900 mt-0.5">
                  {getVisualScreeningLabel(result)}
                </p>
                <p className="text-xs font-mono-num text-stone-700 font-semibold mt-0.5">
                  {result.isUnknownOrNonLeaf
                    ? 'Not assessed'
                    : `Pattern score: ${diseaseConfPct}%`}
                </p>
              </div>
            </div>

            {/* Stage 1 Top Candidates */}
            {result.plantTopCandidates.length > 0 && (
              <div className="pt-3 border-t border-stone-100 space-y-2">
                <p className="text-xs font-semibold text-stone-800">Plant match candidates</p>
                {result.plantTopCandidates.slice(0, 4).map((cand) => (
                  <div key={cand.species} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-stone-700">{cand.species}</span>
                      <span className="font-mono-num text-stone-900 font-medium">
                        {(cand.probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 rounded-sm bg-stone-100 overflow-hidden">
                      <div
                        className={`h-full rounded-sm ${
                          cand.species === result.identifiedPlantName
                            ? 'bg-emerald-700'
                            : 'bg-stone-300'
                        }`}
                        style={{ width: `${Math.max(2, cand.probability * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}

            <p className="border-t border-stone-100 pt-3 text-xs text-stone-600">
              Educational demo only. A visual pattern score does not establish a disease or cause.
            </p>
          </div>

          {/* Image Quality Audit */}
          <div className="bg-white border border-stone-200 rounded-2xl p-5 space-y-3">
            <h2 className="font-display text-sm font-semibold text-stone-900">
              Image Quality &amp; Leaf Gate Audit
            </h2>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="p-3 rounded-lg bg-stone-50">
                <p className="text-stone-500">Sharpness (Laplacian)</p>
                <p className="font-mono-num font-semibold text-stone-900 mt-0.5">
                  {result.quality.blurVariance} {result.quality.isBlurry ? '(Blurry)' : '(Sharp)'}
                </p>
              </div>
              <div className="p-3 rounded-lg bg-stone-50">
                <p className="text-stone-500">Brightness</p>
                <p className="font-mono-num font-semibold text-stone-900 mt-0.5">
                  {result.quality.meanBrightness}/255 {result.quality.isDim ? '(Dim)' : '(Balanced)'}
                </p>
              </div>
              <div className="p-3 rounded-lg bg-stone-50">
                <p className="text-stone-500">Foliage Area</p>
                <p className="font-mono-num font-semibold text-stone-900 mt-0.5">
                  {(result.quality.foliageCoverage * 100).toFixed(1)}%
                </p>
              </div>
              <div className="p-3 rounded-lg bg-stone-50">
                <p className="text-stone-500">Warm Cast Shift</p>
                <p className="font-mono-num font-semibold text-stone-900 mt-0.5">
                  {(result.quality.warmthShift * 100).toFixed(1)}%
                </p>
              </div>
            </div>

            {result.imageNetHints && result.imageNetHints.length > 0 && (
              <p className="text-[11px] text-stone-500">
                MobileNetV2 visual context:{' '}
                {result.imageNetHints
                  .slice(0, 3)
                  .map((h) => `${h.className} (${(h.probability * 100).toFixed(0)}%)`)
                  .join(', ')}
              </p>
            )}
          </div>
        </div>

        {/* Right Column: Screening scope and next steps */}
        <div className="lg:col-span-7 space-y-5">
          {result.isUnknownOrNonLeaf || !result.matchedDisease ? (
            <div className="bg-white border border-stone-200 rounded-2xl p-6 space-y-5">
              <div className="border-b border-stone-100 pb-4">
                <p className="text-xs font-medium text-amber-800">
                  Stage 0 / Stage 1 Safeguard Triggered
                </p>
                <h2 className="font-display text-xl font-bold text-stone-900 mt-1">
                  No Supported Visual Match
                </h2>
              </div>
              <p className="text-sm text-stone-700 leading-relaxed">
                LeafCare AI could not support a visual match for this image. It does not determine
                disease, cause, or nutrient status.
              </p>
              <div className="rounded-xl bg-stone-50 p-4 space-y-2 text-xs text-stone-700">
                <p className="font-semibold text-stone-900">For a clearer screening image:</p>
                <ul className="list-disc pl-4 space-y-1">
                  <li>Capture a single clear leaf filling most of the frame in natural daylight.</li>
                  <li>Avoid motion blur, extreme darkness, or indoor glare.</li>
                  <li>
                    Currently supported 15 Indian species: Mango, Guava, Hibiscus, Rose, Almond,
                    Pomegranate, Jackfruit, Neem, Jasmine, Amla, Tomato, Chilli, Brinjal, Banana,
                    and Curry Leaves.
                  </li>
                </ul>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('scanner')}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-800 text-white text-sm font-semibold hover:bg-emerald-900 cursor-pointer no-print"
              >
                <ScanLine className="w-4 h-4" />
                <span>Upload Clear Leaf Photograph</span>
              </button>
            </div>
          ) : (
            <div className="bg-white border border-stone-200 rounded-2xl p-6 space-y-3">
              <p className="text-xs font-medium text-emerald-800">Visual screening output</p>
              <h2 className="font-display text-xl font-bold text-stone-900">
                Pattern flagged for human review
              </h2>
              <p className="text-sm text-stone-700 leading-relaxed">
                The legacy browser classifier found a non-healthy visual pattern. It cannot confirm
                a disease, pathogen, or cause. Do not use this output alone to choose a treatment;
                consult a qualified plant-health professional.
              </p>
              <p className="text-xs text-stone-600">
                Plant match confidence: {plantConfPct}% · Pattern score: {diseaseConfPct}%
              </p>
            </div>
          )}

          <div className="rounded-xl border border-stone-200 bg-stone-50 p-4 text-xs text-stone-600 leading-relaxed">
            <strong>Preliminary AI Screening Disclaimer:</strong> AI predictions are preliminary and
            should be verified for important crop decisions with a qualified agronomist or local
            Krishi Vigyan Kendra (KVK).
          </div>
        </div>
      </div>
    </div>
  );
}
