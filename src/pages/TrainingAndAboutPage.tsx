import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Cpu,
  Database,
  Download,
  FileCode2,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
  Upload,
} from 'lucide-react';
import { TrainingCurvesChart } from '../components/TrainingCurvesChart';
import {
  type DatasetAuditReport,
  type DatasetManifestRecord,
  type EvaluationSummary,
  type LightingGroup,
} from '../types';

interface TrainingAndAboutPageProps {
  records: DatasetManifestRecord[];
  audit: DatasetAuditReport | null;
  stage1Eval: EvaluationSummary | null;
  stage2Eval: EvaluationSummary | null;
  experiments: EvaluationSummary[];
  syntheticRuns: EvaluationSummary[];
  holdoutLighting: LightingGroup | 'none';
  setHoldoutLighting: (val: LightingGroup | 'none') => void;
  abstentionThreshold: number;
  setAbstentionThreshold: (val: number) => void;
  isTraining: boolean;
  trainingLogs: string[];
  onTrainModels: () => Promise<unknown>;
  onResetCalibration: () => Promise<void>;
  onLoadSyntheticDemo: () => Promise<void>;
}

type SubTab = 'train' | 'manifest' | 'upload' | 'architecture';

export function TrainingAndAboutPage({
  records,
  audit,
  stage1Eval,
  stage2Eval,
  experiments,
  syntheticRuns,
  holdoutLighting,
  setHoldoutLighting,
  abstentionThreshold,
  setAbstentionThreshold,
  isTraining,
  trainingLogs,
  onTrainModels,
  onResetCalibration,
  onLoadSyntheticDemo,
}: TrainingAndAboutPageProps) {
  const [activeTab, setActiveTab] = useState<SubTab>('train');
  const [selectedEvalView, setSelectedEvalView] = useState<'stage2' | 'stage1'>('stage2');

  const [bulkFiles, setBulkFiles] = useState<File[]>([]);
  const [bulkConsent, setBulkConsent] = useState(false);
  const [bulkImportMsg, setBulkImportMsg] = useState<string | null>(null);
  const [isBulkImporting, setIsBulkImporting] = useState(false);
  const [isLoadingSyntheticDemo, setIsLoadingSyntheticDemo] = useState(false);
  const [syntheticDemoError, setSyntheticDemoError] = useState<string | null>(null);
  const [realReport, setRealReport] = useState<Record<string, unknown> | null>(null);
  const resultRecordsCount = records.filter((record) => record.source === 'synthetic_demo').length;

  // Python script viewer
  const [pythonScript, setPythonScript] = useState<string>('');
  const [pythonReqs, setPythonReqs] = useState<string>('');

  useEffect(() => {
    fetch('/api/python-pipeline')
      .then((r) => r.json())
      .then((d) => {
        if (d.script) setPythonScript(d.script);
        if (d.requirements) setPythonReqs(d.requirements);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    fetch('/api/reports/evaluation')
      .then((r) => r.json())
      .then((data) => setRealReport(data.exists ? data : null))
      .catch(() => setRealReport(null));
  }, []);

  const handleLoadSyntheticDemo = async () => {
    setSyntheticDemoError(null);
    setIsLoadingSyntheticDemo(true);
    try {
      await onLoadSyntheticDemo();
    } catch (error) {
      setSyntheticDemoError(
        error instanceof Error ? error.message : 'Could not load synthetic demo data.'
      );
    } finally {
      setIsLoadingSyntheticDemo(false);
    }
  };

  const handleBulkImport = async () => {
    setBulkImportMsg(null);
    if (bulkFiles.length === 0) {
      setBulkImportMsg('Choose one or more correctly named image files first.');
      return;
    }
    if (!bulkConsent) {
      setBulkImportMsg('Confirm that you own these photos or have permission to use them.');
      return;
    }
    setIsBulkImporting(true);
    let imported = 0;
    const errors: string[] = [];
    try {
      for (const file of bulkFiles) {
        const imageDataUrl = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () =>
            typeof reader.result === 'string' ? resolve(reader.result) : reject(new Error('Could not read file.'));
          reader.onerror = () => reject(new Error(`Could not read ${file.name}.`));
          reader.readAsDataURL(file);
        });
        const response = await fetch('/api/real-data/import', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ fileName: file.name, imageDataUrl, ownerConsentGranted: bulkConsent }),
        });
        const body = await response.json();
        if (response.ok) imported++;
        else errors.push(`${file.name}: ${body.error || 'import failed'}`);
      }
      setBulkImportMsg(
        `Imported ${imported} of ${bulkFiles.length} photo(s) to local data/real/.${errors.length ? ` ${errors.join(' ')}` : ' Run the real-photo pipeline to create the manifest and reports.'}`
      );
      if (imported > 0) setBulkFiles([]);
    } catch (error) {
      setBulkImportMsg(error instanceof Error ? error.message : 'Bulk import failed.');
    } finally {
      setIsBulkImporting(false);
    }
  };

  const activeEval =
    selectedEvalView === 'stage1' ? stage1Eval ?? stage2Eval : stage2Eval ?? stage1Eval;

  const downloadFile = (filename: string, content: string, mime = 'text/plain;charset=utf-8') => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportManifestCsv = () => {
    const headers = [
      'image_id',
      'plant_species',
      'label',
      'plant_group_id',
      'lighting_group',
      'capture_device',
      'location_group',
      'blur_variance',
      'mean_brightness',
      'sha256',
      'source',
      'license',
    ];
    const rows = records.map((r) => [
      r.image_id,
      r.plant_species,
      r.label,
      r.plant_group_id,
      r.lighting_group,
      r.capture_device,
      r.location_group,
      r.blur_variance ?? '',
      r.mean_brightness ?? '',
      r.sha256,
      r.source ?? '',
      r.license,
    ]);
    const csv = [headers, ...rows]
      .map((row) =>
        row
          .map((cell) => {
            const s = String(cell);
            return s.includes(',') || s.includes('"') ? `"${s.replace(/"/g, '""')}"` : s;
          })
          .join(',')
      )
      .join('\n');
    downloadFile('leafcare_dataset_manifest.csv', csv, 'text/csv;charset=utf-8');
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-stone-900">
          ML Training Lab, Two-Stage Evaluation &amp; Architecture
        </h1>
        <p className="text-sm text-stone-600 mt-1">
          Synthetic demo metrics are kept separate and visibly tagged. Only real or consented photos
          may produce real-photo results.
        </p>
      </div>

      {/* Sub-navigation Tabs */}
      <div className="flex flex-wrap items-center gap-1 p-1 bg-stone-200/70 rounded-xl w-fit">
        {(
          [
            ['train', 'Train & Evaluate'],
            ['manifest', 'Manifest & Quality Audit'],
            ['upload', 'Contribute Training Photo'],
            ['architecture', 'Architecture & Python Pipeline'],
          ] as Array<[SubTab, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setActiveTab(id)}
            className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              activeTab === id
                ? 'bg-white text-stone-900 shadow-sm'
                : 'text-stone-600 hover:text-stone-900'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* TAB 1: TRAIN & EVALUATE */}
      {activeTab === 'train' && (
        <div className="space-y-6">
          <div className="bg-white border border-stone-200 rounded-2xl p-6 space-y-5">
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-stone-100 pb-4">
              <div>
                <h2 className="font-display text-lg font-bold text-stone-900">
                  Legacy browser model training (not SRS results)
                </h2>
                <p className="text-xs text-stone-600 mt-0.5">
                  Legacy in-app model demo. It trains only on generated synthetic records; its metrics are not real-photo evidence.
                </p>
              </div>
              <div className="flex flex-col sm:flex-row gap-2">
                <button
                  type="button"
                  disabled={isTraining || isLoadingSyntheticDemo}
                  onClick={() => void handleLoadSyntheticDemo()}
                  className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl border-2 border-amber-500 bg-amber-100 text-amber-950 text-sm font-bold hover:bg-amber-200 disabled:opacity-60 cursor-pointer"
                >
                  {isLoadingSyntheticDemo ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>Loading synthetic demo data...</span>
                    </>
                  ) : (
                    <>
                      <Database className="w-4 h-4" />
                      <span>Load synthetic demo data (demo only)</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  disabled={isTraining || resultRecordsCount < 15 || isLoadingSyntheticDemo}
                  onClick={() => void onTrainModels()}
                  className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-800 text-white text-sm font-semibold hover:bg-emerald-900 disabled:opacity-60 cursor-pointer whitespace-nowrap shrink-0"
                >
                  {isTraining ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>Training Two-Stage Heads...</span>
                    </>
                  ) : (
                    <>
                      <Play className="w-4 h-4" />
                      <span>Re-Train Two-Stage MobileNetV2</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-950">
              <strong>SYNTHETIC DEMO ONLY:</strong> One click loads generated demo records and
              automatically trains this legacy model. Real photos are not included in training.
            </div>
            {syntheticDemoError && (
              <p role="alert" className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-900">
                {syntheticDemoError}
              </p>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              <div className="space-y-1.5">
                <label htmlFor="holdout-select" className="block text-xs font-medium text-stone-700">
                  Synthetic lighting-group holdout (demo only)
                </label>
                <select
                  id="holdout-select"
                  value={holdoutLighting}
                  onChange={(e) => setHoldoutLighting(e.target.value as LightingGroup | 'none')}
                  className="w-full rounded-lg border border-stone-300 bg-white px-3 py-2 text-sm text-stone-900"
                >
                  <option value="none">
                    Species-Stratified Synthetic Plant-Group Split (All Lighting)
                  </option>
                  <option value="warm_indoor">
                    Hold Out Warm Indoor Lighting for Test
                  </option>
                  <option value="dim_cluttered">
                    Hold Out Dim Cluttered Lighting for Test
                  </option>
                </select>
                <p className="text-[11px] text-stone-500">
                  Same <code className="font-mono-num text-stone-700">plant_group_id</code> never crosses between training and test partitions.
                </p>
              </div>

              <div className="space-y-1.5">
                <label htmlFor="threshold-range" className="block text-xs font-medium text-stone-700">
                  Legacy pattern-score threshold:{' '}
                  <span className="font-mono-num font-semibold">
                    {(abstentionThreshold * 100).toFixed(0)}%
                  </span>
                </label>
                <input
                  id="threshold-range"
                  type="range"
                  min={0.35}
                  max={0.85}
                  step={0.02}
                  value={abstentionThreshold}
                  onChange={(e) => setAbstentionThreshold(Number(e.target.value))}
                  className="w-full accent-emerald-800"
                />
                <p className="text-[11px] text-stone-500">
                  Low-confidence or severely blurry predictions defer cleanly instead of guessing.
                </p>
              </div>
            </div>

            {trainingLogs.length > 0 && (
              <div className="rounded-xl bg-stone-950 text-stone-100 p-4 font-mono-num text-xs space-y-1 max-h-44 overflow-y-auto">
                {trainingLogs.map((line, i) => (
                  <p key={i} className="leading-relaxed">
                    {line}
                  </p>
                ))}
              </div>
            )}
          </div>

          {/* Honest Dataset Limitations Banner */}
          <div className="bg-amber-50/70 border border-amber-200 rounded-xl p-4 flex items-start gap-3 text-xs text-stone-700">
            <AlertTriangle className="w-4 h-4 text-amber-800 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold text-stone-900">
                Dataset Scope &amp; Model Limitations (Honest Disclosure)
              </p>
              <p className="mt-0.5 leading-relaxed">
                The generated calibration images are <strong>synthetic, self-generated</strong>.
                Demo-only training metrics use a held-out synthetic split and are kept separate from
                real-photo reports. The application is an educational screening demo, not an
                agricultural diagnosis.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-white border border-emerald-200 rounded-xl p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-display text-base font-bold text-stone-900">Real-photo test results</h3>
                <span className="rounded-full bg-emerald-100 px-2.5 py-1 text-[10px] font-bold text-emerald-900">
                  REAL — TEST ONLY
                </span>
              </div>
              {realReport?.baseline ? (
                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div><p className="text-stone-500">Test photos</p><p className="font-mono-num text-lg font-bold">{String((realReport.baseline as { normal_test?: { count?: number } }).normal_test?.count ?? 'N/A')}</p></div>
                  <div><p className="text-stone-500">Accuracy</p><p className="font-mono-num text-lg font-bold">{(((realReport.baseline as { normal_test?: { accuracy?: number } }).normal_test?.accuracy ?? 0) * 100).toFixed(1)}%</p></div>
                  <div><p className="text-stone-500">Macro-F1</p><p className="font-mono-num text-lg font-bold">{(((realReport.baseline as { normal_test?: { macro_f1?: number } }).normal_test?.macro_f1 ?? 0) * 100).toFixed(1)}%</p></div>
                  <div><p className="text-stone-500">Abstention</p><p className="font-mono-num text-lg font-bold">{(((realReport.baseline as { normal_test?: { abstention_rate?: number } }).normal_test?.abstention_rate ?? 0) * 100).toFixed(1)}%</p></div>
                </div>
              ) : (
                <p className="text-sm text-stone-600">No real-photo evaluation JSON is available.</p>
              )}
              <p className="text-[11px] text-stone-500">30 real photos; 60 synthetic samples were training-only. No real photo was used to train.</p>
            </div>

            <div className="bg-white border border-amber-200 rounded-xl p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-display text-base font-bold text-stone-900">Synthetic demo results</h3>
                <span className="rounded-full bg-amber-100 px-2.5 py-1 text-[10px] font-bold text-amber-900">
                  SYNTHETIC — NOT REAL EVIDENCE
                </span>
              </div>
              {syntheticRuns.length > 0 ? (
                <div className="space-y-2">
                  {syntheticRuns.slice(0, 4).map((run) => (
                    <p key={`${run.modelId}-${run.trainedAt}`} className="text-xs text-stone-700">
                      {run.modelName}: {(run.accuracy * 100).toFixed(1)}% accuracy
                    </p>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-stone-600">No synthetic evaluation records are currently loaded.</p>
              )}
              <p className="text-[11px] text-stone-500">Synthetic calibration metrics are interface demonstrations and must not be reported as real-world results.</p>
            </div>
          </div>

          {/* Evaluation Section */}
          {!activeEval ? (
            <div className="bg-white border border-stone-200 rounded-2xl p-8 text-center space-y-3">
              <Cpu className="w-8 h-8 text-stone-400 mx-auto" />
              <h3 className="font-display text-lg font-bold text-stone-900">
                {isTraining ? 'Computing Evaluation Metrics...' : 'No Evaluation Metrics Yet'}
              </h3>
              <p className="text-sm text-stone-600 max-w-lg mx-auto">
                Accuracy, Precision, Recall, F1-score, and Confusion Matrices are calculated on the
                held-out synthetic plant-group split and are not real-photo evidence.
              </p>
            </div>
          ) : (
            <div className="space-y-6">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {[stage1Eval, stage2Eval].map(
                  (ev) =>
                    ev && (
                      <div
                        key={ev.modelId}
                        className="bg-white border border-stone-200 rounded-xl p-5 space-y-3"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <h3 className="font-display text-base font-bold text-stone-900">
                            {ev.modelName}
                          </h3>
                          <div className="flex items-center gap-2 shrink-0">
                            {ev.dataSource === 'synthetic_demo' && (
                              <span className="rounded-full bg-amber-100 px-2.5 py-1 text-[10px] font-bold text-amber-900">
                                SYNTHETIC
                              </span>
                            )}
                            <span className="text-xs text-emerald-800 font-medium whitespace-nowrap">
                              Leakage: {ev.groupLeakageCount} groups
                            </span>
                          </div>
                        </div>
                        <div className="grid grid-cols-4 gap-2 text-xs pt-1">
                          <div>
                            <p className="text-stone-500">Accuracy</p>
                            <p className="font-mono-num text-base font-bold text-stone-900">
                              {(ev.accuracy * 100).toFixed(1)}%
                            </p>
                          </div>
                          <div>
                            <p className="text-stone-500">Macro F1</p>
                            <p className="font-mono-num text-base font-bold text-stone-900">
                              {(ev.macroF1 * 100).toFixed(1)}%
                            </p>
                          </div>
                          <div>
                            <p className="text-stone-500">Selective Acc</p>
                            <p className="font-mono-num text-base font-bold text-emerald-800">
                              {(ev.selectiveAccuracy * 100).toFixed(1)}%
                            </p>
                          </div>
                          <div>
                            <p className="text-stone-500">ECE Error</p>
                            <p className="font-mono-num text-base font-bold text-stone-900">
                              {(ev.ece * 100).toFixed(1)}%
                            </p>
                          </div>
                        </div>
                        <p className="text-[11px] text-stone-500 font-mono-num">
                          Train: {ev.trainSamples} ({ev.trainGroups} groups) · Test: {ev.testSamples}{' '}
                          ({ev.testGroups} groups) · Abstention Rate:{' '}
                          {(ev.abstentionRate * 100).toFixed(1)}%
                        </p>
                      </div>
                    )
                )}
              </div>

              {/* Detailed View Selector */}
              <div className="bg-white border border-stone-200 rounded-2xl p-6 space-y-6">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-stone-100 pb-4">
                  <div>
                    <h3 className="font-display text-lg font-bold text-stone-900">
                      Confusion Matrix, Per-Class Recall &amp; Synthetic Group Split
                    </h3>
                    <p className="text-xs text-stone-500">
                      {activeEval.dataSource === 'synthetic_demo' && (
                        <span className="font-bold text-amber-800">SYNTHETIC · </span>
                      )}
                      Inspecting: {activeEval.modelName}
                    </p>
                  </div>

                  {stage1Eval && stage2Eval && (
                    <div className="flex items-center gap-1 p-1 bg-stone-100 rounded-lg w-fit">
                      <button
                        type="button"
                        onClick={() => setSelectedEvalView('stage2')}
                        className={`px-3 py-1.5 rounded-md text-xs font-semibold cursor-pointer ${
                          selectedEvalView === 'stage2'
                            ? 'bg-white text-stone-900 shadow-sm'
                            : 'text-stone-600'
                        }`}
                      >
                        Stage 2: Disease (5)
                      </button>
                      <button
                        type="button"
                        onClick={() => setSelectedEvalView('stage1')}
                        className={`px-3 py-1.5 rounded-md text-xs font-semibold cursor-pointer ${
                          selectedEvalView === 'stage1'
                            ? 'bg-white text-stone-900 shadow-sm'
                            : 'text-stone-600'
                        }`}
                      >
                        Stage 1: Plant Species (15)
                      </button>
                    </div>
                  )}
                </div>

                {/* Training & Validation Epoch Curves */}
                <TrainingCurvesChart
                  history={activeEval.trainingHistory}
                  title={`Optimization History (${activeEval.trainingHistory.length} Epochs)`}
                />

                {/* Confusion Matrix */}
                <div className="space-y-2 pt-2 border-t border-stone-100">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-xs font-semibold text-stone-800">
                      Confusion Matrix (Rows = True Label, Columns = Predicted Label)
                    </h4>
                    <button
                      type="button"
                      onClick={() =>
                        downloadFile(
                          `${activeEval.modelId}_evaluation.json`,
                          JSON.stringify(activeEval, null, 2),
                          'application/json'
                        )
                      }
                      className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-800 hover:text-emerald-950 cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>Export Evaluation JSON</span>
                    </button>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-[11px] border-collapse font-mono-num">
                      <thead>
                        <tr className="border-b border-stone-200 text-stone-600">
                          <th className="py-2 px-2 text-left font-sans">True \ Pred</th>
                          {activeEval.classLabels.map((c) => (
                            <th key={c} className="py-2 px-1.5 text-center font-sans whitespace-nowrap">
                              {c.length > 10 ? c.slice(0, 8) : c}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-stone-100">
                        {activeEval.confusionMatrix.map((row, rIdx) => (
                          <tr key={activeEval.classLabels[rIdx] ?? rIdx}>
                            <td className="py-1.5 px-2 font-sans font-medium text-stone-900 whitespace-nowrap">
                              {activeEval.classLabels[rIdx]}
                            </td>
                            {row.map((val, cIdx) => (
                              <td
                                key={cIdx}
                                className={`py-1.5 px-1.5 text-center font-semibold ${
                                  rIdx === cIdx && val > 0
                                    ? 'bg-emerald-100 text-emerald-950'
                                    : val > 0
                                    ? 'bg-red-50 text-red-800'
                                    : 'text-stone-300'
                                }`}
                              >
                                {val}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Per-Class Precision, Recall, F1 */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-2">
                  <div className="lg:col-span-7 space-y-2">
                    <h4 className="text-xs font-semibold text-stone-800">
                      Per-Class Precision, Recall &amp; F1-Score
                    </h4>
                    <div className="overflow-x-auto rounded-xl bg-stone-50/70 max-h-72 overflow-y-auto">
                      <table className="w-full text-xs border-collapse">
                        <thead className="sticky top-0 bg-stone-100 border-b border-stone-200 text-stone-600">
                          <tr>
                            <th className="py-2 px-3 text-left">Class</th>
                            <th className="py-2 px-3 text-right">Support</th>
                            <th className="py-2 px-3 text-right">Precision</th>
                            <th className="py-2 px-3 text-right">Recall</th>
                            <th className="py-2 px-3 text-right">F1-Score</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-stone-200/70">
                          {activeEval.perClass.map((row) => (
                            <tr key={row.label}>
                              <td className="py-2 px-3 font-medium text-stone-900">{row.label}</td>
                              <td className="py-2 px-3 text-right font-mono-num">{row.support}</td>
                              <td className="py-2 px-3 text-right font-mono-num">
                                {(row.precision * 100).toFixed(1)}%
                              </td>
                              <td className="py-2 px-3 text-right font-mono-num">
                                {(row.recall * 100).toFixed(1)}%
                              </td>
                              <td className="py-2 px-3 text-right font-mono-num font-semibold">
                                {(row.f1Score * 100).toFixed(1)}%
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Lighting Group Breakdown */}
                  <div className="lg:col-span-5 space-y-2">
                    <h4 className="text-xs font-semibold text-stone-800">
                      Synthetic test split by lighting group
                    </h4>
                    <div className="rounded-xl bg-stone-50 divide-y divide-stone-200/70">
                      {activeEval.byLightingGroup.map((lg) => (
                        <div
                          key={lg.lightingGroup}
                          className="p-3.5 flex items-center justify-between text-xs"
                        >
                          <div>
                            <p className="font-semibold text-stone-900">{lg.lightingGroup}</p>
                            <p className="text-stone-500 font-mono-num">
                              N={lg.count} · Abstained: {lg.abstainedCount}
                            </p>
                          </div>
                          <p className="font-mono-num text-base font-bold text-stone-900">
                            {(lg.accuracy * 100).toFixed(1)}%
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              {/* Persisted Experiment Run History */}
              {experiments.length > 0 && (
                <div className="bg-white border border-stone-200 rounded-2xl overflow-hidden">
                  <div className="px-6 py-4 border-b border-stone-200 flex items-center justify-between gap-4">
                    <div>
                      <h3 className="font-display text-base font-bold text-stone-900">
                        Experiment Run History
                      </h3>
                      <p className="text-xs text-stone-500">
                        Recent real evaluation runs recorded across Stage 1 and Stage 2 training splits.
                      </p>
                    </div>
                    <span className="text-xs font-mono-num text-stone-500">
                      {experiments.length} logged runs
                    </span>
                  </div>
                  <div className="overflow-x-auto max-h-64">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead className="sticky top-0 bg-stone-50 border-b border-stone-200 text-stone-600">
                        <tr>
                          <th className="py-2.5 px-4">Timestamp</th>
                          <th className="py-2.5 px-4">Model Head</th>
                          <th className="py-2.5 px-4 text-right">Split (Train/Test)</th>
                          <th className="py-2.5 px-4 text-right">Accuracy</th>
                          <th className="py-2.5 px-4 text-right">Macro F1</th>
                          <th className="py-2.5 px-4 text-right">Selective Acc</th>
                          <th className="py-2.5 px-4 text-right">ECE</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-stone-100 font-mono-num">
                        {experiments.slice(0, 10).map((exp, idx) => (
                          <tr key={`${exp.modelId}-${exp.trainedAt}-${idx}`} className="hover:bg-stone-50">
                            <td className="py-2.5 px-4 text-stone-600 whitespace-nowrap">
                              {new Date(exp.trainedAt).toLocaleString()}
                            </td>
                            <td className="py-2.5 px-4 font-sans font-medium text-stone-900">
                              {exp.modelName}
                            </td>
                            <td className="py-2.5 px-4 text-right text-stone-700">
                              {exp.trainSamples}/{exp.testSamples}
                            </td>
                            <td className="py-2.5 px-4 text-right font-semibold text-stone-900">
                              {(exp.accuracy * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-4 text-right text-stone-800">
                              {(exp.macroF1 * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-4 text-right text-emerald-800 font-semibold">
                              {(exp.selectiveAccuracy * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-4 text-right text-stone-700">
                              {(exp.ece * 100).toFixed(1)}%
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* TAB 2: MANIFEST & QUALITY AUDIT */}
      {activeTab === 'manifest' && (
        <div className="space-y-5">
          {records.some((record) => record.source === 'synthetic_demo') && (
            <p className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs font-medium text-amber-950">
              SYNTHETIC demo data (separate demo training/evaluation) ·{' '}
              {records.filter((record) => record.source === 'synthetic_demo').length} generated
              records are shown for interface demonstration only.
            </p>
          )}
          {audit && (
            <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
              <div className="bg-white border border-stone-200 rounded-xl p-4">
                <p className="text-xs text-stone-500">Total Records</p>
                <p className="font-mono-num text-xl font-bold text-stone-900">
                  {audit.totalImages}
                </p>
              </div>
              <div className="bg-white border border-stone-200 rounded-xl p-4">
                <p className="text-xs text-stone-500">Species Covered</p>
                <p className="font-mono-num text-xl font-bold text-stone-900">
                  {Object.keys(audit.speciesCounts).length}
                </p>
              </div>
              <div className="bg-white border border-stone-200 rounded-xl p-4">
                <p className="text-xs text-stone-500">Unique Plant Groups</p>
                <p className="font-mono-num text-xl font-bold text-stone-900">
                  {audit.uniquePlantGroups}
                </p>
              </div>
              <div className="bg-white border border-stone-200 rounded-xl p-4">
                <p className="text-xs text-stone-500">Duplicate SHA-256</p>
                <p className="font-mono-num text-xl font-bold text-amber-800">
                  {audit.duplicateGroups.length}
                </p>
              </div>
              <div className="bg-white border border-stone-200 rounded-xl p-4">
                <p className="text-xs text-stone-500">Blurry / Dim Flagged</p>
                <p className="font-mono-num text-xl font-bold text-stone-900">
                  {audit.blurryImages.length} / {audit.dimImages.length}
                </p>
              </div>
            </div>
          )}

          <div className="bg-white border border-stone-200 rounded-2xl overflow-hidden">
            <div className="p-4 border-b border-stone-200 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-2">
                <Database className="w-4 h-4 text-emerald-800" />
                <h2 className="font-display text-sm font-bold text-stone-900">
                  Dataset Manifest (<code className="font-mono-num">data/manifest.json</code>)
                </h2>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => void handleLoadSyntheticDemo()}
                  disabled={isLoadingSyntheticDemo || isTraining}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-amber-300 text-xs font-medium text-amber-900 hover:bg-amber-50 cursor-pointer"
                >
                  Load synthetic demo data (demo only)
                </button>
                <button
                  type="button"
                  onClick={exportManifestCsv}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-stone-300 text-xs font-medium text-stone-700 hover:bg-stone-50 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export CSV</span>
                </button>
                <button
                  type="button"
                  onClick={() => onResetCalibration()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-stone-300 text-xs font-medium text-stone-700 hover:bg-stone-50 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Remove Synthetic Demo Data</span>
                </button>
              </div>
            </div>
            <div className="overflow-x-auto max-h-[420px]">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="sticky top-0 bg-stone-50 border-b border-stone-200 text-stone-600">
                  <tr>
                    <th className="py-2.5 px-3">Image</th>
                    <th className="py-2.5 px-3">ID &amp; Group</th>
                    <th className="py-2.5 px-3">Species &amp; Label</th>
                    <th className="py-2.5 px-3">Lighting &amp; Device</th>
                    <th className="py-2.5 px-3 text-right">Blur Var</th>
                    <th className="py-2.5 px-3">License</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-100">
                  {records.map((r) => (
                    <tr key={r.image_id} className="hover:bg-stone-50">
                      <td className="py-2 px-3">
                        <img
                          src={r.image_url}
                          alt={r.image_id}
                          referrerPolicy="no-referrer"
                          className="w-9 h-9 rounded object-cover border border-stone-200"
                        />
                      </td>
                      <td className="py-2 px-3 font-mono-num">
                        <p className="font-semibold text-stone-900">{r.image_id}</p>
                        <p className="text-[11px] text-stone-500">{r.plant_group_id}</p>
                      </td>
                      <td className="py-2 px-3">
                        <p className="font-medium text-stone-900">{r.plant_species}</p>
                        <p className="text-[11px] text-emerald-800">{r.label}</p>
                      </td>
                      <td className="py-2 px-3 text-stone-600">
                        <p>{r.lighting_group}</p>
                        <p className="text-[11px] text-stone-400">{r.capture_device}</p>
                      </td>
                      <td className="py-2 px-3 text-right font-mono-num">
                        {r.blur_variance !== undefined ? r.blur_variance.toFixed(1) : '—'}
                      </td>
                      <td className="py-2 px-3 text-stone-500 max-w-[180px] truncate">
                        {r.license}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: UPLOAD TRAINING DATA */}
      {activeTab === 'upload' && (
        <div className="space-y-5">
        <section className="bg-white border border-stone-200 rounded-2xl p-6 max-w-3xl space-y-4">
          <div>
            <h2 className="font-display text-lg font-bold text-stone-900">Bulk import real photos (local only)</h2>
            <p className="text-xs text-stone-600 mt-1">
              Files are saved on this computer under <code>data/real/</code>; they are not sent to a cloud service.
              Required filename: species_leafN_label_lighting_shotN.jpg, using normal|diseased|stress and
              bright|midday|dim|night. Raw files are never modified.
            </p>
          </div>
          <input
            type="file"
            multiple
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            onChange={(event) => setBulkFiles(Array.from(event.target.files ?? []))}
            className="text-xs text-stone-600"
          />
          <label className="flex items-start gap-2 text-xs text-stone-700">
            <input
              type="checkbox"
              checked={bulkConsent}
              onChange={(event) => setBulkConsent(event.target.checked)}
              className="mt-0.5 h-4 w-4"
            />
            <span>I own these photos or have permission to use them for this project.</span>
          </label>
          <button
            type="button"
            disabled={isBulkImporting || bulkFiles.length === 0 || !bulkConsent}
            onClick={() => void handleBulkImport()}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-800 text-white text-xs font-semibold disabled:opacity-60"
          >
            {isBulkImporting ? 'Importing locally...' : `Import ${bulkFiles.length || ''} photo(s)`}
          </button>
          {bulkImportMsg && <p role="status" className="text-xs text-stone-700">{bulkImportMsg}</p>}
        </section>
        </div>
      )}

      {/* TAB 4: ARCHITECTURE & PYTHON MOBILENETV2 */}
      {activeTab === 'architecture' && (
        <div className="space-y-6">
          <div className="bg-white border border-stone-200 rounded-2xl p-6 space-y-4">
            <h2 className="font-display text-lg font-bold text-stone-900">
              Legacy Browser Demo Architecture (not real-photo SRS model)
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-stone-700">
              <div className="p-4 rounded-xl bg-stone-50 space-y-1.5">
                <p className="font-semibold text-stone-900">Stage 0 · Non-Leaf &amp; Blur Gate</p>
                <p>
                  Evaluates 128×128 Laplacian sharpness, brightness, chlorophyll coverage, and
                  1000-class MobileNetV2 semantic labels to reject animals, humans, objects, and
                  unrecognizable frames before species prediction.
                </p>
              </div>
              <div className="p-4 rounded-xl bg-stone-50 space-y-1.5">
                <p className="font-semibold text-stone-900">Stage 1 · MobileNetV2 Plant ID</p>
                <p>
                  L2-normalized 1280-D MobileNetV2 embeddings feed a 15-species transfer head paired
                  with cosine-similarity out-of-distribution rejection (<strong>Unknown / Unsupported Plant</strong>).
                </p>
              </div>
              <div className="p-4 rounded-xl bg-stone-50 space-y-1.5">
                <p className="font-semibold text-stone-900">Stage 2 · Pathology Detector</p>
                <p>
                  Combines 1280-D MobileNetV2 embeddings with 20-D leaf lesion/chlorosis cues to
                  classify the legacy label set. This model is not used as the real-photo SRS evaluation.
                </p>
              </div>
            </div>
          </div>

          <div className="bg-white border border-stone-200 rounded-2xl p-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <FileCode2 className="w-5 h-5 text-emerald-800" />
                <div>
                  <h3 className="font-display text-base font-bold text-stone-900">
                    Offline real-photo pipeline (<code className="font-mono-num">ml/real_leaf_pipeline.py</code>)
                  </h3>
                  <p className="text-xs text-stone-500">
                    Build local manifests, quality logs, plant-level splits, and baseline/MobileNetV2 results.
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => downloadFile('real_leaf_pipeline.py', pythonScript)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-stone-300 text-xs font-semibold text-stone-800 hover:bg-stone-50 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download Script</span>
                </button>
                <button
                  type="button"
                  onClick={() => downloadFile('requirements.txt', pythonReqs)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-stone-300 text-xs font-semibold text-stone-800 hover:bg-stone-50 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>requirements.txt</span>
                </button>
              </div>
            </div>

            <pre className="rounded-xl bg-stone-950 text-stone-100 p-4 text-xs overflow-x-auto max-h-80 font-mono-num leading-relaxed">
              {pythonScript || 'Loading Python pipeline script...'}
            </pre>

            <div className="flex items-start gap-2 text-xs text-stone-600">
              <ShieldCheck className="w-4 h-4 text-emerald-700 shrink-0 mt-0.5" />
              <span>
                Run locally: <code>pip install -r ml/requirements.txt &amp;&amp; python ml/train_mobilenetv2.py</code>
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
