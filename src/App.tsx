import { useCallback, useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Cpu,
  History,
  LayoutDashboard,
  Leaf,
  Menu,
  ScanLine,
  Stethoscope,
  X,
} from 'lucide-react';
import {
  loadTwoStageModelBundleFromServer,
  saveTwoStageModelBundleToServer,
  trainAndEvaluateTwoStageModels,
  type TwoStageModelBundle,
} from './ml/tfModels';
import { AnalysisResultsPage } from './pages/AnalysisResultsPage';
import { DiseaseGuidePage } from './pages/DiseaseGuidePage';
import { HomeDashboard } from './pages/HomeDashboard';
import { LeafScannerPage } from './pages/LeafScannerPage';
import { PlantLibraryPage } from './pages/PlantLibraryPage';
import { ScanHistoryPage } from './pages/ScanHistoryPage';
import { TrainingAndAboutPage } from './pages/TrainingAndAboutPage';
import type {
  AppPage,
  DatasetAuditReport,
  DatasetManifestRecord,
  EvaluationSummary,
  LightingGroup,
  ScanPredictionResult,
} from './types';

const NAV_ITEMS: Array<{ id: AppPage; label: string; icon: typeof LayoutDashboard }> = [
  { id: 'dashboard', label: 'Home Dashboard', icon: LayoutDashboard },
  { id: 'scanner', label: 'Leaf Scanner', icon: ScanLine },
  { id: 'results', label: 'Analysis Results', icon: Stethoscope },
  { id: 'plants', label: 'Plant Library', icon: Leaf },
  { id: 'diseases', label: 'Disease Guide', icon: BookOpen },
  { id: 'history', label: 'Scan History', icon: History },
  { id: 'training', label: 'Training & About', icon: Cpu },
];

export default function App() {
  const [activePage, setActivePage] = useState<AppPage>('dashboard');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  // Dataset & Audit State
  const [manifestRecords, setManifestRecords] = useState<DatasetManifestRecord[]>([]);
  const [manifestHash, setManifestHash] = useState<string>('');
  const [auditReport, setAuditReport] = useState<DatasetAuditReport | null>(null);
  const [experiments, setExperiments] = useState<EvaluationSummary[]>([]);
  const [syntheticRuns, setSyntheticRuns] = useState<EvaluationSummary[]>([]);

  // Real Two-Stage MobileNetV2 Model Bundle (Stage 1: 15 Plants, Stage 2: 5 Pathology Classes)
  const [modelBundle, setModelBundle] = useState<TwoStageModelBundle | null>(null);
  const [holdoutLighting, setHoldoutLighting] = useState<LightingGroup | 'none'>('none');
  const [abstentionThreshold, setAbstentionThreshold] = useState<number>(0.45);
  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [trainingLogs, setTrainingLogs] = useState<string[]>([]);

  const inFlightTrainingRef = useRef<Promise<TwoStageModelBundle | null> | null>(null);
  const autoInitializedRef = useRef<boolean>(false);
  const forceTrainingRef = useRef<boolean>(false);

  // Scan History & Active Result
  const [scans, setScans] = useState<ScanPredictionResult[]>([]);
  const [activeResult, setActiveResult] = useState<ScanPredictionResult | null>(null);

  const fetchManifest = useCallback(async () => {
    try {
      const resp = await fetch('/api/dataset/manifest');
      if (resp.ok) {
        const data = await resp.json();
        setManifestRecords(data.records || []);
        setAuditReport(data.audit || null);
        setManifestHash(data.manifestHash || '');
      }
    } catch (err) {
      console.error('Failed to fetch dataset manifest:', err);
    }
  }, []);

  const fetchScans = useCallback(async () => {
    try {
      const resp = await fetch('/api/scans');
      if (resp.ok) {
        const data = await resp.json();
        setScans(data.scans || []);
      }
    } catch (err) {
      console.error('Failed to fetch scan history:', err);
    }
  }, []);

  const fetchExperiments = useCallback(async () => {
    try {
      const resp = await fetch('/api/experiments');
      if (resp.ok) {
        const data = await resp.json();
        setExperiments(data.experiments || []);
      }
    } catch (err) {
      console.error('Failed to fetch experiment history:', err);
    }
  }, []);

  const fetchSyntheticRuns = useCallback(async () => {
    try {
      const resp = await fetch('/api/results/synthetic');
      if (resp.ok) {
        const data = await resp.json();
        setSyntheticRuns(
          Array.isArray(data.experiments)
            ? data.experiments.filter(
                (experiment: EvaluationSummary) => experiment.dataSource === 'synthetic_demo'
              )
            : []
        );
      }
    } catch (err) {
      console.error('Failed to fetch synthetic demo results:', err);
    }
  }, []);

  useEffect(() => {
    fetchManifest();
    fetchScans();
    fetchExperiments();
    fetchSyntheticRuns();
  }, [fetchManifest, fetchScans, fetchExperiments, fetchSyntheticRuns]);

  const handleTrainModels = useCallback(async (): Promise<TwoStageModelBundle | null> => {
    if (inFlightTrainingRef.current) {
      return inFlightTrainingRef.current;
    }
    const syntheticRecords = manifestRecords.filter(
      (record) => record.source === 'synthetic_demo'
    );
    if (syntheticRecords.length === 0) {
      setTrainingLogs([
        'Training is disabled until the synthetic demo is loaded explicitly. Real photos are test-only and are never used for browser training.',
      ]);
      return null;
    }

    const task = (async () => {
      setIsTraining(true);
      setTrainingLogs(['SYNTHETIC DEMO · Initializing Two-Stage MobileNetV2 Transfer Pipeline...']);

      try {
        const result = await trainAndEvaluateTwoStageModels(syntheticRecords, {
          dataSource: 'synthetic_demo',
          holdoutLightingGroup: holdoutLighting,
          abstentionThreshold,
          stage1Epochs: 42,
          stage2Epochs: 30,
          onLog: (msg) => setTrainingLogs((prev) => [...prev, msg]),
          onEpoch: (modelId, epoch, total, loss, acc) => {
            if (epoch === 1 || epoch === total || epoch % 8 === 0) {
              setTrainingLogs((prev) => [
                ...prev,
                `[${modelId}] Epoch ${epoch}/${total} — loss=${loss.toFixed(4)} acc=${(acc * 100).toFixed(1)}%`,
              ]);
            }
          },
        });

        setModelBundle(result);

        await Promise.all([
          saveTwoStageModelBundleToServer(
            result,
            manifestHash,
            holdoutLighting,
            abstentionThreshold
          ),
          fetch('/api/results/synthetic', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              dataSource: 'synthetic_demo',
              stage1: result.stage1Eval,
              stage2: result.stage2Eval,
            }),
          })
            .then(async (response) => {
              if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                throw new Error(body.error || 'Could not save synthetic demo evaluation results.');
              }
              const data = await response.json();
              if (Array.isArray(data.experiments)) {
                setSyntheticRuns(
                  data.experiments.filter(
                    (experiment: EvaluationSummary) =>
                      experiment.dataSource === 'synthetic_demo'
                  )
                );
              }
            }),
        ]);

        return result;
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Training failed.';
        setTrainingLogs((prev) => [...prev, `ERROR: ${msg}`]);
        return null;
      } finally {
        setIsTraining(false);
        inFlightTrainingRef.current = null;
      }
    })();

    inFlightTrainingRef.current = task;
    return task;
  }, [manifestRecords, manifestHash, holdoutLighting, abstentionThreshold]);

  // Restore persisted model bundle or automatically train MobileNetV2 transfer heads once manifest loads
  useEffect(() => {
    if (
      manifestRecords.some((record) => record.source === 'synthetic_demo') &&
      manifestHash &&
      !autoInitializedRef.current &&
      !modelBundle
    ) {
      autoInitializedRef.current = true;
      const forceTraining = forceTrainingRef.current;
      forceTrainingRef.current = false;
      void (async () => {
        setIsTraining(true);
        if (!forceTraining) {
          setTrainingLogs(['Checking persisted Two-Stage MobileNetV2 weights...']);
          const restored = await loadTwoStageModelBundleFromServer(
            manifestHash,
            holdoutLighting,
            abstentionThreshold
          );
          if (restored) {
            setModelBundle(restored);
            setTrainingLogs([
              'Loaded persisted SYNTHETIC Two-Stage MobileNetV2 transfer weights + evaluation summary.',
              `Stage 1 Species Acc: ${(restored.stage1Eval.accuracy * 100).toFixed(1)}% · Stage 2 Disease Acc: ${(restored.stage2Eval.accuracy * 100).toFixed(1)}%`,
            ]);
            setIsTraining(false);
            return;
          }
        }
        setIsTraining(false);
        await handleTrainModels();
      })();
    }
  }, [manifestRecords, manifestHash, holdoutLighting, abstentionThreshold, modelBundle, handleTrainModels]);

  const handleResetCalibration = async () => {
    try {
      const resp = await fetch('/api/dataset/reset-calibration', { method: 'POST' });
      if (resp.ok) {
        const data = await resp.json();
        setManifestRecords(data.records || []);
        setAuditReport(data.audit || null);
        setManifestHash(data.manifestHash || '');
      }
    } catch (err) {
      console.error('Failed to reset calibration dataset:', err);
    }
  };

  const handleLoadSyntheticDemo = async () => {
    const resp = await fetch('/api/dataset/synthetic-demo', { method: 'POST' });
    if (!resp.ok) {
      throw new Error(`Could not load synthetic demo data (HTTP ${resp.status}).`);
    }
    const data = await resp.json();
    if (!Array.isArray(data.records)) {
      throw new Error('Synthetic demo endpoint returned an invalid manifest.');
    }
    const syntheticCount = data.records.filter(
      (record: DatasetManifestRecord) => record.source === 'synthetic_demo'
    ).length;
    if (syntheticCount < 15) {
      throw new Error(`Synthetic demo dataset is incomplete (${syntheticCount} records found).`);
    }
    setManifestRecords(data.records);
    setAuditReport(data.audit || null);
    setManifestHash(data.manifestHash || '');
    setModelBundle(null);
    autoInitializedRef.current = false;
    forceTrainingRef.current = true;
    setTrainingLogs([
      `Loaded ${syntheticCount} SYNTHETIC demo records. Auto-training the legacy browser model; real photos remain excluded.`,
    ]);
  };

  const handleScanComplete = async (result: ScanPredictionResult, saveToHistory: boolean) => {
    setActiveResult(result);
    setActivePage('results');

    if (saveToHistory) {
      try {
        const resp = await fetch('/api/scans', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...result, savedToHistory: true }),
        });
        if (resp.ok) {
          setScans((prev) => [result, ...prev]);
        }
      } catch (err) {
        console.error('Failed to save scan history:', err);
      }
    }
  };

  const handleDeleteScan = async (id: string) => {
    try {
      const resp = await fetch(`/api/scans/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (resp.ok) {
        const data = await resp.json();
        setScans(data.scans || []);
      }
    } catch (err) {
      console.error('Failed to delete scan:', err);
    }
  };

  const navigate = (page: AppPage) => {
    setActivePage(page);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const activeNavTitle = NAV_ITEMS.find((i) => i.id === activePage)?.label ?? 'Dashboard';

  return (
    <div className="min-h-screen flex bg-[#F6F8F5] text-stone-900">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-64 lg:fixed lg:inset-y-0 bg-white border-r border-stone-200 z-30">
        <div className="h-16 px-6 flex items-center gap-2.5 border-b border-stone-200">
          <div className="w-8 h-8 rounded-lg bg-emerald-800 text-white flex items-center justify-center shrink-0">
            <Leaf className="w-4 h-4" />
          </div>
          <span className="font-display text-lg font-bold tracking-tight text-stone-900 whitespace-nowrap">
            LeafCare AI
          </span>
        </div>

        <nav aria-label="Primary sidebar navigation" className="flex-1 p-4 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => navigate(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                  isActive
                    ? 'bg-emerald-50 text-emerald-900 font-semibold'
                    : 'text-stone-600 hover:bg-stone-100 hover:text-stone-900'
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-emerald-800' : 'text-stone-500'}`} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-stone-200 text-[11px] text-stone-500 space-y-1">
          <p className="font-medium text-stone-700">Auto Two-Stage MobileNetV2</p>
          <p className="font-mono-num">
            {modelBundle
              ? `ID: ${(modelBundle.stage1Eval.accuracy * 100).toFixed(0)}% · Disease: ${(modelBundle.stage2Eval.accuracy * 100).toFixed(0)}%`
              : isTraining
              ? 'Warming up MobileNetV2...'
              : 'Initializing model...'}
          </p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/40"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative w-64 max-w-[80vw] bg-white h-full flex flex-col border-r border-stone-200 z-10">
            <div className="h-16 px-5 flex items-center justify-between border-b border-stone-200">
              <span className="font-display text-lg font-bold text-stone-900">LeafCare AI</span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileMenuOpen(false)}
                className="p-1.5 rounded-lg text-stone-600 hover:bg-stone-100 cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav aria-label="Mobile navigation" className="p-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activePage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => navigate(item.id)}
                    className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium cursor-pointer ${
                      isActive
                        ? 'bg-emerald-50 text-emerald-900 font-semibold'
                        : 'text-stone-600 hover:bg-stone-100'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        <header className="h-16 bg-white/90 backdrop-blur border-b border-stone-200 sticky top-0 z-20 px-4 sm:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 rounded-lg border border-stone-200 text-stone-700 hover:bg-stone-50 cursor-pointer"
            >
              <Menu className="w-4 h-4" />
            </button>
            <span className="text-sm font-medium text-stone-500 truncate">
              LeafCare AI <span className="mx-1.5 text-stone-300">/</span>{' '}
              <span className="text-stone-900 font-semibold">{activeNavTitle}</span>
            </span>
          </div>

          <button
            type="button"
            onClick={() => navigate('scanner')}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-emerald-800 text-white text-xs font-semibold hover:bg-emerald-900 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <ScanLine className="w-3.5 h-3.5" />
            <span>Scan Leaf</span>
          </button>
        </header>

        <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-8 py-7">
          {activePage === 'dashboard' && (
            <HomeDashboard
              onNavigate={navigate}
              audit={auditReport}
              stage1Evaluation={modelBundle?.stage1Eval ?? null}
              stage2Evaluation={modelBundle?.stage2Eval ?? null}
              isWarmingUp={isTraining}
              scans={scans}
            />
          )}

          {activePage === 'scanner' && (
            <LeafScannerPage
              modelBundle={modelBundle}
              abstentionThreshold={abstentionThreshold}
              isTrainingModels={isTraining}
              onEnsureModelReady={handleTrainModels}
              onScanComplete={handleScanComplete}
            />
          )}

          {activePage === 'results' && (
            <AnalysisResultsPage result={activeResult} onNavigate={navigate} />
          )}

          {activePage === 'plants' && <PlantLibraryPage onNavigate={navigate} />}

          {activePage === 'diseases' && <DiseaseGuidePage />}

          {activePage === 'history' && (
            <ScanHistoryPage
              scans={scans}
              onSelectScan={(scan) => {
                setActiveResult(scan);
                navigate('results');
              }}
              onDeleteScan={handleDeleteScan}
              onNavigate={navigate}
            />
          )}

          {activePage === 'training' && (
            <TrainingAndAboutPage
              records={manifestRecords}
              audit={auditReport}
              stage1Eval={modelBundle?.stage1Eval ?? null}
              stage2Eval={modelBundle?.stage2Eval ?? null}
              experiments={experiments}
              syntheticRuns={syntheticRuns}
              holdoutLighting={holdoutLighting}
              setHoldoutLighting={setHoldoutLighting}
              abstentionThreshold={abstentionThreshold}
              setAbstentionThreshold={setAbstentionThreshold}
              isTraining={isTraining}
              trainingLogs={trainingLogs}
              onTrainModels={handleTrainModels}
              onResetCalibration={handleResetCalibration}
              onLoadSyntheticDemo={handleLoadSyntheticDemo}
            />
          )}
        </main>
      </div>
    </div>
  );
}
