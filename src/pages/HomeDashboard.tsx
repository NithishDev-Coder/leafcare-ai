import { ArrowRight, BookOpen, Cpu, History, Leaf, ScanLine, ShieldCheck } from 'lucide-react';
import { INDIAN_PLANTS } from '../data/indianPlants';
import type { AppPage, DatasetAuditReport, EvaluationSummary, ScanPredictionResult } from '../types';

interface HomeDashboardProps {
  onNavigate: (page: AppPage) => void;
  audit: DatasetAuditReport | null;
  stage1Evaluation: EvaluationSummary | null;
  stage2Evaluation: EvaluationSummary | null;
  isWarmingUp: boolean;
  scans: ScanPredictionResult[];
}

export function HomeDashboard({
  onNavigate,
  audit,
  stage1Evaluation,
  stage2Evaluation,
  isWarmingUp,
  scans,
}: HomeDashboardProps) {
  return (
    <div className="space-y-8">
      {/* Hero Section */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch bg-white border border-stone-200 rounded-2xl overflow-hidden">
        <div className="lg:col-span-7 p-6 sm:p-8 lg:p-10 flex flex-col justify-between gap-6">
          <div className="space-y-4">
            <p className="text-xs font-medium tracking-wide text-emerald-800">
              Educational visual screening demo
            </p>
            <h1 className="font-display text-3xl sm:text-4xl font-bold text-stone-900 tracking-tight text-balance">
              Leaf image pattern screening
            </h1>
            <p className="text-stone-600 text-base leading-relaxed max-w-2xl">
              Upload a leaf photograph to see a local visual-pattern score and image-quality
              warnings. A single photo cannot confirm disease or its cause.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => onNavigate('scanner')}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-800 text-white text-sm font-semibold hover:bg-emerald-900 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <ScanLine className="w-4 h-4" />
              <span>Scan Leaf Image</span>
            </button>
            <button
              type="button"
              onClick={() => onNavigate('training')}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-stone-100 text-stone-800 text-sm font-semibold hover:bg-stone-200 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <Cpu className="w-4 h-4" />
              <span>{stage1Evaluation ? 'View ML Evaluation' : 'Open Training Lab'}</span>
            </button>
          </div>
        </div>

        <div className="lg:col-span-5 relative min-h-[240px] lg:min-h-full bg-emerald-950">
          <img
            src="/src/assets/images/hero_indian_botanical_1796133759548.jpg"
            alt="Sunlit Indian mango, curry leaf, and hibiscus foliage inside a botanical greenhouse"
            referrerPolicy="no-referrer"
            className="w-full h-full object-cover"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-black/75 via-black/25 to-transparent flex items-end p-6">
            <div className="text-white space-y-1">
              <p className="text-xs text-emerald-200 font-medium">
                Stage 0 Gate · Stage 1 Species ID · Stage 2 Pathology
              </p>
              <p className="text-sm font-medium leading-snug">
                224×224 MobileNetV2 embeddings with non-leaf rejection and out-of-distribution
                safeguards.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* 4-Column Real Metrics Strip (no fabricated scores) */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-white border border-stone-200 rounded-xl p-5 space-y-1.5">
          <p className="text-xs font-medium text-stone-500">Supported Indian Plants</p>
          <p className="font-display text-2xl font-bold text-stone-900 font-mono-num">
            {INDIAN_PLANTS.length}
          </p>
          <p className="text-xs text-stone-600">
            Mango, Guava, Rose, Tomato, Curry Leaves &amp; 10 more
          </p>
        </div>

        <div className="bg-white border border-stone-200 rounded-xl p-5 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <p className="text-xs font-medium text-stone-500">Stage 1 · Plant ID Eval</p>
            {stage1Evaluation?.dataSource === 'synthetic_demo' && (
              <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[9px] font-bold text-amber-900">
                SYNTHETIC
              </span>
            )}
          </div>
          <p className="font-display text-2xl font-bold text-stone-900 font-mono-num">
            {stage1Evaluation
              ? `${(stage1Evaluation.accuracy * 100).toFixed(1)}%`
              : isWarmingUp
              ? 'Training...'
              : 'Pending'}
          </p>
          <p className="text-xs text-stone-600">
            {stage1Evaluation
          ? `Legacy model score; not a result from the real-photo research pipeline.`
          : 'No real-photo evaluation has been run'}
          </p>
        </div>

        <div className="bg-white border border-stone-200 rounded-xl p-5 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <p className="text-xs font-medium text-stone-500">Stage 2 · Disease Eval</p>
            {stage2Evaluation?.dataSource === 'synthetic_demo' && (
              <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[9px] font-bold text-amber-900">
                SYNTHETIC
              </span>
            )}
          </div>
          <p className="font-display text-2xl font-bold text-stone-900 font-mono-num">
            {stage2Evaluation
              ? `${(stage2Evaluation.accuracy * 100).toFixed(1)}%`
              : isWarmingUp
              ? 'Training...'
              : 'Pending'}
          </p>
          <p className="text-xs text-stone-600">
            {stage2Evaluation
              ? 'Legacy model score; not a diagnosis or real-photo research result.'
              : 'No real-photo evaluation has been run'}
          </p>
        </div>

        <div className="bg-white border border-stone-200 rounded-xl p-5 space-y-1.5">
          <p className="text-xs font-medium text-stone-500">Saved Scan History</p>
          <p className="font-display text-2xl font-bold text-stone-900 font-mono-num">
            {scans.length}
          </p>
          <p className="text-xs text-stone-600">
            {audit
              ? `${audit.totalImages} manifest records across ${audit.uniquePlantGroups} plant groups`
              : 'Stored locally via Express backend'}
          </p>
        </div>
      </section>

      {/* Workflow Overview & Quick Actions */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="bg-white border border-stone-200 rounded-xl p-6 flex flex-col justify-between gap-4">
          <div className="space-y-2">
            <div className="w-10 h-10 rounded-lg bg-emerald-50 text-emerald-800 flex items-center justify-center">
              <Leaf className="w-5 h-5" />
            </div>
            <h2 className="font-display text-lg font-semibold text-stone-900">
              01. Indian Plant Library
            </h2>
            <p className="text-sm text-stone-600 leading-relaxed">
              Explore general plant reference material. It is not personalized diagnosis or treatment advice.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('plants')}
            className="inline-flex items-center gap-1.5 text-sm font-semibold text-emerald-800 hover:text-emerald-950 cursor-pointer w-fit"
          >
            <span>Browse 15 Plants</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>

        <div className="bg-white border border-stone-200 rounded-xl p-6 flex flex-col justify-between gap-4">
          <div className="space-y-2">
            <div className="w-10 h-10 rounded-lg bg-emerald-50 text-emerald-800 flex items-center justify-center">
              <BookOpen className="w-5 h-5" />
            </div>
            <h2 className="font-display text-lg font-semibold text-stone-900">
              02. Plant Condition Reference
            </h2>
            <p className="text-sm text-stone-600 leading-relaxed">
              General educational entries are not linked to model predictions and do not establish a cause.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('diseases')}
            className="inline-flex items-center gap-1.5 text-sm font-semibold text-emerald-800 hover:text-emerald-950 cursor-pointer w-fit"
          >
            <span>Open Disease Guide</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>

        <div className="bg-white border border-stone-200 rounded-xl p-6 flex flex-col justify-between gap-4">
          <div className="space-y-2">
            <div className="w-10 h-10 rounded-lg bg-emerald-50 text-emerald-800 flex items-center justify-center">
              <History className="w-5 h-5" />
            </div>
            <h2 className="font-display text-lg font-semibold text-stone-900">
              03. Scan History &amp; Audit
            </h2>
            <p className="text-sm text-stone-600 leading-relaxed">
              Review past educational screening outputs and local model evaluation evidence.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('history')}
            className="inline-flex items-center gap-1.5 text-sm font-semibold text-emerald-800 hover:text-emerald-950 cursor-pointer w-fit"
          >
            <span>View Scan History</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </section>

      {/* Preliminary Screening & Honest Dataset Scope Notice */}
      <section className="bg-amber-50/70 border border-amber-200 rounded-xl p-5 flex items-start gap-3">
        <ShieldCheck className="w-5 h-5 text-amber-800 shrink-0 mt-0.5" />
        <div className="text-sm text-stone-700 space-y-1">
          <p className="font-semibold text-stone-900">
            Preliminary Screening &amp; Model Scope Notice
          </p>
          <p>
            Synthetic demo metrics are visibly tagged and kept separate from real-photo reports.
            The real-photo pipeline is the only evidence for real-photo results. This app is not an
            agricultural diagnosis; consult a qualified plant-health professional for concerns.
          </p>
        </div>
      </section>
    </div>
  );
}
