import {
  PATHOLOGY_CLASSES,
  type ClassMetrics,
  type LightingGroup,
} from '../types';

export interface PredictionEvalSample {
  trueLabel: string;
  probabilities: number[];
  lightingGroup: LightingGroup;
  abstained: boolean;
}

export function computeEvaluationMetrics(
  samples: PredictionEvalSample[],
  classLabels: readonly string[] = PATHOLOGY_CLASSES
): {
  accuracy: number;
  macroF1: number;
  ece: number;
  abstentionRate: number;
  selectiveAccuracy: number;
  confusionMatrix: number[][];
  perClass: ClassMetrics[];
  byLightingGroup: Array<{
    lightingGroup: LightingGroup;
    count: number;
    accuracy: number;
    abstainedCount: number;
  }>;
} {
  const nClasses = classLabels.length;
  const confusionMatrix: number[][] = Array.from({ length: nClasses }, () =>
    Array.from({ length: nClasses }, () => 0)
  );

  let correctAll = 0;
  let abstainedCount = 0;
  let selectiveTotal = 0;
  let selectiveCorrect = 0;

  const bins = Array.from({ length: 5 }, () => ({ count: 0, confSum: 0, accSum: 0 }));

  const lightingStats: Record<
    LightingGroup,
    { count: number; correct: number; abstainedCount: number }
  > = {
    daylight_outdoor: { count: 0, correct: 0, abstainedCount: 0 },
    warm_indoor: { count: 0, correct: 0, abstainedCount: 0 },
    dim_cluttered: { count: 0, correct: 0, abstainedCount: 0 },
    mixed: { count: 0, correct: 0, abstainedCount: 0 },
  };

  for (const s of samples) {
    const trueIdx = classLabels.indexOf(s.trueLabel);
    if (trueIdx === -1) continue;

    let predIdx = 0;
    let maxProb = -1;
    for (let i = 0; i < nClasses; i++) {
      const p = s.probabilities[i] ?? 0;
      if (p > maxProb) {
        maxProb = p;
        predIdx = i;
      }
    }

    confusionMatrix[trueIdx][predIdx] += 1;
    const isCorrect = predIdx === trueIdx;
    if (isCorrect) correctAll++;

    if (s.abstained) {
      abstainedCount++;
    } else {
      selectiveTotal++;
      if (isCorrect) selectiveCorrect++;
    }

    const binIdx = Math.min(4, Math.floor(Math.max(0, maxProb) * 5));
    bins[binIdx].count += 1;
    bins[binIdx].confSum += maxProb;
    bins[binIdx].accSum += isCorrect ? 1 : 0;

    if (s.lightingGroup in lightingStats) {
      lightingStats[s.lightingGroup].count += 1;
      if (isCorrect) lightingStats[s.lightingGroup].correct += 1;
      if (s.abstained) lightingStats[s.lightingGroup].abstainedCount += 1;
    }
  }

  const total = Math.max(1, samples.length);
  const accuracy = samples.length > 0 ? correctAll / samples.length : 0;
  const abstentionRate = samples.length > 0 ? abstainedCount / samples.length : 0;
  const selectiveAccuracy = selectiveTotal > 0 ? selectiveCorrect / selectiveTotal : 0;

  let ece = 0;
  for (const b of bins) {
    if (b.count > 0) {
      const avgConf = b.confSum / b.count;
      const avgAcc = b.accSum / b.count;
      ece += (b.count / total) * Math.abs(avgAcc - avgConf);
    }
  }

  const perClass: ClassMetrics[] = classLabels.map((label, c) => {
    const tp = confusionMatrix[c][c];
    let fn = 0;
    let fp = 0;
    for (let k = 0; k < nClasses; k++) {
      if (k !== c) {
        fn += confusionMatrix[c][k];
        fp += confusionMatrix[k][c];
      }
    }
    const support = tp + fn;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    return {
      label,
      support,
      precision,
      recall,
      f1Score,
    };
  });

  const activeClasses = perClass.filter((c) => c.support > 0);
  const macroF1 =
    activeClasses.length > 0
      ? activeClasses.reduce((acc, c) => acc + c.f1Score, 0) / activeClasses.length
      : 0;

  const byLightingGroup = (Object.keys(lightingStats) as LightingGroup[])
    .filter((lg) => lightingStats[lg].count > 0)
    .map((lg) => ({
      lightingGroup: lg,
      count: lightingStats[lg].count,
      accuracy: lightingStats[lg].correct / lightingStats[lg].count,
      abstainedCount: lightingStats[lg].abstainedCount,
    }));

  return {
    accuracy,
    macroF1,
    ece,
    abstentionRate,
    selectiveAccuracy,
    confusionMatrix,
    perClass,
    byLightingGroup,
  };
}
