import { Download, Eye, History, ScanLine, Trash2 } from 'lucide-react';
import { scansToCsv } from '../ml/lesionMap';
import type { AppPage, ScanPredictionResult } from '../types';

interface ScanHistoryPageProps {
  scans: ScanPredictionResult[];
  onSelectScan: (scan: ScanPredictionResult) => void;
  onDeleteScan: (id: string) => void;
  onNavigate: (page: AppPage) => void;
}

export function ScanHistoryPage({
  scans,
  onSelectScan,
  onDeleteScan,
  onNavigate,
}: ScanHistoryPageProps) {
  const handleExportCsv = () => {
    const csv = scansToCsv(scans);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `leafcare_scan_history_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-stone-900">
            Scan History
          </h1>
          <p className="text-sm text-stone-600 mt-1">
            Past automatic two-stage plant identifications and disease screenings stored locally.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {scans.length > 0 && (
            <button
              type="button"
              onClick={handleExportCsv}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-stone-300 bg-white text-stone-800 text-xs font-semibold hover:bg-stone-50 cursor-pointer whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export CSV</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => onNavigate('scanner')}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-emerald-800 text-white text-xs font-semibold hover:bg-emerald-900 cursor-pointer whitespace-nowrap shrink-0"
          >
            <ScanLine className="w-3.5 h-3.5" />
            <span>New Leaf Scan</span>
          </button>
        </div>
      </div>

      {scans.length === 0 ? (
        <div className="bg-white border border-stone-200 rounded-2xl p-10 text-center space-y-4">
          <div className="w-12 h-12 rounded-xl bg-stone-100 text-stone-600 flex items-center justify-center mx-auto">
            <History className="w-6 h-6" />
          </div>
          <div className="space-y-1 max-w-md mx-auto">
            <h2 className="font-display text-lg font-bold text-stone-900">No Saved Scans Yet</h2>
            <p className="text-sm text-stone-600">
              Upload or capture a leaf in the Leaf Scanner to inspect automatic plant
              plant matching, visual screening outputs, and quality warnings here.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('scanner')}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-800 text-white text-sm font-semibold hover:bg-emerald-900 cursor-pointer"
          >
            <ScanLine className="w-4 h-4" />
            <span>Scan First Leaf</span>
          </button>
        </div>
      ) : (
        <div className="bg-white border border-stone-200 rounded-2xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-stone-200 bg-stone-50 text-xs font-semibold text-stone-600">
                  <th className="py-3 px-4">Specimen</th>
                  <th className="py-3 px-4">Stage 1 · Plant ID</th>
                  <th className="py-3 px-4">Stage 2 · Health / Disease</th>
                  <th className="py-3 px-4 text-right">Plant / Disease Conf.</th>
                  <th className="py-3 px-4">Date</th>
                  <th className="py-3 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-100 text-xs">
                {scans.map((scan) => {
                  const statusColor = scan.isUnknownOrNonLeaf || scan.healthStatus === 'Uncertain / Not Applicable'
                    ? 'text-amber-800 font-medium'
                    : scan.healthStatus === 'Healthy'
                    ? 'text-emerald-800 font-medium'
                    : 'text-red-700 font-medium';

                  return (
                    <tr key={scan.id} className="hover:bg-stone-50/70 transition-colors">
                      <td className="py-3 px-4">
                        <div className="flex items-center gap-3">
                          <img
                            src={scan.imageDataUrl}
                            alt={scan.imageName}
                            referrerPolicy="no-referrer"
                            className="w-11 h-11 rounded-lg object-cover border border-stone-200 shrink-0"
                          />
                          <div className="min-w-0">
                            <p className="font-medium text-stone-900 truncate max-w-[140px]">
                              {scan.imageName}
                            </p>
                            <p className="text-[11px] text-stone-500 font-mono-num">{scan.id}</p>
                            {scan.modelDataSource === 'synthetic_demo' && (
                              <span className="inline-flex mt-1 rounded-full bg-amber-100 px-2 py-0.5 text-[9px] font-bold text-amber-900">
                                SYNTHETIC
                              </span>
                            )}
                          </div>
                        </div>
                      </td>
                      <td className="py-3 px-4 font-semibold text-stone-900">
                        {scan.identifiedPlantName}
                      </td>
                      <td className="py-3 px-4">
                        <p className={statusColor}>
                          {scan.healthStatus}
                          {!scan.isUnknownOrNonLeaf ? ` · ${scan.predictedClass}` : ''}
                        </p>
                      </td>
                      <td className="py-3 px-4 text-right font-mono-num font-semibold text-stone-900">
                        {scan.isUnknownOrNonLeaf
                          ? 'Rejected'
                          : `${(scan.plantConfidence * 100).toFixed(0)}% / ${(
                              scan.diseaseConfidence * 100
                            ).toFixed(0)}%`}
                      </td>
                      <td className="py-3 px-4 text-stone-500 font-mono-num whitespace-nowrap">
                        {new Date(scan.timestamp).toLocaleDateString()}
                      </td>
                      <td className="py-3 px-4 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => onSelectScan(scan)}
                            aria-label={`View scan report ${scan.id}`}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-stone-200 text-stone-700 hover:bg-stone-100 cursor-pointer"
                          >
                            <Eye className="w-3.5 h-3.5" />
                            <span>View</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => onDeleteScan(scan.id)}
                            aria-label={`Delete scan ${scan.id}`}
                            className="p-1.5 rounded-lg border border-stone-200 text-stone-500 hover:text-red-700 hover:border-red-200 cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
