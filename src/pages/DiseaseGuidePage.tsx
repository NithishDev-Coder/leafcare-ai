import { useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import { INDIAN_PLANTS } from '../data/indianPlants';
import { PATHOLOGY_CLASSES, type PathologyClass } from '../types';

export function DiseaseGuidePage() {
  const [search, setSearch] = useState('');
  const [selectedClass, setSelectedClass] = useState<'All' | PathologyClass>('All');

  const entries = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = INDIAN_PLANTS.flatMap((plant) =>
      plant.diseases
        .filter((d) => d.pathologyClass !== 'Healthy')
        .map((d) => ({
          plantName: plant.name,
          botanicalName: plant.botanicalName,
          disease: d,
        }))
    );

    return list.filter((item) => {
      const matchClass =
        selectedClass === 'All' || item.disease.pathologyClass === selectedClass;
      const matchSearch =
        !q ||
        item.plantName.toLowerCase().includes(q) ||
        item.disease.diseaseName.toLowerCase().includes(q) ||
        item.disease.pathogenOrCause.toLowerCase().includes(q) ||
        item.disease.symptoms.some((s) => s.toLowerCase().includes(q));
      return matchClass && matchSearch;
    });
  }, [search, selectedClass]);

  const filterClasses = PATHOLOGY_CLASSES.filter((c) => c !== 'Healthy');

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-stone-900">
            Indian Plant Disease Guide
          </h1>
          <p className="text-sm text-stone-600 mt-1">
            General educational reference material for Indian orchards and home gardens. It is not
            linked to a photo prediction and does not establish a diagnosis or cause.
          </p>
        </div>
        <div className="text-xs text-stone-500 font-mono-num">
          {entries.length} disease profiles
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-col lg:flex-row gap-3 items-stretch lg:items-center justify-between">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-stone-200/70 rounded-xl w-fit">
          <button
            type="button"
            onClick={() => setSelectedClass('All')}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              selectedClass === 'All'
                ? 'bg-white text-stone-900 shadow-sm'
                : 'text-stone-600 hover:text-stone-900'
            }`}
          >
            All Categories
          </button>
          {filterClasses.map((cls) => (
            <button
              key={cls}
              type="button"
              onClick={() => setSelectedClass(cls)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                selectedClass === cls
                  ? 'bg-white text-stone-900 shadow-sm'
                  : 'text-stone-600 hover:text-stone-900'
              }`}
            >
              {cls}
            </button>
          ))}
        </div>

        <div className="relative w-full lg:w-72">
          <Search className="w-4 h-4 text-stone-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="search"
            aria-label="Search disease symptoms or plants"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search blight, mildew, mango..."
            className="w-full pl-9 pr-3 py-2 rounded-xl border border-stone-300 bg-white text-sm text-stone-900 focus:outline-none focus:ring-2 focus:ring-emerald-700"
          />
        </div>
      </div>

      {/* Disease Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {entries.map(({ plantName, botanicalName, disease }) => (
          <article
            key={disease.id}
            className="bg-white border border-stone-200 rounded-2xl p-6 space-y-4"
          >
            <div className="border-b border-stone-100 pb-3 space-y-1">
              <div className="flex items-center justify-between gap-2 text-xs text-stone-500">
                <span>
                  {plantName} ({botanicalName})
                </span>
                <span>
                  {disease.pathologyClass} · Severity: {disease.severity}
                </span>
              </div>
              <h2 className="font-display text-lg font-bold text-stone-900">
                {disease.diseaseName}
              </h2>
              <p className="text-xs text-stone-500">Cause: {disease.pathogenOrCause}</p>
            </div>

            <div className="space-y-3 text-xs text-stone-700 leading-relaxed">
              <div>
                <p className="font-semibold text-stone-900 mb-1">Visible Symptoms</p>
                <ul className="list-disc pl-4 space-y-0.5">
                  {disease.symptoms.map((s, i) => (
                    <li key={i}>{s}</li>
                  ))}
                </ul>
              </div>

              <div>
                <p className="font-semibold text-stone-900 mb-1">Possible Causes</p>
                <ul className="list-disc pl-4 space-y-0.5">
                  {disease.possibleCauses.map((c, i) => (
                    <li key={i}>{c}</li>
                  ))}
                </ul>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                <div className="p-3 rounded-lg bg-emerald-50/70">
                  <p className="font-semibold text-emerald-950 mb-1">Indian Organic Remedy</p>
                  <p>{disease.indianTreatments.organic.join(' ')}</p>
                </div>
                <div className="p-3 rounded-lg bg-stone-50">
                  <p className="font-semibold text-stone-900 mb-1">Prevention &amp; Control</p>
                  <p>{disease.indianTreatments.prevention.join(' ')}</p>
                </div>
              </div>
            </div>
          </article>
        ))}
      </div>

      {entries.length === 0 && (
        <div className="bg-white border border-stone-200 rounded-xl p-8 text-center text-sm text-stone-600">
          No disease guides matched your filter.
        </div>
      )}
    </div>
  );
}
