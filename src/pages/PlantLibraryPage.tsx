import { useMemo, useState } from 'react';
import { MapPin, Search, Sun, X } from 'lucide-react';
import { INDIAN_PLANTS } from '../data/indianPlants';
import type { AppPage, IndianPlantInfo, PlantCategoryGroup } from '../types';

interface PlantLibraryPageProps {
  onNavigate: (page: AppPage) => void;
}

const CATEGORIES: Array<'All' | PlantCategoryGroup> = [
  'All',
  'Fruit & Orchard',
  'Vegetable & Spice',
  'Ornamental & Medicinal',
];

export function PlantLibraryPage({ onNavigate }: PlantLibraryPageProps) {
  const [search, setSearch] = useState('');
  const [category, setCategory] = useState<'All' | PlantCategoryGroup>('All');
  const [selectedPlant, setSelectedPlant] = useState<IndianPlantInfo | null>(null);

  const filteredPlants = useMemo(() => {
    const q = search.trim().toLowerCase();
    return INDIAN_PLANTS.filter((plant) => {
      const matchesCat = category === 'All' || plant.category === category;
      const matchesQuery =
        !q ||
        plant.name.toLowerCase().includes(q) ||
        plant.botanicalName.toLowerCase().includes(q) ||
        plant.hindiOrLocalName.toLowerCase().includes(q) ||
        plant.regionsInIndia.toLowerCase().includes(q);
      return matchesCat && matchesQuery;
    });
  }, [search, category]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-stone-900">
            Indian Plant Library
          </h1>
          <p className="text-sm text-stone-600 mt-1">
            All {INDIAN_PLANTS.length} supported Indian orchard, vegetable, spice, and medicinal
            plant species with regional disease profiles.
          </p>
        </div>
        <div className="text-xs text-stone-500 font-mono-num">
          Showing {filteredPlants.length} of {INDIAN_PLANTS.length} plants
        </div>
      </div>

      {/* Filter & Search Bar */}
      <div className="flex flex-col md:flex-row gap-3 items-stretch md:items-center justify-between">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-stone-200/70 rounded-xl w-fit">
          {CATEGORIES.map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setCategory(cat)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                category === cat
                  ? 'bg-white text-stone-900 shadow-sm'
                  : 'text-stone-600 hover:text-stone-900'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>

        <div className="relative w-full md:w-72">
          <Search className="w-4 h-4 text-stone-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="search"
            aria-label="Search Indian plants"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search Mango, Amla, Tulsi, region..."
            className="w-full pl-9 pr-3 py-2 rounded-xl border border-stone-300 bg-white text-sm text-stone-900 focus:outline-none focus:ring-2 focus:ring-emerald-700"
          />
        </div>
      </div>

      {/* 15 Indian Plants Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {filteredPlants.map((plant, idx) => (
          <div
            key={plant.id}
            className="bg-white border border-stone-200 rounded-xl p-5 flex flex-col justify-between gap-4 hover:border-emerald-700 transition-colors"
          >
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2 text-xs text-stone-500">
                <span>
                  {String(idx + 1).padStart(2, '0')}. {plant.category}
                </span>
                <span className="font-mono-num">{plant.diseases.length} profiles</span>
              </div>

              <div>
                <h2 className="font-display text-lg font-bold text-stone-900">
                  {plant.name}{' '}
                  <span className="text-sm font-normal text-stone-500">
                    ({plant.hindiOrLocalName})
                  </span>
                </h2>
                <p className="text-xs italic text-emerald-800">{plant.botanicalName}</p>
              </div>

              <p className="text-xs text-stone-600 leading-relaxed">{plant.summary}</p>

              <div className="pt-1 space-y-1 text-xs text-stone-500">
                <p className="truncate">Regions: {plant.regionsInIndia}</p>
              </div>
            </div>

            <div className="flex items-center justify-between pt-3 border-t border-stone-100">
              <button
                type="button"
                onClick={() => setSelectedPlant(plant)}
                className="text-xs font-semibold text-emerald-800 hover:text-emerald-950 cursor-pointer"
              >
                Inspect Diseases &amp; Care
              </button>
              <button
                type="button"
                onClick={() => onNavigate('scanner')}
                className="text-xs font-medium text-stone-600 hover:text-stone-900 cursor-pointer"
              >
                Scan Leaf
              </button>
            </div>
          </div>
        ))}
      </div>

      {filteredPlants.length === 0 && (
        <div className="bg-white border border-stone-200 rounded-xl p-8 text-center text-sm text-stone-600">
          No Indian plants matched "{search}". Try clearing your filter.
        </div>
      )}

      {/* Detail Modal */}
      {selectedPlant && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`${selectedPlant.name} pathology details`}
          className="fixed inset-0 z-50 bg-black/50 flex items-center justify-center p-4"
        >
          <div className="bg-white border border-stone-200 rounded-2xl max-w-2xl w-full max-h-[85vh] overflow-y-auto p-6 space-y-5">
            <div className="flex items-start justify-between gap-4 border-b border-stone-100 pb-4">
              <div>
                <p className="text-xs font-medium text-emerald-800">{selectedPlant.category}</p>
                <h2 className="font-display text-2xl font-bold text-stone-900">
                  {selectedPlant.name} — {selectedPlant.hindiOrLocalName}
                </h2>
                <p className="text-sm italic text-stone-500">{selectedPlant.botanicalName}</p>
              </div>
              <button
                type="button"
                aria-label="Close plant details"
                onClick={() => setSelectedPlant(null)}
                className="p-1.5 rounded-lg border border-stone-200 text-stone-600 hover:bg-stone-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <div className="p-3 rounded-lg bg-stone-50 flex items-start gap-2">
                <MapPin className="w-4 h-4 text-emerald-700 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold text-stone-800">Key Indian Regions</p>
                  <p className="text-stone-600 mt-0.5">{selectedPlant.regionsInIndia}</p>
                </div>
              </div>
              <div className="p-3 rounded-lg bg-stone-50 flex items-start gap-2">
                <Sun className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold text-stone-800">Ideal Climate</p>
                  <p className="text-stone-600 mt-0.5">{selectedPlant.idealClimate}</p>
                </div>
              </div>
            </div>

            <div className="space-y-3">
              <h3 className="font-display text-base font-semibold text-stone-900">
                Common Leaf Conditions &amp; Indian Treatments
              </h3>
              <p className="text-xs text-stone-600">
                Educational reference only; not a diagnosis or personalized treatment advice.
              </p>
              <div className="rounded-xl bg-stone-50 divide-y divide-stone-200/70">
                {selectedPlant.diseases.map((d) => (
                  <div key={d.id} className="p-4 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <h4 className="font-semibold text-sm text-stone-900">{d.diseaseName}</h4>
                      <span className="text-xs text-stone-500">
                        {d.pathologyClass} · Severity: {d.severity}
                      </span>
                    </div>
                    <p className="text-xs text-stone-600">Pathogen / Cause: {d.pathogenOrCause}</p>
                    <p className="text-xs text-stone-700">
                      <strong>Symptoms:</strong> {d.symptoms.join('; ')}
                    </p>
                    <p className="text-xs text-emerald-900">
                      <strong>Organic Remedy:</strong> {d.indianTreatments.organic.join(' ')}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
