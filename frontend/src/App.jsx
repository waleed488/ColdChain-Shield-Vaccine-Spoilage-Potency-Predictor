import { useEffect, useState } from "react";
import { CheckCircle2, ShieldAlert } from "lucide-react";

const EXAMPLES = {
  safe: {
    cargo_type: "Insulin",
    insulation_grade: "Medical_VIP",
    cargo_value_usd: 22000,
    transit_hours: 14,
    ambient_temp_c: 24,
    door_open_count: 1,
    cooling_unit_age_yrs: 1.5,
    max_temp_c: 5.5,
  },
  spoiled: {
    cargo_type: "Vaccine_mRNA",
    insulation_grade: "Standard",
    cargo_value_usd: 65000,
    transit_hours: 36,
    ambient_temp_c: 39,
    door_open_count: 6,
    cooling_unit_age_yrs: 8.0,
    max_temp_c: 13.5,
  },
};

export default function App() {
  const [form, setForm] = useState(EXAMPLES.safe);
  const [result, setResult] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(false);

  const runPrediction = async (payload) => {
    setLoading(true);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setResult(await res.json());
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetch("/api/overview")
      .then((r) => r.json())
      .then((d) => setMetrics(d.metrics));
    runPrediction(EXAMPLES.safe);
  }, []);

  const handleSubmit = (e) => {
    e.preventDefault();
    runPrediction(form);
  };

  const applyPreset = (key) => {
    setForm(EXAMPLES[key]);
    runPrediction(EXAMPLES[key]);
  };

  const update = (k, v) => setForm((prev) => ({ ...prev, [k]: v }));
  const isSpoiled = result?.status === "Spoiled";

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 py-10 px-4 sm:px-6">
      <div className="max-w-4xl mx-auto">
        <header className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
              Cold-Chain Vaccine Spoilage Predictor
            </h1>
            <p className="text-sm text-slate-500 mt-1">
              Predict potency loss (Multiple Linear Regression) and spoilage status (KNN).
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <span className="text-slate-400">Try sample:</span>
            <button
              type="button"
              onClick={() => applyPreset("safe")}
              className="px-2.5 py-1 rounded-md bg-white border border-slate-200 text-slate-700 hover:border-slate-400 cursor-pointer"
            >
              Safe Route
            </button>
            <button
              type="button"
              onClick={() => applyPreset("spoiled")}
              className="px-2.5 py-1 rounded-md bg-white border border-slate-200 text-slate-700 hover:border-slate-400 cursor-pointer"
            >
              Spoiled Route
            </button>
          </div>
        </header>

        <div className="bg-white rounded-2xl border border-slate-200 shadow-xs grid grid-cols-1 md:grid-cols-12 overflow-hidden">
          <form
            onSubmit={handleSubmit}
            className="md:col-span-6 p-6 sm:p-7 border-b md:border-b-0 md:border-r border-slate-200 space-y-4"
          >
            <h2 className="text-sm font-semibold text-slate-900">Shipment Details</h2>

            <div className="grid grid-cols-2 gap-3.5">
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Cargo Type</label>
                <select
                  value={form.cargo_type}
                  onChange={(e) => update("cargo_type", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-800 focus:border-slate-900 focus:outline-none"
                >
                  <option value="Vaccine_mRNA">Vaccine (mRNA)</option>
                  <option value="Biologics">Biologics</option>
                  <option value="Insulin">Insulin</option>
                  <option value="Fresh_Produce">Fresh Produce</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Insulation</label>
                <select
                  value={form.insulation_grade}
                  onChange={(e) => update("insulation_grade", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-800 focus:border-slate-900 focus:outline-none"
                >
                  <option value="Medical_VIP">Medical VIP</option>
                  <option value="Enhanced">Enhanced</option>
                  <option value="Standard">Standard</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3.5">
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Peak Sensor Temp (°C)</label>
                <input
                  type="number"
                  step="0.5"
                  min="0"
                  max="30"
                  value={form.max_temp_c}
                  onChange={(e) => update("max_temp_c", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm font-mono focus:border-slate-900 focus:outline-none"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Ambient Temp (°C)</label>
                <input
                  type="number"
                  step="0.5"
                  min="0"
                  max="55"
                  value={form.ambient_temp_c}
                  onChange={(e) => update("ambient_temp_c", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm font-mono focus:border-slate-900 focus:outline-none"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3.5">
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Transit Hours</label>
                <input
                  type="number"
                  step="1"
                  min="1"
                  max="96"
                  value={form.transit_hours}
                  onChange={(e) => update("transit_hours", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm font-mono focus:border-slate-900 focus:outline-none"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Door Opens</label>
                <input
                  type="number"
                  step="1"
                  min="0"
                  max="20"
                  value={form.door_open_count}
                  onChange={(e) => update("door_open_count", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm font-mono focus:border-slate-900 focus:outline-none"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3.5">
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Cooler Age (yrs)</label>
                <input
                  type="number"
                  step="0.5"
                  min="0"
                  max="20"
                  value={form.cooling_unit_age_yrs}
                  onChange={(e) => update("cooling_unit_age_yrs", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm font-mono focus:border-slate-900 focus:outline-none"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Cargo Value ($)</label>
                <input
                  type="number"
                  step="1000"
                  min="500"
                  max="500000"
                  value={form.cargo_value_usd}
                  onChange={(e) => update("cargo_value_usd", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm font-mono focus:border-slate-900 focus:outline-none"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full mt-2 py-2.5 px-4 rounded-lg bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 disabled:opacity-50 transition-colors cursor-pointer"
            >
              {loading ? "Predicting..." : "Predict Spoilage Risk"}
            </button>
          </form>

          <div className="md:col-span-6 p-6 sm:p-7 bg-slate-50/50 flex flex-col justify-between space-y-6">
            {result && (
              <>
                <div className="space-y-5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium uppercase tracking-wider text-slate-500">
                      Prediction Result
                    </span>
                    <span
                      className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold border ${
                        isSpoiled
                          ? "bg-rose-50 text-rose-700 border-rose-200"
                          : "bg-emerald-50 text-emerald-700 border-emerald-200"
                      }`}
                    >
                      {isSpoiled ? <ShieldAlert className="w-3.5 h-3.5" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
                      {result.status}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-4">
                    <div className="bg-white rounded-xl border border-slate-200 p-4">
                      <div className="text-xs text-slate-500">Potency Loss</div>
                      <div className="text-2xl font-semibold font-mono text-slate-900 mt-1">
                        {result.potency_loss_pct.toFixed(1)}%
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5">Multiple Linear Regression</div>
                    </div>

                    <div className="bg-white rounded-xl border border-slate-200 p-4">
                      <div className="text-xs text-slate-500">Spoilage Probability</div>
                      <div className="text-2xl font-semibold font-mono text-slate-900 mt-1">
                        {(result.spoilage_prob * 100).toFixed(1)}%
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5">
                        KNN (K={metrics?.classification_metrics?.knn_k || 15})
                      </div>
                    </div>
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600 space-y-1">
                  <div className="font-medium text-slate-800">{result.advice}</div>
                  <div className="font-mono text-[11px] text-slate-400">
                    Est. Mean Temp: {result.mean_temp_c}°C · Degree-Mins (&gt;8°C): {result.cumulative_degree_mins}
                  </div>
                </div>
              </>
            )}
          </div>
        </div>

        {metrics && (
          <footer className="mt-5 text-center text-xs text-slate-400 font-mono">
            Test Performance — Multiple Linear Regression R²: {metrics.regression_metrics.r2} · KNN Accuracy:{" "}
            {(metrics.classification_metrics.accuracy * 100).toFixed(1)}% · KNN ROC-AUC:{" "}
            {metrics.classification_metrics.roc_auc}
          </footer>
        )}
      </div>
    </div>
  );
}
