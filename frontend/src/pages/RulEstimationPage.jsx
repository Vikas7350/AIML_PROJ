import React, { useMemo } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import AlertBanner from '../components/AlertBanner'
import MetricCard from '../components/MetricCard'
import StatusBadge from '../components/StatusBadge'
import { useMetroGuard } from '../hooks/useMetroGuard'
import { formatNumber, formatTimestamp } from '../utils/sensors'
import verifiedReports from '../data/verifiedReports.json'

export default function RulEstimationPage() {
  const { latestPrediction, telemetryStream } = useMetroGuard()
  const rulMeta = verifiedReports.rul_metadata
  const capHours = latestPrediction?.rul_cap_hours ?? rulMeta.rul_cap_hours ?? 12.0
  const estHours = latestPrediction?.rul_estimate_hours ?? null
  const pctOfCap = estHours !== null ? Math.min(100, Math.max(0, (estHours / capHours) * 100)) : 0

  const rulChartData = useMemo(
    () =>
      telemetryStream
        .filter((item) => item.prediction)
        .map((item, idx) => ({
          step: idx + 1,
          time: formatTimestamp(item.timestamp).slice(11),
          rul: Number(item.prediction.rul_estimate_hours),
        })),
    [telemetryStream]
  )

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3 border-b border-[#DDE2DC] pb-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-lg font-medium text-[#202923]">RUL Estimation</h1>
            <StatusBadge variant="warning">Experimental Advisory</StatusBadge>
          </div>
          <p className="mt-1 text-xs text-[#69736D]">
            Bounded 0–12 hour Decision Tree Regressor indicator — supplemental engineering context only.
          </p>
        </div>
        <span className="text-xs font-mono text-[#69736D]">Valid output range: 0.0 – 12.0 hours</span>
      </div>

      {/* Explicit Experimental / Advisory Warning */}
      <AlertBanner type="warning" title="Advisory Indicator Notice — Not a Guaranteed Failure Countdown">
        This Decision Tree output (<code className="font-mono">RUL_capped_12h</code>) is an experimental PHM indicator trained on only 4 documented MetroPT-3 failure episodes. It achieved Validation <code className="font-mono">R² = 0.3133</code> on Cycle 3, but <strong>negative Test R² (-0.0165) on Cycle 4</strong> under summer covariate shift. It must <strong>never</strong> be treated as a reliable time-to-failure countdown and <strong>never overrides</strong> the primary XGBoost failure detector.
      </AlertBanner>

      {/* Main Indicator + Summary Metrics */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#69736D]">
              Predicted RUL (Clipped)
            </span>
            <StatusBadge variant="warning">Advisory</StatusBadge>
          </div>

          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-semibold font-mono tabular-nums text-[#202923]">
              {estHours !== null ? formatNumber(estHours, 2) : '—'}
            </span>
            <span className="text-xs font-mono text-[#69736D]">hours (cap: {formatNumber(capHours, 1)} h)</span>
          </div>

          <div className="space-y-1.5">
            <div className="h-2.5 w-full rounded-[2px] border border-[#DDE2DC] bg-[#F4F5F2] overflow-hidden">
              <div
                className="h-full bg-[#315B4B]"
                style={{ width: `${pctOfCap}%` }}
              />
            </div>
            <div className="flex justify-between text-[11px] font-mono text-[#69736D]">
              <span>0.0 h (Active failure)</span>
              <span>12.0 h (Healthy plateau)</span>
            </div>
          </div>

          <p className="text-xs text-[#69736D] leading-relaxed border-t border-[#DDE2DC] pt-3">
            {latestPrediction
              ? latestPrediction.rul_advisory_disclaimer
              : 'No prediction yet. Historical replay demonstrates how RUL behaves alongside XGBoost alerts.'}
          </p>
        </section>

        <section className="lg:col-span-2 grid grid-cols-1 divide-y divide-[#DDE2DC] rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] sm:grid-cols-2 sm:divide-y-0">
          <MetricCard
            label="Selected Estimator"
            value="DecisionTreeRegressor"
            subvalue="max_depth=6, min_samples_leaf=200 · Unscaled 30-feature input (344,233 censored rows excluded)"
            className="border-b sm:border-r border-[#DDE2DC]"
          />
          <MetricCard
            label="Validation Split (Cycle 3)"
            value="R² = 0.3133"
            state="normal"
            subvalue="MAE = 2.2479 h · RMSE = 4.4331 h (outperformed DummyMeanBaseline R² = -0.4002)"
            className="border-b border-[#DDE2DC]"
          />
          <MetricCard
            label="Untouched Test (Cycle 4)"
            value="R² = -0.0165"
            state="danger"
            subvalue="Test MAE = 0.2623 h (30.3% lower than mean baseline 0.3761 h), yet negative R² due to plateau variance"
            className="border-b sm:border-b-0 sm:border-r border-[#DDE2DC]"
          />
          <MetricCard
            label="Operational Authority"
            value={latestPrediction ? latestPrediction.failure_status : 'CLASSIFIER PRIMARY'}
            state={latestPrediction?.predicted_failure_state === 1 ? 'danger' : 'default'}
            subvalue="During Failure #4, DecisionTree stays near 11.98 h while XGBoost flags ACTIVE_AIR_LEAK_STRESS"
          />
        </section>
      </div>

      {/* Trajectory Chart */}
      <section className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF]">
        <div className="flex items-center justify-between border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
            Advisory RUL Stream
          </h2>
          <span className="text-[11px] font-mono text-[#69736D]">Unit: hours [0.0 – 12.0]</span>
        </div>
        <div className="p-4">
          {rulChartData.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rulChartData} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
                  <CartesianGrid stroke="#E7EAE6" vertical={false} />
                  <XAxis dataKey="time" stroke="#69736D" tick={{ fontSize: 11 }} minTickGap={20} />
                  <YAxis stroke="#69736D" tick={{ fontSize: 11 }} domain={[0, 12.5]} unit=" h" width={48} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#FFFFFF',
                      borderColor: '#DDE2DC',
                      borderRadius: '2px',
                      fontSize: '12px',
                      color: '#202923',
                    }}
                    formatter={(v) => [`${Number(v).toFixed(4)} h`, 'Advisory RUL']}
                  />
                  <ReferenceLine y={12} stroke="#69736D" strokeDasharray="3 3" />
                  <Line
                    type="monotone"
                    dataKey="rul"
                    name="Advisory RUL (h)"
                    stroke="#B98532"
                    strokeWidth={1.6}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-56 items-center justify-center text-xs text-[#69736D]">
              No RUL observations recorded yet.
            </div>
          )}
        </div>
      </section>

      {/* Model Limitations Documentation */}
      <section className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] p-5 space-y-2.5 text-xs text-[#202923] leading-relaxed">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
          Documented Model Limitations &amp; Target Rationale
        </h2>
        <ul className="list-disc pl-5 space-y-1.5 text-[#69736D]">
          <li>
            <strong className="text-[#202923]">Censoring &amp; Boundary Correction:</strong> Stage 2B corrected the buggy <code className="font-mono">prev_start</code> calculation and excluded 344,233 post-Failure #4 right-censored normal observations from regression training and evaluation.
          </li>
          <li>
            <strong className="text-[#202923]">Why 12-Hour Capping Is Necessary:</strong> Unbounded RUL (<code className="font-mono">0–1,848 h</code>) yields severe negative validation <code className="font-mono">R²</code> (<code className="font-mono">-65.85</code> to <code className="font-mono">-68.83</code>) across <code className="font-mono">12×</code> cycle-length variation (<code className="font-mono">148 h</code> vs <code className="font-mono">1,848 h</code>). Piecewise capping at <code className="font-mono">12.0 h</code> isolates the physically observable degradation window.
          </li>
          <li>
            <strong className="text-[#202923]">Cycle 4 Covariate Shift:</strong> Cycle 4 spans 890.7 hours where &gt;97.7% of samples sit at the <code className="font-mono">12.0 h</code> plateau (<code className="font-mono">Var = 1.645</code>), while Failure #4 occurs in warmer July conditions with low <code className="font-mono">DV_pressure</code> compared to Failures #1–#3—driving negative <code className="font-mono">R² (-0.0165)</code> despite low absolute error (<code className="font-mono">MAE = 0.2623 h</code>).
          </li>
        </ul>
      </section>
    </div>
  )
}
