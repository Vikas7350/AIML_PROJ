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
import { formatProbability, formatTimestamp } from '../utils/sensors'

export default function FailureDetectionPage() {
  const { backendStatus, latestPrediction, telemetryStream, history } = useMetroGuard()
  const modelInfo = backendStatus.modelInfo

  const threshold =
    latestPrediction?.classification_threshold ??
    modelInfo?.classification_threshold ??
    0.008337954059243202

  const isFailure = latestPrediction?.predicted_failure_state === 1
  const prob = latestPrediction?.failure_probability ?? null

  const probChartData = useMemo(
    () =>
      telemetryStream
        .filter((item) => item.prediction)
        .map((item, idx) => ({
          step: idx + 1,
          time: formatTimestamp(item.timestamp).slice(11),
          probability: Number(item.prediction.failure_probability),
        })),
    [telemetryStream]
  )

  const statePanelBorder =
    latestPrediction === null
      ? 'border-[#DDE2DC] border-l-4 border-l-[#DDE2DC] bg-[#FFFFFF]'
      : isFailure
      ? 'border-[#E5BFBA] border-l-4 border-l-[#B5473C] bg-[#FDF6F5]'
      : 'border-[#C6D9CD] border-l-4 border-l-[#47785C] bg-[#F6FAF7]'

  return (
    <div className="space-y-6">
      <div className="border-b border-[#DDE2DC] pb-4">
        <h1 className="text-lg font-medium text-[#202923]">Failure Detection</h1>
        <p className="mt-1 text-xs text-[#69736D]">
          Primary XGBoost classifier diagnostic view for active air-leak stress detection.
        </p>
      </div>

      {/* Primary Classification State Panel */}
      <section className={`rounded-[3px] border p-5 ${statePanelBorder}`}>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#69736D]">
              Current Predicted State
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <span
                className={`text-xl font-semibold tracking-tight ${
                  latestPrediction === null
                    ? 'text-[#202923]'
                    : isFailure
                    ? 'text-[#B5473C]'
                    : 'text-[#47785C]'
                }`}
              >
                {latestPrediction
                  ? isFailure
                    ? 'ACTIVE AIR-LEAK STRESS DETECTED'
                    : 'NORMAL COMPRESSOR OPERATION'
                  : 'AWAITING TELEMETRY'}
              </span>
              {latestPrediction && (
                <StatusBadge variant={isFailure ? 'danger' : 'normal'} dot>
                  state = {latestPrediction.predicted_failure_state}
                </StatusBadge>
              )}
            </div>
            <p className="text-xs text-[#69736D]">
              {latestPrediction
                ? `Timestamp: ${formatTimestamp(latestPrediction.timestamp)} · ${latestPrediction.history_note}`
                : 'Submit telemetry in Live Monitoring or start Historical Replay to evaluate the classifier.'}
            </p>
          </div>

          <div className="grid grid-cols-2 divide-x divide-[#DDE2DC] rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF]">
            <div className="px-4 py-2.5">
              <div className="text-[11px] uppercase tracking-wider text-[#69736D]">Probability</div>
              <div
                className={`mt-0.5 font-mono text-lg font-semibold tabular-nums ${
                  isFailure ? 'text-[#B5473C]' : 'text-[#202923]'
                }`}
              >
                {prob !== null ? formatProbability(prob) : '—'}
              </div>
            </div>
            <div className="px-4 py-2.5">
              <div className="text-[11px] uppercase tracking-wider text-[#69736D]">Threshold</div>
              <div className="mt-0.5 font-mono text-lg font-semibold tabular-nums text-[#202923]">
                {threshold.toFixed(6)}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Summary Strip */}
      <div className="grid grid-cols-1 divide-y divide-[#DDE2DC] rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] sm:grid-cols-3 sm:divide-y-0 sm:divide-x">
        <MetricCard
          label="Model & Feature Input"
          value="XGBClassifier"
          subvalue="30 unscaled causal features (15 raw + 15 gap-bounded engineered; calendar features removed)"
        />
        <MetricCard
          label="Operating Threshold"
          value={`${(threshold * 100).toFixed(4)}%`}
          subvalue="Selected strictly on Validation Failure #3 to maximize F1 score (Test untouched)"
        />
        <MetricCard
          label="Recommended Persistence"
          value="6 Steps (1 min)"
          subvalue="Reduces test false-alarm episodes by 59% (172 to 70; 1.38/day) at 100% recall"
        />
      </div>

      {/* Diagnostic Scope Explanation */}
      <AlertBanner type="warning" title="Active Air-Leak Stress Detection Scope">
        This XGBoost classifier is trained on MetroPT-3 binary <code className="font-mono">failure</code> labels to detect <strong>active ongoing air-leak stress</strong>. It is not a long-horizon forecasting model: exploratory early-warning experiments (<code className="font-mono">Failure_Upcoming</code> at 15, 30, and 60 minutes pre-failure) yielded Test PR-AUC ≤ 0.0025 due to small independent event count (<code className="font-mono">N = 4</code>). Because failure prevalence is rare (0.442% in test), sustained multi-sample persistence should confirm alerts before maintenance intervention.
      </AlertBanner>

      {/* Probability History Chart + Recent Probability Log */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="lg:col-span-2 rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF]">
          <div className="flex items-center justify-between border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
              Recent Failure Probability History
            </h2>
            <span className="text-[11px] font-mono text-[#B5473C]">Dashed threshold = {threshold.toFixed(6)}</span>
          </div>
          <div className="p-4">
            {probChartData.length > 0 ? (
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={probChartData} margin={{ top: 8, right: 12, left: -4, bottom: 0 }}>
                    <CartesianGrid stroke="#E7EAE6" vertical={false} />
                    <XAxis dataKey="time" stroke="#69736D" tick={{ fontSize: 11 }} minTickGap={20} />
                    <YAxis stroke="#69736D" tick={{ fontSize: 11 }} domain={[0, 'auto']} width={54} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#FFFFFF',
                        borderColor: '#DDE2DC',
                        borderRadius: '2px',
                        fontSize: '12px',
                        color: '#202923',
                      }}
                      formatter={(v) => [Number(v).toFixed(6), 'Failure Prob']}
                    />
                    <ReferenceLine
                      y={threshold}
                      stroke="#B5473C"
                      strokeDasharray="4 4"
                      label={{ value: 'Threshold (0.008338)', fill: '#B5473C', fontSize: 11, position: 'insideTopRight' }}
                    />
                    <Line
                      type="monotone"
                      dataKey="probability"
                      name="XGBoost Probability"
                      stroke="#315B4B"
                      strokeWidth={1.75}
                      dot={false}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-72 items-center justify-center text-xs text-[#69736D]">
                No probability samples recorded yet.
              </div>
            )}
          </div>
        </section>

        <section className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] flex flex-col">
          <div className="border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
              Latest Classification Samples
            </h2>
          </div>
          {history.length > 0 ? (
            <div className="overflow-x-auto flex-1">
              <table className="min-w-full divide-y divide-[#DDE2DC] text-left text-xs">
                <thead className="bg-[#F9FAF8] text-[#69736D] uppercase text-[11px]">
                  <tr>
                    <th className="px-3 py-2 font-medium">Time</th>
                    <th className="px-3 py-2 font-medium">Prob</th>
                    <th className="px-3 py-2 font-medium">State</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#DDE2DC] font-mono tabular-nums">
                  {history.slice(0, 10).map((item, idx) => (
                    <tr key={`${item.timestamp}-${idx}`}>
                      <td className="px-3 py-2 text-[#69736D]">{formatTimestamp(item.timestamp).slice(11)}</td>
                      <td className="px-3 py-2 text-[#202923]">{item.failure_probability.toFixed(6)}</td>
                      <td className="px-3 py-2">
                        <StatusBadge variant={item.predicted_failure_state === 1 ? 'danger' : 'normal'}>
                          {item.predicted_failure_state}
                        </StatusBadge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="flex-1 flex items-center justify-center p-6 text-xs text-[#69736D]">
              History log empty.
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
