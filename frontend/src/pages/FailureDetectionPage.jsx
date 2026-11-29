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
import FailureEventTimeline from '../components/FailureEventTimeline'
import MetricCard from '../components/MetricCard'
import StatusBadge from '../components/StatusBadge'
import { useAnimatedNumber } from '../hooks/useAnimatedNumber'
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
  const animProb = useAnimatedNumber(prob)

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

  const panelBg =
    latestPrediction === null
      ? 'var(--bg-surface)'
      : isFailure
      ? 'var(--state-failure-bg)'
      : 'var(--state-normal-bg)'
  const panelBorder =
    latestPrediction === null
      ? 'var(--border-hairline)'
      : isFailure
      ? 'var(--state-failure-border)'
      : 'var(--state-normal-border)'
  const leftAccent =
    latestPrediction === null
      ? 'var(--border-hairline)'
      : isFailure
      ? 'var(--state-failure)'
      : 'var(--state-normal)'

  return (
    <div className="space-y-6">
      <div className="border-b pb-4" style={{ borderColor: 'var(--border-hairline)' }}>
        <h1 className="text-lg font-medium" style={{ color: 'var(--text-ink)' }}>
          Failure Detection
        </h1>
        <p className="mt-1 text-xs" style={{ color: 'var(--text-muted)' }}>
          Primary XGBoost classifier diagnostic screen for active air-leak stress detection.
        </p>
      </div>

      {/* Primary Classification State Panel */}
      <section
        className="rounded-[3px] border p-5 transition-colors duration-200"
        style={{
          backgroundColor: panelBg,
          borderColor: panelBorder,
          borderLeftWidth: '4px',
          borderLeftColor: leftAccent,
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
              Current Predicted State
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <span
                className="text-xl font-semibold tracking-tight transition-colors duration-200"
                style={{
                  color:
                    latestPrediction === null
                      ? 'var(--text-ink)'
                      : isFailure
                      ? 'var(--state-failure)'
                      : 'var(--state-normal)',
                }}
              >
                {latestPrediction
                  ? isFailure
                    ? 'ACTIVE AIR-LEAK STRESS DETECTED'
                    : 'NORMAL COMPRESSOR OPERATION'
                  : 'AWAITING TELEMETRY'}
              </span>
              {latestPrediction && (
                <StatusBadge variant={isFailure ? 'danger' : 'normal'} dot pulse={isFailure}>
                  state = {latestPrediction.predicted_failure_state}
                </StatusBadge>
              )}
            </div>
            <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
              {latestPrediction
                ? `Timestamp: ${formatTimestamp(latestPrediction.timestamp)} · ${latestPrediction.history_note}`
                : 'Submit telemetry in Live Monitoring or run Historical Replay to evaluate the XGBoost classifier.'}
            </p>
          </div>

          <div
            className="grid grid-cols-2 divide-x rounded-[2px] border"
            style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
          >
            <div className="px-4 py-2.5">
              <div className="text-[11px] uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
                Probability
              </div>
              <div
                className="mt-0.5 font-mono text-lg font-semibold tabular-nums"
                style={{ color: isFailure ? 'var(--state-failure)' : 'var(--text-ink)' }}
              >
                {animProb !== null ? formatProbability(animProb) : '—'}
              </div>
            </div>
            <div className="px-4 py-2.5" style={{ borderColor: 'var(--border-hairline)' }}>
              <div className="text-[11px] uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
                Threshold
              </div>
              <div className="mt-0.5 font-mono text-lg font-semibold tabular-nums" style={{ color: 'var(--text-ink)' }}>
                {(threshold * 100).toFixed(4)}%
              </div>
              <div className="font-mono text-[10px]" style={{ color: 'var(--text-muted)' }}>
                raw: {threshold.toFixed(6)}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Summary Strip */}
      <div
        className="grid grid-cols-1 divide-y rounded-[3px] border sm:grid-cols-3 sm:divide-y-0 sm:divide-x"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
      >
        <MetricCard
          label="Model & Feature Input"
          value="XGBClassifier"
          subvalue="30 unscaled causal features (15 raw + 15 gap-bounded engineered; calendar features removed)"
        />
        <MetricCard
          label="Operating Threshold"
          value={`${(threshold * 100).toFixed(4)}%`}
          subvalue="Tuned strictly on chronological Validation Failure #3 to maximize F1 (Test untouched)"
        />
        <MetricCard
          label="Recommended Persistence"
          value="6 Steps (1 min)"
          subvalue="Cuts test false-alarm episodes by 59% (172 to 70; 1.38/day) at 100% recall"
        />
      </div>

      {/* Diagnostic Scope Explanation */}
      <AlertBanner type="warning" title="Active Air-Leak Stress Detection Scope">
        This classifier is trained on MetroPT-3 binary <code className="font-mono">failure</code> labels to detect{' '}
        <strong>active ongoing air-leak stress</strong>. It does <strong>not</strong> forecast distant future failures:
        Stage 2 exploratory early-warning experiments (<code className="font-mono">Failure_Upcoming</code> at 15, 30, and 60 min) yielded Test PR-AUC ≤ 0.0025 due to small independent event count (<code className="font-mono">N = 4</code>). Require sustained consecutive alerts before depot intervention.
      </AlertBanner>

      {/* Probability History Chart + Latest Classification Log */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section
          className="lg:col-span-2 rounded-[3px] border"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <div
            className="flex items-center justify-between border-b px-4 py-2.5"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
          >
            <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
              Recent Failure Probability History
            </h2>
            <span className="text-[11px] font-mono" style={{ color: 'var(--state-failure)' }}>
              Dashed threshold = {threshold.toFixed(6)}
            </span>
          </div>
          <div className="p-4">
            {probChartData.length > 0 ? (
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={probChartData} margin={{ top: 8, right: 14, left: 8, bottom: 0 }}>
                    <CartesianGrid stroke="var(--grid-line)" vertical={false} />
                    <XAxis dataKey="time" stroke="var(--text-muted)" tick={{ fontSize: 11 }} minTickGap={20} />
                    <YAxis stroke="var(--text-muted)" tick={{ fontSize: 11 }} domain={[0, 'auto']} width={64} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: 'var(--bg-surface)',
                        borderColor: 'var(--border-hairline)',
                        borderRadius: '2px',
                        fontSize: '12px',
                        color: 'var(--text-ink)',
                      }}
                      formatter={(v) => [Number(v).toFixed(6), 'Failure Prob']}
                    />
                    <ReferenceLine
                      y={threshold}
                      stroke="var(--state-failure)"
                      strokeDasharray="4 4"
                      label={{ value: 'Threshold (0.008338)', fill: 'var(--state-failure)', fontSize: 11, position: 'insideTopRight' }}
                    />
                    <Line
                      type="monotone"
                      dataKey="probability"
                      name="XGBoost Probability"
                      stroke="var(--accent-primary)"
                      strokeWidth={1.75}
                      dot={false}
                      animationDuration={200}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-72 items-center justify-center text-xs" style={{ color: 'var(--text-muted)' }}>
                No probability samples recorded yet.
              </div>
            )}
          </div>
        </section>

        <section
          className="rounded-[3px] border flex flex-col"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <div
            className="border-b px-4 py-2.5"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
          >
            <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
              Latest Classification Samples
            </h2>
          </div>
          {history.length > 0 ? (
            <div className="overflow-x-auto flex-1">
              <table className="min-w-full divide-y text-left text-xs" style={{ borderColor: 'var(--border-hairline)' }}>
                <thead
                  className="uppercase text-[11px]"
                  style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-muted)' }}
                >
                  <tr>
                    <th className="px-3 py-2 font-medium">Time</th>
                    <th className="px-3 py-2 font-medium">Prob</th>
                    <th className="px-3 py-2 font-medium">State</th>
                  </tr>
                </thead>
                <tbody className="divide-y font-mono tabular-nums" style={{ borderColor: 'var(--border-hairline)' }}>
                  {history.slice(0, 10).map((item, idx) => (
                    <tr key={`${item.timestamp}-${idx}`}>
                      <td className="px-3 py-2" style={{ color: 'var(--text-muted)' }}>
                        {formatTimestamp(item.timestamp).slice(11)}
                      </td>
                      <td className="px-3 py-2" style={{ color: 'var(--text-ink)' }}>
                        {item.failure_probability.toFixed(6)}
                      </td>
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
            <div className="flex-1 flex items-center justify-center p-6 text-xs" style={{ color: 'var(--text-muted)' }}>
              History log empty.
            </div>
          )}
        </section>
      </div>

      {/* Failure Event Timeline */}
      <FailureEventTimeline history={history} />
    </div>
  )
}
