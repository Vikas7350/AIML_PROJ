import React, { useMemo } from 'react'
import { Link } from 'react-router-dom'
import { Pause, Play, RotateCcw } from 'lucide-react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import AlertBanner from '../components/AlertBanner'
import CompressorSchematic from '../components/CompressorSchematic'
import FailureEventTimeline from '../components/FailureEventTimeline'
import MetricCard from '../components/MetricCard'
import PredictionHistoryTable from '../components/PredictionHistoryTable'
import SkeletonBlock from '../components/SkeletonBlock'
import StatusBadge from '../components/StatusBadge'
import { useAnimatedNumber } from '../hooks/useAnimatedNumber'
import { useMetroGuard } from '../hooks/useMetroGuard'
import { ANALOGUE_SENSORS, DIGITAL_SENSORS, formatNumber, formatProbability, formatTimestamp } from '../utils/sensors'

export default function OverviewPage() {
  const {
    backendStatus,
    latestPrediction,
    latestObservation,
    telemetryStream,
    history,
    replayState,
    scenarios,
    startHistoricalReplay,
    pauseReplay,
    resetAll,
  } = useMetroGuard()

  const { online, checking, health, modelInfo, lastCheckedAt } = backendStatus
  const isFailure = latestPrediction?.predicted_failure_state === 1
  const threshold = modelInfo?.classification_threshold ?? latestPrediction?.classification_threshold ?? 0.008337954059243202

  const animProb = useAnimatedNumber(latestPrediction ? latestPrediction.failure_probability : null)
  const animRul = useAnimatedNumber(latestPrediction ? latestPrediction.rul_estimate_hours : null)

  const trendData = useMemo(
    () =>
      telemetryStream.slice(-50).map((item, idx) => ({
        step: idx + 1,
        time: formatTimestamp(item.timestamp).slice(11),
        TP2: Number(item.observation.TP2),
        TP3: Number(item.observation.TP3),
        Oil_temperature: Number(item.observation.Oil_temperature),
      })),
    [telemetryStream]
  )

  return (
    <div className="space-y-6">
      {/* Top Operations Header */}
      <div
        className="flex flex-wrap items-end justify-between gap-4 border-b pb-4"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div>
          <h1 className="text-lg font-medium" style={{ color: 'var(--text-ink)' }}>
            System Overview
          </h1>
          <div className="mt-1 flex flex-wrap items-center gap-3 text-xs" style={{ color: 'var(--text-muted)' }}>
            <span className="inline-flex items-center gap-1.5">
              Backend:
              {checking && online === null ? (
                <SkeletonBlock className="h-4 w-28 inline-block" />
              ) : (
                <StatusBadge
                  variant={online === true && health?.models_ready ? 'normal' : online === false ? 'danger' : 'warning'}
                  dot
                  pulse={online === true}
                >
                  {online === true ? (health?.models_ready ? 'Connected · Models Ready' : 'Connected · Degraded') : online === false ? 'Unavailable' : 'Checking'}
                </StatusBadge>
              )}
            </span>
            <span>·</span>
            <span className="font-mono">Last checked: {formatTimestamp(lastCheckedAt)}</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {replayState.active ? (
            <button
              type="button"
              onClick={pauseReplay}
              className="inline-flex items-center gap-1.5 rounded-[2px] border px-3 py-1.5 text-xs font-medium"
              style={{
                backgroundColor: 'var(--state-warning-bg)',
                borderColor: 'var(--state-warning-border)',
                color: 'var(--state-warning-text)',
              }}
            >
              <Pause className="h-3.5 w-3.5" />
              <span>Pause Replay</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={() => startHistoricalReplay(scenarios[0].id)}
              disabled={online !== true}
              className="inline-flex items-center gap-1.5 rounded-[2px] px-3 py-1.5 text-xs font-medium text-white transition-transform active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50"
              style={{ backgroundColor: 'var(--accent-primary)' }}
            >
              <Play className="h-3.5 w-3.5" />
              <span>{replayState.paused ? 'Resume Demo Replay' : 'Play Historical Demo'}</span>
            </button>
          )}
          <button
            type="button"
            onClick={resetAll}
            disabled={online !== true}
            className="inline-flex items-center gap-1 rounded-[2px] border px-2.5 py-1.5 text-xs font-medium disabled:opacity-50"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--text-ink)',
            }}
          >
            <RotateCcw className="h-3 w-3" style={{ color: 'var(--text-muted)' }} />
            <span>Reset</span>
          </button>
          <Link
            to="/monitoring"
            className="rounded-[2px] border px-3 py-1.5 text-xs font-medium"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--text-ink)',
            }}
          >
            Live Monitoring
          </Link>
        </div>
      </div>

      {/* Main 4-Metric Engineering Summary Strip */}
      <div
        className="grid grid-cols-1 divide-y rounded-[3px] border sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
      >
        <MetricCard
          label="Compressor Condition"
          value={latestPrediction ? (isFailure ? 'ACTIVE STRESS' : 'NORMAL') : 'AWAITING DATA'}
          state={latestPrediction ? (isFailure ? 'danger' : 'normal') : 'default'}
          subvalue={
            latestPrediction
              ? `Status: ${latestPrediction.failure_status} · ${formatTimestamp(latestPrediction.timestamp)}`
              : 'Press Play Historical Demo to replay MetroPT-3 telemetry'
          }
          className="border-b sm:border-r lg:border-b-0 lg:border-r-0"
        />
        <MetricCard
          label="Failure Probability"
          value={animProb !== null ? formatProbability(animProb) : '—'}
          state={isFailure ? 'danger' : 'default'}
          badge={
            latestPrediction && (
              <StatusBadge variant={isFailure ? 'danger' : 'neutral'}>
                Thresh {(threshold * 100).toFixed(3)}%
              </StatusBadge>
            )
          }
          subvalue="Primary XGBoost classifier (active air-leak stress detection)"
          className="border-b lg:border-b-0"
        />
        <MetricCard
          label="Failure Detection State"
          value={latestPrediction ? `STATE ${latestPrediction.predicted_failure_state}` : '—'}
          state={latestPrediction ? (isFailure ? 'danger' : 'normal') : 'default'}
          subvalue={
            latestPrediction
              ? `Rolling window: ${latestPrediction.window_observations}/${latestPrediction.min_history_required} obs`
              : 'Requires 30 chronological rows (gaps <= 60s)'
          }
          className="border-b sm:border-b-0 sm:border-r lg:border-r-0"
        />
        <MetricCard
          label="RUL Advisory Estimate"
          value={animRul !== null ? `${formatNumber(animRul, 2)} h` : '—'}
          state="warning"
          badge={<StatusBadge variant="warning">Experimental</StatusBadge>}
          subvalue="Decision Tree 0–12 h advisory companion (never overrides classifier)"
        />
      </div>

      {replayState.active && (
        <AlertBanner type="warning" title="HISTORICAL REPLAY ACTIVE">
          Replaying chronological UCI MetroPT-3 dataset records ({replayState.currentIndex}/{replayState.totalRows}):{' '}
          {replayState.statusNote} Displayed telemetry is historical dataset replay, not live rail telemetry.
        </AlertBanner>
      )}

      {latestPrediction && !latestPrediction.has_sufficient_history && (
        <AlertBanner type="warning" title="Rolling Window Warm-Up In Progress">
          {latestPrediction.history_note}
        </AlertBanner>
      )}

      {/* Interactive APU Compressor Schematic */}
      <CompressorSchematic observation={latestObservation} prediction={latestPrediction} compact />

      {/* Recent Sensor Trends + Sensor Health Summary */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
        <section
          className="lg:col-span-3 rounded-[3px] border"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <div
            className="flex items-center justify-between border-b px-4 py-2.5"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
          >
            <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
              Recent Sensor Trends (Last {trendData.length} Observations)
            </h2>
            <span className="text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>
              TP2 / TP3 (bar) · Oil Temp (°C)
            </span>
          </div>
          <div className="p-4">
            {trendData.length > 0 ? (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trendData} margin={{ top: 6, right: 12, left: -8, bottom: 0 }}>
                    <CartesianGrid stroke="var(--grid-line)" vertical={false} />
                    <XAxis dataKey="time" stroke="var(--text-muted)" tick={{ fontSize: 11 }} minTickGap={24} />
                    <YAxis yAxisId="bar" stroke="var(--text-muted)" tick={{ fontSize: 11 }} unit=" bar" width={54} />
                    <YAxis yAxisId="temp" orientation="right" stroke="var(--state-warning)" tick={{ fontSize: 11 }} unit="°C" width={46} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: 'var(--bg-surface)',
                        borderColor: 'var(--border-hairline)',
                        borderRadius: '2px',
                        fontSize: '12px',
                        color: 'var(--text-ink)',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <Line
                      yAxisId="bar"
                      type="monotone"
                      dataKey="TP2"
                      name="TP2 (bar)"
                      stroke="var(--accent-primary)"
                      strokeWidth={1.6}
                      dot={false}
                      animationDuration={200}
                    />
                    <Line
                      yAxisId="bar"
                      type="monotone"
                      dataKey="TP3"
                      name="TP3 (bar)"
                      stroke="#4A6B82"
                      strokeWidth={1.6}
                      dot={false}
                      animationDuration={200}
                    />
                    <Line
                      yAxisId="temp"
                      type="monotone"
                      dataKey="Oil_temperature"
                      name="Oil Temp (°C)"
                      stroke="var(--state-warning)"
                      strokeWidth={1.5}
                      dot={false}
                      animationDuration={200}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-64 items-center justify-center text-xs" style={{ color: 'var(--text-muted)' }}>
                No sensor stream recorded yet. Press Play Historical Demo above or open Live Monitoring.
              </div>
            )}
          </div>
        </section>

        <section
          className="lg:col-span-2 rounded-[3px] border flex flex-col"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <div
            className="flex items-center justify-between border-b px-4 py-2.5"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
          >
            <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
              Sensor Health Summary
            </h2>
            <Link to="/monitoring" className="text-xs font-medium hover:underline" style={{ color: 'var(--accent-primary)' }}>
              All 15 channels
            </Link>
          </div>
          {latestObservation ? (
            <div className="flex-1 divide-y text-xs" style={{ borderColor: 'var(--border-hairline)' }}>
              {ANALOGUE_SENSORS.map((s) => (
                <div key={s.key} className="flex items-center justify-between px-4 py-2">
                  <div>
                    <span className="font-mono font-medium" style={{ color: 'var(--text-ink)' }}>
                      {s.key}
                    </span>
                    <span className="ml-2 hidden sm:inline" style={{ color: 'var(--text-muted)' }}>
                      {s.desc}
                    </span>
                  </div>
                  <span className="font-mono font-medium tabular-nums" style={{ color: 'var(--text-ink)' }}>
                    {formatNumber(latestObservation[s.key], s.precision)} {s.unit}
                  </span>
                </div>
              ))}
              <div
                className="px-4 py-2.5 flex flex-wrap gap-1.5"
                style={{ backgroundColor: 'var(--bg-subtle)' }}
              >
                {DIGITAL_SENSORS.map((s) => {
                  const on = Number(latestObservation[s.key]) === 1
                  return (
                    <StatusBadge key={s.key} variant={s.key === 'LPS' && on ? 'danger' : on ? 'normal' : 'neutral'}>
                      {s.key}: {on ? '1' : '0'}
                    </StatusBadge>
                  )
                })}
              </div>
            </div>
          ) : (
            <div className="flex-1 flex items-center justify-center p-6 text-xs text-center" style={{ color: 'var(--text-muted)' }}>
              Latest sensor readings will appear once telemetry is submitted to the backend.
            </div>
          )}
        </section>
      </div>

      {/* Failure Event Timeline */}
      <FailureEventTimeline history={history} />

      {/* Recent Prediction History */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-medium" style={{ color: 'var(--text-ink)' }}>
            Recent Prediction History
          </h2>
          <span className="text-xs font-mono" style={{ color: 'var(--text-muted)' }}>
            Showing {Math.min(history.length, 10)} of {history.length} buffered records
          </span>
        </div>
        <PredictionHistoryTable predictions={history} maxRows={10} />
      </section>
    </div>
  )
}
