import React, { useMemo } from 'react'
import { Link } from 'react-router-dom'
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
import MetricCard from '../components/MetricCard'
import PredictionHistoryTable from '../components/PredictionHistoryTable'
import StatusBadge from '../components/StatusBadge'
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
  } = useMetroGuard()

  const { online, health, modelInfo, lastCheckedAt } = backendStatus
  const isFailure = latestPrediction?.predicted_failure_state === 1
  const threshold = modelInfo?.classification_threshold ?? latestPrediction?.classification_threshold ?? 0.008337954059243202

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
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DDE2DC] pb-4">
        <div>
          <h1 className="text-lg font-medium text-[#202923]">System Overview</h1>
          <div className="mt-1 flex flex-wrap items-center gap-3 text-xs text-[#69736D]">
            <span className="inline-flex items-center gap-1.5">
              Backend:
              <StatusBadge variant={online === true && health?.models_ready ? 'normal' : online === false ? 'danger' : 'warning'} dot>
                {online === true ? (health?.models_ready ? 'Connected · Models Ready' : 'Connected · Degraded') : online === false ? 'Unavailable' : 'Checking'}
              </StatusBadge>
            </span>
            <span>·</span>
            <span className="font-mono">Last checked: {formatTimestamp(lastCheckedAt)}</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => startHistoricalReplay(scenarios[0].id)}
            disabled={online !== true || replayState.active}
            className="rounded-[2px] bg-[#315B4B] px-3 py-1.5 text-xs font-medium text-[#FFFFFF] hover:bg-[#274A3D] disabled:cursor-not-allowed disabled:opacity-50"
          >
            {replayState.active ? 'Replay Running...' : 'Run Historical Demo'}
          </button>
          <Link
            to="/monitoring"
            className="rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-3 py-1.5 text-xs font-medium text-[#202923] hover:bg-[#F9FAF8]"
          >
            Open Live Monitoring
          </Link>
        </div>
      </div>

      {/* Main 4-Metric Engineering Summary Strip */}
      <div className="grid grid-cols-1 divide-y divide-[#DDE2DC] rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x">
        <MetricCard
          label="Compressor Condition"
          value={latestPrediction ? (isFailure ? 'ACTIVE STRESS' : 'NORMAL') : 'AWAITING DATA'}
          state={latestPrediction ? (isFailure ? 'danger' : 'normal') : 'default'}
          subvalue={
            latestPrediction
              ? `Status: ${latestPrediction.failure_status} · ${formatTimestamp(latestPrediction.timestamp)}`
              : 'No telemetry evaluated in active session'
          }
          className="border-b sm:border-r lg:border-b-0 lg:border-r-0 border-[#DDE2DC]"
        />
        <MetricCard
          label="Failure Probability"
          value={latestPrediction ? formatProbability(latestPrediction.failure_probability) : '—'}
          state={isFailure ? 'danger' : 'default'}
          badge={
            latestPrediction && (
              <StatusBadge variant={isFailure ? 'danger' : 'neutral'}>
                Thresh {(threshold * 100).toFixed(3)}%
              </StatusBadge>
            )
          }
          subvalue="Primary XGBoost classifier output (30 unscaled causal features)"
          className="border-b lg:border-b-0 border-[#DDE2DC]"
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
          className="border-b sm:border-b-0 sm:border-r lg:border-r-0 border-[#DDE2DC]"
        />
        <MetricCard
          label="RUL Advisory Estimate"
          value={latestPrediction ? `${formatNumber(latestPrediction.rul_estimate_hours, 2)} h` : '—'}
          state="warning"
          badge={<StatusBadge variant="warning">Experimental</StatusBadge>}
          subvalue="Decision Tree 0–12 h advisory companion only"
        />
      </div>

      {replayState.active && (
        <AlertBanner type="warning" title="HISTORICAL REPLAY ACTIVE">
          Streaming chronological UCI MetroPT-3 test records ({replayState.currentIndex}/{replayState.totalRows}): {replayState.statusNote} This is historical dataset replay, not live train telemetry.
        </AlertBanner>
      )}

      {latestPrediction && !latestPrediction.has_sufficient_history && (
        <AlertBanner type="warning" title="Rolling Window Warm-Up In Progress">
          {latestPrediction.history_note}
        </AlertBanner>
      )}

      {/* Middle Section: Recent Sensor Trends + Sensor Health Summary */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
        <section className="lg:col-span-3 rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF]">
          <div className="flex items-center justify-between border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
              Recent Sensor Trends (Last {trendData.length} Observations)
            </h2>
            <span className="text-[11px] font-mono text-[#69736D]">TP2 / TP3 (bar) · Oil Temp (°C)</span>
          </div>
          <div className="p-4">
            {trendData.length > 0 ? (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trendData} margin={{ top: 6, right: 12, left: -8, bottom: 0 }}>
                    <CartesianGrid stroke="#E7EAE6" vertical={false} />
                    <XAxis dataKey="time" stroke="#69736D" tick={{ fontSize: 11 }} minTickGap={24} />
                    <YAxis yAxisId="bar" stroke="#69736D" tick={{ fontSize: 11 }} unit=" bar" width={54} />
                    <YAxis yAxisId="temp" orientation="right" stroke="#B98532" tick={{ fontSize: 11 }} unit="°C" width={46} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#FFFFFF',
                        borderColor: '#DDE2DC',
                        borderRadius: '2px',
                        fontSize: '12px',
                        color: '#202923',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <Line
                      yAxisId="bar"
                      type="monotone"
                      dataKey="TP2"
                      name="TP2 (bar)"
                      stroke="#315B4B"
                      strokeWidth={1.6}
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      yAxisId="bar"
                      type="monotone"
                      dataKey="TP3"
                      name="TP3 (bar)"
                      stroke="#4A6B82"
                      strokeWidth={1.6}
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      yAxisId="temp"
                      type="monotone"
                      dataKey="Oil_temperature"
                      name="Oil Temp (°C)"
                      stroke="#B98532"
                      strokeWidth={1.5}
                      dot={false}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-64 items-center justify-center text-xs text-[#69736D]">
                No sensor stream recorded yet. Start Historical Demo above or ingest telemetry in Live Monitoring.
              </div>
            )}
          </div>
        </section>

        <section className="lg:col-span-2 rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] flex flex-col">
          <div className="flex items-center justify-between border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
              Sensor Health Summary
            </h2>
            <Link to="/monitoring" className="text-xs font-medium text-[#315B4B] hover:underline">
              All 15 channels
            </Link>
          </div>
          {latestObservation ? (
            <div className="flex-1 divide-y divide-[#DDE2DC] text-xs">
              {ANALOGUE_SENSORS.map((s) => (
                <div key={s.key} className="flex items-center justify-between px-4 py-2">
                  <div>
                    <span className="font-mono font-medium text-[#202923]">{s.key}</span>
                    <span className="ml-2 text-[#69736D] hidden sm:inline">{s.desc}</span>
                  </div>
                  <span className="font-mono font-medium tabular-nums text-[#202923]">
                    {formatNumber(latestObservation[s.key], s.precision)} {s.unit}
                  </span>
                </div>
              ))}
              <div className="bg-[#F9FAF8] px-4 py-2.5 flex flex-wrap gap-1.5">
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
            <div className="flex-1 flex items-center justify-center p-6 text-xs text-[#69736D] text-center">
              Latest sensor readings will appear once telemetry is submitted to the backend.
            </div>
          )}
        </section>
      </div>

      {/* Recent Prediction History */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-medium text-[#202923]">Recent Prediction History</h2>
          <span className="text-xs font-mono text-[#69736D]">
            Showing {Math.min(history.length, 10)} of {history.length} buffered records
          </span>
        </div>
        <PredictionHistoryTable predictions={history} maxRows={10} />
      </section>
    </div>
  )
}
