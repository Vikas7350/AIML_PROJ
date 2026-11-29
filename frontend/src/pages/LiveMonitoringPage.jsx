import React, { useMemo, useState } from 'react'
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
import ReplayControlPanel from '../components/ReplayControlPanel'
import SensorGrid from '../components/SensorGrid'
import StatusBadge from '../components/StatusBadge'
import { useMetroGuard } from '../hooks/useMetroGuard'
import { ANALOGUE_SENSORS, DIGITAL_SENSORS, formatNumber, formatTimestamp } from '../utils/sensors'

export default function LiveMonitoringPage() {
  const {
    backendStatus,
    telemetryStream,
    latestObservation,
    latestPrediction,
    latestIngest,
    submitting,
    replayState,
    scenarios,
    submitObservation,
  } = useMetroGuard()

  const [selectedScenarioId, setSelectedScenarioId] = useState(scenarios[0].id)
  const [resetBeforeReplay, setResetBeforeReplay] = useState(true)
  const [formObs, setFormObs] = useState(() => ({ ...scenarios[0].observations[0] }))
  const [manualResultNote, setManualResultNote] = useState(null)

  const selectedScenario = useMemo(
    () => scenarios.find((s) => s.id === selectedScenarioId) || scenarios[0],
    [scenarios, selectedScenarioId]
  )

  const chartData = useMemo(
    () =>
      telemetryStream.map((entry, idx) => ({
        step: idx + 1,
        time: formatTimestamp(entry.timestamp).slice(11),
        TP2: Number(entry.observation.TP2),
        TP3: Number(entry.observation.TP3),
        Reservoirs: Number(entry.observation.Reservoirs),
        DV_pressure: Number(entry.observation.DV_pressure),
        Oil_temperature: Number(entry.observation.Oil_temperature),
        Motor_current: Number(entry.observation.Motor_current),
      })),
    [telemetryStream]
  )

  const handleFieldChange = (key, rawVal) => {
    setFormObs((prev) => ({ ...prev, [key]: rawVal }))
  }

  const handleManualSubmit = async (predictMode) => {
    setManualResultNote(null)
    const payload = { timestamp: formObs.timestamp }
    for (const s of ANALOGUE_SENSORS) payload[s.key] = Number(formObs[s.key])
    for (const s of DIGITAL_SENSORS) payload[s.key] = Number(formObs[s.key])

    const res = await submitObservation(payload, {
      predict: predictMode,
      sourceLabel: 'MANUAL_FORM_INPUT',
    })

    if (res.ok) {
      setManualResultNote(
        predictMode
          ? `Prediction returned (${res.data.failure_status}, window ${res.data.window_observations}/${res.data.min_history_required}).`
          : `Ingested to /api/sensor-data (window ${res.data.window_observations}/${res.data.min_history_required}, dt=${res.data.dt_seconds}s).`
      )
    }
  }

  const loadPresetIntoForm = (obsIndex) => {
    const sample = selectedScenario.observations[obsIndex]
    if (sample) setFormObs({ ...sample })
  }

  const isOffline = backendStatus.online !== true
  const isShowingReplayData =
    replayState.active ||
    replayState.paused ||
    (telemetryStream.length > 0 && telemetryStream[telemetryStream.length - 1]?.sourceLabel === 'HISTORICAL_DEMO_REPLAY')

  return (
    <div className="space-y-6">
      <div
        className="flex flex-wrap items-end justify-between gap-4 border-b pb-4"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-lg font-medium" style={{ color: 'var(--text-ink)' }}>
              Live Monitoring
            </h1>
            {isShowingReplayData && (
              <StatusBadge variant="warning" dot pulse={replayState.active}>
                HISTORICAL REPLAY
              </StatusBadge>
            )}
          </div>
          <p className="mt-1 text-xs" style={{ color: 'var(--text-muted)' }}>
            Interactive APU schematic, 15-channel sensor telemetry, and sequential historical dataset simulation.
          </p>
        </div>

        {latestPrediction && (
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
            <span style={{ color: 'var(--text-muted)' }}>Rolling Window:</span>
            <StatusBadge variant={latestPrediction.has_sufficient_history ? 'normal' : 'warning'}>
              {latestPrediction.window_observations}/{latestPrediction.min_history_required} OBS
            </StatusBadge>
            {latestPrediction.gap_reset_triggered && <StatusBadge variant="warning">GAP RESET</StatusBadge>}
          </div>
        )}
      </div>

      {/* Explicit Historical Replay Notice */}
      <AlertBanner type="info" title="HISTORICAL REPLAY NOTICE">
        Simulation submits curated chronological records from the UCI MetroPT-3 dataset sequentially to the live FastAPI backend. Telemetry displayed during replay represents <strong>historical demonstration records</strong>, not live railway train telemetry.
      </AlertBanner>

      {/* Play / Pause / Reset / Speed Controls */}
      <ReplayControlPanel
        selectedScenarioId={selectedScenarioId}
        onSelectScenario={setSelectedScenarioId}
        resetBeforeReplay={resetBeforeReplay}
        onToggleResetBeforeReplay={setResetBeforeReplay}
      />

      {/* Interactive Compressor Schematic Visualization */}
      <CompressorSchematic observation={latestObservation} prediction={latestPrediction} />

      {/* 15 Raw Sensor Readings */}
      <SensorGrid observation={latestObservation} stream={telemetryStream} />

      {/* Time-Series Engineering Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section
          className="rounded-[3px] border"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <div
            className="flex items-center justify-between border-b px-4 py-2.5"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
          >
            <h3 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
              Pneumatic Pressure Channels
            </h3>
            <span className="text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>
              Unit: bar
            </span>
          </div>
          <div className="p-4">
            {chartData.length > 0 ? (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 6, right: 12, left: -6, bottom: 0 }}>
                    <CartesianGrid stroke="var(--grid-line)" vertical={false} />
                    <XAxis dataKey="time" stroke="var(--text-muted)" tick={{ fontSize: 11 }} minTickGap={24} />
                    <YAxis stroke="var(--text-muted)" tick={{ fontSize: 11 }} unit=" bar" width={54} />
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
                    <Line type="monotone" dataKey="TP2" stroke="var(--accent-primary)" dot={false} strokeWidth={1.6} animationDuration={200} />
                    <Line type="monotone" dataKey="TP3" stroke="#4A6B82" dot={false} strokeWidth={1.6} animationDuration={200} />
                    <Line type="monotone" dataKey="Reservoirs" stroke="var(--text-muted)" dot={false} strokeWidth={1.4} animationDuration={200} />
                    <Line type="monotone" dataKey="DV_pressure" stroke="var(--state-warning)" dot={false} strokeWidth={1.5} animationDuration={200} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-64 items-center justify-center text-xs" style={{ color: 'var(--text-muted)' }}>
                Press Play or submit telemetry to plot pressure curves.
              </div>
            )}
          </div>
        </section>

        <section
          className="rounded-[3px] border"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <div
            className="flex items-center justify-between border-b px-4 py-2.5"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
          >
            <h3 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
              Oil Temperature &amp; Motor Current
            </h3>
            <span className="text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>
              Units: °C / A
            </span>
          </div>
          <div className="p-4">
            {chartData.length > 0 ? (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 6, right: 8, left: -8, bottom: 0 }}>
                    <CartesianGrid stroke="var(--grid-line)" vertical={false} />
                    <XAxis dataKey="time" stroke="var(--text-muted)" tick={{ fontSize: 11 }} minTickGap={24} />
                    <YAxis yAxisId="temp" stroke="var(--state-warning)" tick={{ fontSize: 11 }} unit="°C" width={48} />
                    <YAxis yAxisId="curr" orientation="right" stroke="var(--accent-primary)" tick={{ fontSize: 11 }} unit=" A" width={46} />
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
                      yAxisId="temp"
                      type="monotone"
                      dataKey="Oil_temperature"
                      name="Oil Temp (°C)"
                      stroke="var(--state-warning)"
                      dot={false}
                      strokeWidth={1.6}
                      animationDuration={200}
                    />
                    <Line
                      yAxisId="curr"
                      type="monotone"
                      dataKey="Motor_current"
                      name="Motor Current (A)"
                      stroke="var(--accent-primary)"
                      dot={false}
                      strokeWidth={1.6}
                      animationDuration={200}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-64 items-center justify-center text-xs" style={{ color: 'var(--text-muted)' }}>
                Press Play or submit telemetry to plot thermal and drive motor curves.
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Compact Single-Observation Manual Demonstration Input */}
      <section
        className="rounded-[3px] border"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
      >
        <div
          className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
          style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
        >
          <h3 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
            Manual Telemetry Submission (Single-Row Demonstration)
          </h3>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => loadPresetIntoForm(0)}
              className="rounded-[2px] border px-2.5 py-1 text-xs"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--text-ink)',
              }}
            >
              Load Scenario Start
            </button>
            <button
              type="button"
              onClick={() => loadPresetIntoForm(selectedScenario.observations.length - 1)}
              className="rounded-[2px] border px-2.5 py-1 text-xs"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--text-ink)',
              }}
            >
              Load Scenario End
            </button>
          </div>
        </div>

        <div className="p-4 space-y-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div>
              <label className="block text-[11px] font-medium uppercase tracking-wider mb-1" style={{ color: 'var(--text-muted)' }}>
                Timestamp (ISO-8601)
              </label>
              <input
                type="text"
                value={formObs.timestamp}
                onChange={(e) => handleFieldChange('timestamp', e.target.value)}
                className="w-full rounded-[2px] border px-2.5 py-1.5 text-xs font-mono focus:outline-none"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--text-ink)',
                }}
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
            {ANALOGUE_SENSORS.map((s) => (
              <div key={s.key}>
                <label className="block text-[11px] font-mono mb-1" style={{ color: 'var(--text-muted)' }}>
                  {s.key} ({s.unit})
                </label>
                <input
                  type="number"
                  step="any"
                  value={formObs[s.key]}
                  onChange={(e) => handleFieldChange(s.key, e.target.value)}
                  className="w-full rounded-[2px] border px-2.5 py-1.5 text-xs font-mono tabular-nums focus:outline-none"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-ink)',
                  }}
                />
              </div>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
            {DIGITAL_SENSORS.map((s) => (
              <div key={s.key}>
                <label className="block text-[11px] font-mono mb-1" style={{ color: 'var(--text-muted)' }}>
                  {s.key}
                </label>
                <select
                  value={Number(formObs[s.key]) === 1 ? 1 : 0}
                  onChange={(e) => handleFieldChange(s.key, Number(e.target.value))}
                  className="w-full rounded-[2px] border px-2 py-1.5 text-xs font-mono focus:outline-none"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-ink)',
                  }}
                >
                  <option value={0}>0</option>
                  <option value={1}>1</option>
                </select>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2.5 pt-2 border-t" style={{ borderColor: 'var(--border-hairline)' }}>
            <button
              type="button"
              disabled={isOffline || submitting || replayState.active}
              onClick={() => handleManualSubmit(true)}
              className="rounded-[2px] px-3.5 py-1.5 text-xs font-medium text-white disabled:cursor-not-allowed disabled:opacity-50"
              style={{ backgroundColor: 'var(--accent-primary)' }}
            >
              Submit to /api/predict
            </button>
            <button
              type="button"
              disabled={isOffline || submitting || replayState.active}
              onClick={() => handleManualSubmit(false)}
              className="rounded-[2px] border px-3.5 py-1.5 text-xs font-medium disabled:cursor-not-allowed disabled:opacity-50"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--text-ink)',
              }}
            >
              Ingest Only (/api/sensor-data)
            </button>
            {manualResultNote && (
              <span className="text-xs" style={{ color: 'var(--accent-primary)' }}>
                {manualResultNote}
              </span>
            )}
          </div>

          {latestIngest && (
            <div
              className="rounded-[2px] border p-3 text-xs space-y-1.5"
              style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
            >
              <div className="font-medium" style={{ color: 'var(--text-ink)' }}>
                Last /api/sensor-data Engineered Output (Window {latestIngest.window_observations}/30 · dt ={' '}
                {formatNumber(latestIngest.dt_seconds, 1)} s)
              </div>
              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 md:grid-cols-5 font-mono text-[11px]" style={{ color: 'var(--text-muted)' }}>
                {Object.entries(latestIngest.engineered_features).slice(15).map(([k, v]) => (
                  <div key={k} className="truncate">
                    <span style={{ color: 'var(--text-ink)' }}>{k}:</span> {formatNumber(v, 4)}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  )
}
