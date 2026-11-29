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
    startHistoricalReplay,
    stopReplay,
    setReplaySpeed,
    submitObservation,
    resetAll,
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
    (telemetryStream.length > 0 && telemetryStream[telemetryStream.length - 1]?.sourceLabel === 'HISTORICAL_DEMO_REPLAY')

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DDE2DC] pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-lg font-medium text-[#202923]">Live Monitoring</h1>
            {isShowingReplayData && (
              <StatusBadge variant="warning" dot>
                HISTORICAL REPLAY
              </StatusBadge>
            )}
          </div>
          <p className="mt-1 text-xs text-[#69736D]">
            15-channel telemetry readout, causal rolling-window controls, and sequential dataset demonstration.
          </p>
        </div>

        {latestPrediction && (
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
            <span className="text-[#69736D]">Rolling Window:</span>
            <StatusBadge variant={latestPrediction.has_sufficient_history ? 'normal' : 'warning'}>
              {latestPrediction.window_observations}/{latestPrediction.min_history_required} OBS
            </StatusBadge>
            {latestPrediction.gap_reset_triggered && <StatusBadge variant="warning">GAP RESET</StatusBadge>}
          </div>
        )}
      </div>

      {/* Explicit Historical Replay Notice */}
      <AlertBanner type="info" title="HISTORICAL REPLAY WORKFLOW NOTICE">
        Dataset replay submits actual chronological records from the UCI MetroPT-3 test split in sequence. Values shown during replay represent <strong>historical demonstration telemetry</strong>, not live railway operations.
      </AlertBanner>

      {/* Historical Replay Controls */}
      <section className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
            Historical Replay Controls
          </h2>
          {replayState.totalRows > 0 && (
            <span className="text-xs font-mono text-[#69736D]">
              Step {replayState.currentIndex}/{replayState.totalRows} · {replayState.statusNote}
            </span>
          )}
        </div>

        <div className="p-4 space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="md:col-span-2 space-y-1.5">
              <label className="block text-[11px] font-medium uppercase tracking-wider text-[#69736D]">
                Historical Dataset Scenario
              </label>
              <select
                value={selectedScenarioId}
                disabled={replayState.active}
                onChange={(e) => setSelectedScenarioId(e.target.value)}
                className="w-full rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-3 py-1.5 text-xs text-[#202923] focus:border-[#315B4B] focus:outline-none disabled:bg-[#F9FAF8] disabled:text-[#69736D]"
              >
                {scenarios.map((sc) => (
                  <option key={sc.id} value={sc.id}>
                    {sc.name} ({sc.observations.length} rows)
                  </option>
                ))}
              </select>
              <p className="text-xs text-[#69736D]">{selectedScenario.description}</p>
            </div>

            <div className="space-y-2.5">
              <div>
                <label className="block text-[11px] font-medium uppercase tracking-wider text-[#69736D] mb-1">
                  Playback Interval
                </label>
                <select
                  value={replayState.speedMs}
                  onChange={(e) => setReplaySpeed(Number(e.target.value))}
                  className="w-full rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-3 py-1.5 text-xs text-[#202923] focus:border-[#315B4B] focus:outline-none"
                >
                  <option value={150}>150 ms / observation</option>
                  <option value={300}>300 ms / observation</option>
                  <option value={650}>650 ms / observation</option>
                </select>
              </div>
              <label className="flex items-center gap-2 text-xs text-[#202923] cursor-pointer">
                <input
                  type="checkbox"
                  checked={resetBeforeReplay}
                  disabled={replayState.active}
                  onChange={(e) => setResetBeforeReplay(e.target.checked)}
                  className="rounded-[2px] border-[#DDE2DC] text-[#315B4B] focus:ring-[#315B4B]"
                />
                <span>Call POST /api/reset before start</span>
              </label>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 border-t border-[#DDE2DC] pt-3">
            <button
              type="button"
              onClick={() => startHistoricalReplay(selectedScenarioId, { speedMs: replayState.speedMs, resetFirst: resetBeforeReplay })}
              disabled={isOffline || replayState.active}
              className="rounded-[2px] bg-[#315B4B] px-3.5 py-1.5 text-xs font-medium text-[#FFFFFF] hover:bg-[#274A3D] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Start
            </button>
            <button
              type="button"
              onClick={stopReplay}
              disabled={!replayState.active}
              className="rounded-[2px] border border-[#E4D1AE] bg-[#FBF6EB] px-3.5 py-1.5 text-xs font-medium text-[#9A6E26] hover:bg-[#F7EEDB] disabled:cursor-not-allowed disabled:opacity-40"
            >
              Stop
            </button>
            <button
              type="button"
              onClick={resetAll}
              disabled={isOffline}
              className="rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-3.5 py-1.5 text-xs font-medium text-[#202923] hover:bg-[#F4F5F2] disabled:opacity-40"
            >
              Reset
            </button>
          </div>
        </div>
      </section>

      {/* 15 Raw Sensor Readings */}
      <SensorGrid observation={latestObservation} stream={telemetryStream} />

      {/* Time-Series Engineering Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF]">
          <div className="flex items-center justify-between border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
              Pneumatic Pressure Channels
            </h3>
            <span className="text-[11px] font-mono text-[#69736D]">Unit: bar</span>
          </div>
          <div className="p-4">
            {chartData.length > 0 ? (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 6, right: 12, left: -6, bottom: 0 }}>
                    <CartesianGrid stroke="#E7EAE6" vertical={false} />
                    <XAxis dataKey="time" stroke="#69736D" tick={{ fontSize: 11 }} minTickGap={24} />
                    <YAxis stroke="#69736D" tick={{ fontSize: 11 }} unit=" bar" width={54} />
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
                    <Line type="monotone" dataKey="TP2" stroke="#315B4B" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                    <Line type="monotone" dataKey="TP3" stroke="#4A6B82" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                    <Line type="monotone" dataKey="Reservoirs" stroke="#69736D" dot={false} strokeWidth={1.4} isAnimationActive={false} />
                    <Line type="monotone" dataKey="DV_pressure" stroke="#B98532" dot={false} strokeWidth={1.5} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-64 items-center justify-center text-xs text-[#69736D]">
                Start replay or submit telemetry to display pressure lines.
              </div>
            )}
          </div>
        </section>

        <section className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF]">
          <div className="flex items-center justify-between border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
              Oil Temperature &amp; Motor Current
            </h3>
            <span className="text-[11px] font-mono text-[#69736D]">Units: °C / A</span>
          </div>
          <div className="p-4">
            {chartData.length > 0 ? (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 6, right: 8, left: -8, bottom: 0 }}>
                    <CartesianGrid stroke="#E7EAE6" vertical={false} />
                    <XAxis dataKey="time" stroke="#69736D" tick={{ fontSize: 11 }} minTickGap={24} />
                    <YAxis yAxisId="temp" stroke="#B98532" tick={{ fontSize: 11 }} unit="°C" width={48} />
                    <YAxis yAxisId="curr" orientation="right" stroke="#315B4B" tick={{ fontSize: 11 }} unit=" A" width={46} />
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
                      yAxisId="temp"
                      type="monotone"
                      dataKey="Oil_temperature"
                      name="Oil Temp (°C)"
                      stroke="#B98532"
                      dot={false}
                      strokeWidth={1.6}
                      isAnimationActive={false}
                    />
                    <Line
                      yAxisId="curr"
                      type="monotone"
                      dataKey="Motor_current"
                      name="Motor Current (A)"
                      stroke="#315B4B"
                      dot={false}
                      strokeWidth={1.6}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-64 items-center justify-center text-xs text-[#69736D]">
                Start replay or submit telemetry to display thermal and motor curves.
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Compact Single-Observation Manual Demonstration Input */}
      <section className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#202923]">
            Manual Telemetry Submission (Demonstration)
          </h3>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => loadPresetIntoForm(0)}
              className="rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2.5 py-1 text-xs text-[#202923] hover:bg-[#F4F5F2]"
            >
              Load Scenario Start
            </button>
            <button
              type="button"
              onClick={() => loadPresetIntoForm(selectedScenario.observations.length - 1)}
              className="rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2.5 py-1 text-xs text-[#202923] hover:bg-[#F4F5F2]"
            >
              Load Scenario End
            </button>
          </div>
        </div>

        <div className="p-4 space-y-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div>
              <label className="block text-[11px] font-medium uppercase tracking-wider text-[#69736D] mb-1">
                Timestamp (ISO-8601)
              </label>
              <input
                type="text"
                value={formObs.timestamp}
                onChange={(e) => handleFieldChange('timestamp', e.target.value)}
                className="w-full rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2.5 py-1.5 text-xs font-mono text-[#202923] focus:border-[#315B4B] focus:outline-none"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
            {ANALOGUE_SENSORS.map((s) => (
              <div key={s.key}>
                <label className="block text-[11px] font-mono text-[#69736D] mb-1">
                  {s.key} ({s.unit})
                </label>
                <input
                  type="number"
                  step="any"
                  value={formObs[s.key]}
                  onChange={(e) => handleFieldChange(s.key, e.target.value)}
                  className="w-full rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2.5 py-1.5 text-xs font-mono tabular-nums text-[#202923] focus:border-[#315B4B] focus:outline-none"
                />
              </div>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
            {DIGITAL_SENSORS.map((s) => (
              <div key={s.key}>
                <label className="block text-[11px] font-mono text-[#69736D] mb-1">{s.key}</label>
                <select
                  value={Number(formObs[s.key]) === 1 ? 1 : 0}
                  onChange={(e) => handleFieldChange(s.key, Number(e.target.value))}
                  className="w-full rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2 py-1.5 text-xs font-mono text-[#202923] focus:border-[#315B4B] focus:outline-none"
                >
                  <option value={0}>0</option>
                  <option value={1}>1</option>
                </select>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2.5 pt-1 border-t border-[#DDE2DC]">
            <button
              type="button"
              disabled={isOffline || submitting || replayState.active}
              onClick={() => handleManualSubmit(true)}
              className="rounded-[2px] bg-[#315B4B] px-3.5 py-1.5 text-xs font-medium text-[#FFFFFF] hover:bg-[#274A3D] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Submit to /api/predict
            </button>
            <button
              type="button"
              disabled={isOffline || submitting || replayState.active}
              onClick={() => handleManualSubmit(false)}
              className="rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-3.5 py-1.5 text-xs font-medium text-[#202923] hover:bg-[#F4F5F2] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Ingest Only (/api/sensor-data)
            </button>
            {manualResultNote && <span className="text-xs text-[#315B4B]">{manualResultNote}</span>}
          </div>

          {latestIngest && (
            <div className="rounded-[2px] border border-[#DDE2DC] bg-[#F9FAF8] p-3 text-xs space-y-1.5">
              <div className="font-medium text-[#202923]">
                Last /api/sensor-data Engineered Output (Window {latestIngest.window_observations}/30 · dt = {formatNumber(latestIngest.dt_seconds, 1)} s)
              </div>
              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 md:grid-cols-5 font-mono text-[11px] text-[#69736D]">
                {Object.entries(latestIngest.engineered_features).slice(15).map(([k, v]) => (
                  <div key={k} className="truncate">
                    <span className="text-[#202923]">{k}:</span> {formatNumber(v, 4)}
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
