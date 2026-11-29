import React from 'react'
import { Pause, Play, RotateCcw } from 'lucide-react'
import StatusBadge from './StatusBadge'
import { useMetroGuard } from '../hooks/useMetroGuard'
import { formatTimestamp } from '../utils/sensors'

const SPEEDS = [
  { label: '0.5×', ms: 600 },
  { label: '1×', ms: 300 },
  { label: '2×', ms: 150 },
  { label: '4×', ms: 75 },
]

export default function ReplayControlPanel({
  selectedScenarioId,
  onSelectScenario,
  resetBeforeReplay,
  onToggleResetBeforeReplay,
}) {
  const {
    backendStatus,
    latestObservation,
    latestPrediction,
    replayState,
    scenarios,
    startHistoricalReplay,
    pauseReplay,
    setReplaySpeed,
    resetAll,
  } = useMetroGuard()

  const selectedScenario =
    scenarios.find((s) => s.id === selectedScenarioId) || scenarios[0]
  const totalRows =
    replayState.scenarioId === selectedScenario.id && replayState.totalRows > 0
      ? replayState.totalRows
      : selectedScenario.observations.length
  const progressPct =
    totalRows > 0 ? Math.min(100, Math.round((replayState.currentIndex / totalRows) * 100)) : 0
  const isOffline = backendStatus.online !== true
  const canResume = replayState.paused && replayState.scenarioId === selectedScenario.id

  return (
    <section
      className="rounded-[3px] border"
      style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
    >
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
        style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
      >
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
            Historical Dataset Simulation Console
          </h2>
          <StatusBadge
            variant={replayState.active ? 'warning' : replayState.paused ? 'info' : 'neutral'}
            dot
            pulse={replayState.active}
          >
            {replayState.active
              ? 'HISTORICAL REPLAY · RUNNING'
              : replayState.paused
              ? 'HISTORICAL REPLAY · PAUSED'
              : replayState.completed
              ? 'HISTORICAL REPLAY · COMPLETE'
              : 'HISTORICAL REPLAY · READY'}
          </StatusBadge>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs font-mono" style={{ color: 'var(--text-muted)' }}>
          <span>
            Timestamp: <strong style={{ color: 'var(--text-ink)' }}>{formatTimestamp(latestObservation?.timestamp)}</strong>
          </span>
          {latestPrediction && (
            <StatusBadge variant={latestPrediction.has_sufficient_history ? 'normal' : 'warning'}>
              Window {latestPrediction.window_observations}/{latestPrediction.min_history_required}
            </StatusBadge>
          )}
        </div>
      </div>

      <div className="p-4 space-y-4">
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2 space-y-1.5">
            <label
              htmlFor="scenario-select"
              className="block text-[11px] font-medium uppercase tracking-wider"
              style={{ color: 'var(--text-muted)' }}
            >
              Historical MetroPT-3 Sequence
            </label>
            <select
              id="scenario-select"
              value={selectedScenarioId}
              disabled={replayState.active}
              onChange={(e) => onSelectScenario(e.target.value)}
              className="w-full rounded-[2px] border px-3 py-1.5 text-xs focus:outline-none disabled:opacity-60"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--text-ink)',
              }}
            >
              {scenarios.map((sc) => (
                <option key={sc.id} value={sc.id}>
                  {sc.name} ({sc.observations.length} rows)
                </option>
              ))}
            </select>
            <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
              {selectedScenario.description}
            </p>
          </div>

          <div className="space-y-2.5">
            <div>
              <span
                className="block text-[11px] font-medium uppercase tracking-wider mb-1"
                style={{ color: 'var(--text-muted)' }}
              >
                Playback Speed
              </span>
              <div
                className="inline-flex rounded-[2px] border"
                style={{ borderColor: 'var(--border-hairline)', backgroundColor: 'var(--bg-surface)' }}
              >
                {SPEEDS.map((sp, idx) => {
                  const active = replayState.speedMs === sp.ms
                  return (
                    <button
                      key={sp.ms}
                      type="button"
                      onClick={() => setReplaySpeed(sp.ms)}
                      className={`px-2.5 py-1 text-xs font-mono font-medium transition-colors ${
                        idx > 0 ? 'border-l' : ''
                      }`}
                      style={{
                        borderColor: 'var(--border-hairline)',
                        backgroundColor: active ? 'var(--accent-primary)' : 'transparent',
                        color: active ? '#FFFFFF' : 'var(--text-ink)',
                      }}
                    >
                      {sp.label}
                    </button>
                  )
                })}
              </div>
            </div>

            <label className="flex items-center gap-2 text-xs cursor-pointer" style={{ color: 'var(--text-ink)' }}>
              <input
                type="checkbox"
                checked={resetBeforeReplay}
                disabled={replayState.active || canResume}
                onChange={(e) => onToggleResetBeforeReplay(e.target.checked)}
                className="rounded-[2px]"
              />
              <span>Call POST /api/reset before new run</span>
            </label>
          </div>
        </div>

        {/* Progress Bar */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs font-mono" style={{ color: 'var(--text-muted)' }}>
            <span>{replayState.statusNote}</span>
            <span>
              {replayState.currentIndex}/{totalRows} ({progressPct}%)
            </span>
          </div>
          <div
            className="h-2 w-full overflow-hidden rounded-[2px] border"
            style={{ backgroundColor: 'var(--bg-canvas)', borderColor: 'var(--border-hairline)' }}
          >
            <div
              className="h-full transition-all duration-150"
              style={{ width: `${progressPct}%`, backgroundColor: 'var(--accent-primary)' }}
            />
          </div>
        </div>

        {/* Play / Pause / Reset Action Row */}
        <div
          className="flex flex-wrap items-center gap-2 border-t pt-3"
          style={{ borderColor: 'var(--border-hairline)' }}
        >
          <button
            type="button"
            onClick={() =>
              startHistoricalReplay(selectedScenarioId, {
                speedMs: replayState.speedMs,
                resetFirst: resetBeforeReplay,
              })
            }
            disabled={isOffline || replayState.active}
            className="inline-flex items-center gap-1.5 rounded-[2px] px-3.5 py-1.5 text-xs font-medium text-white transition-transform active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50"
            style={{ backgroundColor: 'var(--accent-primary)' }}
          >
            <Play className="h-3.5 w-3.5" />
            <span>{canResume ? 'Resume' : 'Play'}</span>
          </button>

          <button
            type="button"
            onClick={pauseReplay}
            disabled={!replayState.active}
            className="inline-flex items-center gap-1.5 rounded-[2px] border px-3.5 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40"
            style={{
              backgroundColor: 'var(--state-warning-bg)',
              borderColor: 'var(--state-warning-border)',
              color: 'var(--state-warning-text)',
            }}
          >
            <Pause className="h-3.5 w-3.5" />
            <span>Pause</span>
          </button>

          <button
            type="button"
            onClick={resetAll}
            disabled={isOffline}
            className="inline-flex items-center gap-1.5 rounded-[2px] border px-3.5 py-1.5 text-xs font-medium transition-colors disabled:opacity-40"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--text-ink)',
            }}
          >
            <RotateCcw className="h-3.5 w-3.5" style={{ color: 'var(--text-muted)' }} />
            <span>Reset</span>
          </button>
        </div>
      </div>
    </section>
  )
}
