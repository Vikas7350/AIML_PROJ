import React, { useMemo } from 'react'
import StatusBadge from './StatusBadge'
import { formatProbability, formatTimestamp } from '../utils/sensors'

const HISTORICAL_EPISODES = [
  { id: 'F1', window: '2020-04-18 00:00 – 23:59', rows: '8,657', split: 'Train' },
  { id: 'F2', window: '2020-05-29 23:30 – 05-30 06:00', rows: '2,360', split: 'Train' },
  { id: 'F3', window: '2020-06-05 10:00 – 06-07 14:30', rows: '17,315', split: 'Val' },
  { id: 'F4', window: '2020-07-15 14:30 – 19:00', rows: '1,622', split: 'Test' },
]

export default function FailureEventTimeline({ history = [] }) {
  const events = useMemo(() => {
    if (!history || history.length === 0) return []
    const chronological = [...history].reverse()
    const items = []

    let prevState = null
    let prevSufficient = false

    chronological.forEach((row, idx) => {
      if (idx === 0) {
        items.push({
          timestamp: row.timestamp,
          type: 'SESSION_START',
          variant: 'neutral',
          title: 'Telemetry Stream Started',
          detail: `Window 1/${row.min_history_required} · State=${row.predicted_failure_state} (${formatProbability(row.failure_probability)})`,
        })
      }
      if (row.gap_reset_triggered) {
        items.push({
          timestamp: row.timestamp,
          type: 'GAP_RESET',
          variant: 'warning',
          title: 'Telemetry Gap > 60s · Buffer Reset',
          detail: row.history_note,
        })
      }
      if (!prevSufficient && row.has_sufficient_history) {
        items.push({
          timestamp: row.timestamp,
          type: 'WARMUP_COMPLETE',
          variant: 'info',
          title: '30-Observation Causal Window Ready',
          detail: 'Full 5-minute rolling statistics now active for classifier and regressor.',
        })
      }
      if (prevState !== null && row.predicted_failure_state !== prevState) {
        items.push({
          timestamp: row.timestamp,
          type: row.predicted_failure_state === 1 ? 'FAILURE_ONSET' : 'RECOVERY',
          variant: row.predicted_failure_state === 1 ? 'danger' : 'normal',
          title:
            row.predicted_failure_state === 1
              ? 'Active Air-Leak Stress Detected (0 -> 1)'
              : 'Returned Below Threshold (1 -> 0)',
          detail: `XGBoost prob ${formatProbability(row.failure_probability)} vs threshold ${(row.classification_threshold * 100).toFixed(3)}%`,
        })
      } else if (idx === 0 && row.predicted_failure_state === 1) {
        items.push({
          timestamp: row.timestamp,
          type: 'FAILURE_ACTIVE',
          variant: 'danger',
          title: 'Initial Sample Flagged Active Stress',
          detail: `XGBoost prob ${formatProbability(row.failure_probability)}`,
        })
      }

      prevState = row.predicted_failure_state
      prevSufficient = row.has_sufficient_history
    })

    return items.reverse().slice(0, 10)
  }, [history])

  return (
    <section
      className="rounded-[3px] border"
      style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
    >
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
        style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
      >
        <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
          Failure Event Timeline
        </h2>
        <span className="text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>
          Active Stream Transitions + MetroPT-3 Ground-Truth Episodes
        </span>
      </div>

      <div className="p-4 grid grid-cols-1 gap-5 lg:grid-cols-3">
        {/* Session Transition Timeline */}
        <div className="lg:col-span-2">
          {events.length > 0 ? (
            <ol className="relative border-l ml-2 space-y-3 pl-4" style={{ borderColor: 'var(--border-hairline)' }}>
              {events.map((ev, i) => (
                <li key={`${ev.timestamp}-${ev.type}-${i}`} className="relative">
                  <span
                    className="absolute -left-[21px] top-1.5 h-2.5 w-2.5 rounded-full border"
                    style={{
                      backgroundColor:
                        ev.variant === 'danger'
                          ? 'var(--state-failure)'
                          : ev.variant === 'warning'
                          ? 'var(--state-warning)'
                          : ev.variant === 'normal'
                          ? 'var(--state-normal)'
                          : 'var(--accent-primary)',
                      borderColor: 'var(--bg-surface)',
                    }}
                  />
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      {formatTimestamp(ev.timestamp)}
                    </span>
                    <StatusBadge variant={ev.variant}>{ev.type}</StatusBadge>
                    <span className="text-xs font-medium" style={{ color: 'var(--text-ink)' }}>
                      {ev.title}
                    </span>
                  </div>
                  <p className="mt-0.5 text-xs" style={{ color: 'var(--text-muted)' }}>
                    {ev.detail}
                  </p>
                </li>
              ))}
            </ol>
          ) : (
            <div className="flex h-full min-h-[120px] items-center justify-center text-xs" style={{ color: 'var(--text-muted)' }}>
              Start Historical Replay or submit telemetry to record chronological state transitions.
            </div>
          )}
        </div>

        {/* Documented UCI MetroPT-3 Episodes Reference */}
        <div
          className="rounded-[2px] border overflow-hidden"
          style={{ borderColor: 'var(--border-hairline)', backgroundColor: 'var(--bg-subtle)' }}
        >
          <div
            className="border-b px-3 py-2 text-[11px] font-semibold uppercase tracking-wider"
            style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-muted)' }}
          >
            UCI MetroPT-3 Documented Leaks (N = 4)
          </div>
          <div className="divide-y text-xs" style={{ borderColor: 'var(--border-hairline)' }}>
            {HISTORICAL_EPISODES.map((ep) => (
              <div key={ep.id} className="px-3 py-2 flex items-center justify-between gap-2">
                <div>
                  <span className="font-mono font-semibold" style={{ color: 'var(--text-ink)' }}>
                    {ep.id}
                  </span>
                  <span className="ml-2 font-mono text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    {ep.window}
                  </span>
                </div>
                <StatusBadge variant={ep.split === 'Test' ? 'danger' : 'neutral'}>{ep.split}</StatusBadge>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  )
}
