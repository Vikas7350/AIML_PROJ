import React from 'react'
import { formatNumber, formatProbability, formatTimestamp } from '../utils/sensors'
import StatusBadge from './StatusBadge'

export default function PredictionHistoryTable({ predictions = [], maxRows = 15 }) {
  const rows = predictions.slice(0, maxRows)

  if (rows.length === 0) {
    return (
      <div
        className="rounded-[3px] border px-4 py-6 text-center text-xs"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-hairline)',
          color: 'var(--text-muted)',
        }}
      >
        No predictions recorded in backend memory yet.
      </div>
    )
  }

  return (
    <div
      className="overflow-x-auto rounded-[3px] border"
      style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
    >
      <table className="min-w-full divide-y text-left text-xs" style={{ borderColor: 'var(--border-hairline)' }}>
        <thead
          className="uppercase tracking-wider text-[11px]"
          style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-muted)' }}
        >
          <tr>
            <th className="px-3.5 py-2.5 font-medium">Timestamp</th>
            <th className="px-3.5 py-2.5 font-medium">Classification</th>
            <th className="px-3.5 py-2.5 font-medium">Failure Prob</th>
            <th className="px-3.5 py-2.5 font-medium">Advisory RUL</th>
            <th className="px-3.5 py-2.5 font-medium">Window</th>
            <th className="px-3.5 py-2.5 font-medium">Gap Reset</th>
          </tr>
        </thead>
        <tbody className="divide-y" style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-ink)' }}>
          {rows.map((row, idx) => {
            const isFailure = row.predicted_failure_state === 1
            return (
              <tr key={`${row.timestamp}-${idx}`} className="transition-colors hover:opacity-90">
                <td className="whitespace-nowrap px-3.5 py-2 font-mono">{formatTimestamp(row.timestamp)}</td>
                <td className="whitespace-nowrap px-3.5 py-2">
                  <StatusBadge variant={isFailure ? 'danger' : 'normal'} dot pulse={isFailure}>
                    {row.failure_status}
                  </StatusBadge>
                </td>
                <td className="whitespace-nowrap px-3.5 py-2 font-mono tabular-nums">
                  {formatProbability(row.failure_probability)}
                </td>
                <td className="whitespace-nowrap px-3.5 py-2 font-mono tabular-nums">
                  {formatNumber(row.rul_estimate_hours, 2)} h
                </td>
                <td className="whitespace-nowrap px-3.5 py-2 font-mono tabular-nums">
                  <span style={{ color: row.has_sufficient_history ? 'var(--state-normal)' : 'var(--state-warning-text)' }}>
                    {row.window_observations}/{row.min_history_required}
                  </span>
                </td>
                <td className="whitespace-nowrap px-3.5 py-2">
                  {row.gap_reset_triggered ? (
                    <StatusBadge variant="warning">RESET</StatusBadge>
                  ) : (
                    <span style={{ color: 'var(--text-muted)' }}>No</span>
                  )}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
