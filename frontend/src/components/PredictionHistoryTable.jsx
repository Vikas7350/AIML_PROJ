import React from 'react'
import { formatNumber, formatProbability, formatTimestamp } from '../utils/sensors'
import StatusBadge from './StatusBadge'

export default function PredictionHistoryTable({ predictions = [], maxRows = 15 }) {
  const rows = predictions.slice(0, maxRows)

  if (rows.length === 0) {
    return (
      <div className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] px-4 py-6 text-center text-xs text-[#69736D]">
        No predictions recorded in backend memory yet.
      </div>
    )
  }

  return (
    <div className="overflow-x-auto rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF]">
      <table className="min-w-full divide-y divide-[#DDE2DC] text-left text-xs">
        <thead className="bg-[#F9FAF8] text-[#69736D] uppercase tracking-wider text-[11px]">
          <tr>
            <th className="px-3.5 py-2.5 font-medium">Timestamp</th>
            <th className="px-3.5 py-2.5 font-medium">Classification</th>
            <th className="px-3.5 py-2.5 font-medium">Failure Prob</th>
            <th className="px-3.5 py-2.5 font-medium">Advisory RUL</th>
            <th className="px-3.5 py-2.5 font-medium">Window</th>
            <th className="px-3.5 py-2.5 font-medium">Gap Reset</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-[#DDE2DC] text-[#202923]">
          {rows.map((row, idx) => {
            const isFailure = row.predicted_failure_state === 1
            return (
              <tr key={`${row.timestamp}-${idx}`} className="hover:bg-[#F9FAF8]">
                <td className="whitespace-nowrap px-3.5 py-2 font-mono text-[#202923]">
                  {formatTimestamp(row.timestamp)}
                </td>
                <td className="whitespace-nowrap px-3.5 py-2">
                  <StatusBadge variant={isFailure ? 'danger' : 'normal'} dot>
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
                  <span className={row.has_sufficient_history ? 'text-[#47785C]' : 'text-[#9A6E26]'}>
                    {row.window_observations}/{row.min_history_required}
                  </span>
                </td>
                <td className="whitespace-nowrap px-3.5 py-2">
                  {row.gap_reset_triggered ? (
                    <StatusBadge variant="warning">RESET</StatusBadge>
                  ) : (
                    <span className="text-[#69736D]">No</span>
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
