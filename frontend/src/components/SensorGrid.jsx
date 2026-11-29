import React from 'react'
import { ANALOGUE_SENSORS, DIGITAL_SENSORS, formatNumber, formatTimestamp } from '../utils/sensors'
import StatusBadge from './StatusBadge'

function Sparkline({ values }) {
  if (!values || values.length < 2) {
    return (
      <span className="text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
        —
      </span>
    )
  }
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = max - min || 1
  const w = 96
  const h = 24
  const points = values
    .map((v, idx) => {
      const x = (idx / (values.length - 1)) * w
      const y = h - ((v - min) / span) * (h - 4) - 2
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')

  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} className="overflow-visible" aria-hidden="true">
      <polyline fill="none" stroke="var(--accent-primary)" strokeWidth="1.5" points={points} />
    </svg>
  )
}

export default function SensorGrid({ observation, stream = [] }) {
  if (!observation) {
    return (
      <div
        className="rounded-[3px] border px-5 py-6 text-center text-xs"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-hairline)',
          color: 'var(--text-muted)',
        }}
      >
        No sensor readings ingested yet. Press <strong>Play</strong> in Historical Simulation or submit telemetry to populate all 15 channels.
      </div>
    )
  }

  const tsText = formatTimestamp(observation.timestamp)
  const trailing = stream.slice(-24)

  return (
    <div className="space-y-4">
      <div
        className="rounded-[3px] border"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
      >
        <div
          className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2"
          style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
        >
          <span className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
            Analogue Telemetry Channels (7)
          </span>
          <span className="text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>
            Latest Timestamp: {tsText}
          </span>
        </div>
        <div
          className="grid grid-cols-1 divide-y sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 xl:grid-cols-7 xl:divide-x"
          style={{ borderColor: 'var(--border-hairline)' }}
        >
          {ANALOGUE_SENSORS.map((s) => {
            const historySeries = trailing
              .map((item) => Number(item.observation?.[s.key]))
              .filter((n) => !Number.isNaN(n))
            return (
              <div
                key={s.key}
                className="p-3.5 flex flex-col justify-between gap-2 border-b xl:border-b-0"
                style={{ borderColor: 'var(--border-hairline)' }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold" style={{ color: 'var(--text-ink)' }}>
                    {s.key}
                  </span>
                  <span className="text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>
                    {s.unit}
                  </span>
                </div>
                <div
                  className="text-lg font-semibold tabular-nums font-mono"
                  style={{ color: 'var(--text-ink)' }}
                >
                  {formatNumber(observation[s.key], s.precision)}
                </div>
                <div className="flex items-center justify-between gap-2 pt-1">
                  <Sparkline values={historySeries} />
                </div>
                <div className="text-[11px] truncate" style={{ color: 'var(--text-muted)' }} title={s.desc}>
                  {s.desc}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      <div
        className="rounded-[3px] border"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
      >
        <div
          className="border-b px-4 py-2"
          style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
        >
          <span className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
            Digital Control &amp; Switch Signals (8)
          </span>
        </div>
        <div
          className="grid grid-cols-2 divide-x divide-y sm:grid-cols-4 lg:grid-cols-8 lg:divide-y-0"
          style={{ borderColor: 'var(--border-hairline)' }}
        >
          {DIGITAL_SENSORS.map((s) => {
            const active = Number(observation[s.key]) === 1
            const isAlarm = s.key === 'LPS' && active
            return (
              <div key={s.key} className="p-3 space-y-1.5" style={{ borderColor: 'var(--border-hairline)' }}>
                <div className="font-mono text-xs font-medium truncate" style={{ color: 'var(--text-ink)' }}>
                  {s.label}
                </div>
                <div>
                  <StatusBadge variant={isAlarm ? 'danger' : active ? 'normal' : 'neutral'} dot pulse={isAlarm}>
                    {active ? '1 · ON' : '0 · OFF'}
                  </StatusBadge>
                </div>
                <div className="text-[11px] truncate" style={{ color: 'var(--text-muted)' }} title={s.desc}>
                  {s.desc}
                </div>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
