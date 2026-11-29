import React from 'react'

export default function MetricCard({
  label,
  value,
  subvalue,
  badge,
  state = 'default',
  className = '',
}) {
  const valueColor =
    state === 'danger'
      ? 'var(--state-failure)'
      : state === 'warning'
      ? 'var(--state-warning-text)'
      : state === 'normal'
      ? 'var(--state-normal)'
      : 'var(--text-ink)'

  return (
    <div
      className={`p-4 transition-colors duration-200 ${className}`}
      style={{ backgroundColor: 'var(--bg-surface)' }}
    >
      <div className="text-[11px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
        {label}
      </div>
      <div className="mt-1.5 flex items-baseline gap-2 flex-wrap">
        <span
          className="text-xl font-semibold tracking-tight tabular-nums font-mono transition-colors duration-200"
          style={{ color: valueColor }}
        >
          {value}
        </span>
        {badge}
      </div>
      {subvalue && (
        <p className="mt-1.5 text-xs leading-relaxed" style={{ color: 'var(--text-muted)' }}>
          {subvalue}
        </p>
      )}
    </div>
  )
}
