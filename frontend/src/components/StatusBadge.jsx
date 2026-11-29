import React from 'react'

const VARIANTS = {
  normal: {
    bg: 'var(--state-normal-bg)',
    color: 'var(--state-normal)',
    border: 'var(--state-normal-border)',
    dot: 'var(--state-normal)',
  },
  danger: {
    bg: 'var(--state-failure-bg)',
    color: 'var(--state-failure)',
    border: 'var(--state-failure-border)',
    dot: 'var(--state-failure)',
  },
  warning: {
    bg: 'var(--state-warning-bg)',
    color: 'var(--state-warning-text)',
    border: 'var(--state-warning-border)',
    dot: 'var(--state-warning)',
  },
  info: {
    bg: 'var(--accent-tint)',
    color: 'var(--accent-primary)',
    border: 'var(--border-hairline)',
    dot: 'var(--accent-primary)',
  },
  neutral: {
    bg: 'var(--bg-subtle)',
    color: 'var(--text-muted)',
    border: 'var(--border-hairline)',
    dot: 'var(--text-muted)',
  },
}

export default function StatusBadge({
  variant = 'neutral',
  dot = false,
  pulse = false,
  children,
  className = '',
}) {
  const s = VARIANTS[variant] || VARIANTS.neutral
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-[2px] border px-2 py-0.5 text-[11px] font-medium tracking-wide uppercase transition-colors duration-200 ${className}`}
      style={{
        backgroundColor: s.bg,
        color: s.color,
        borderColor: s.border,
      }}
    >
      {dot && (
        <span
          className={`h-1.5 w-1.5 rounded-full ${pulse ? 'mg-status-pulse' : ''}`}
          style={{ backgroundColor: s.dot }}
        />
      )}
      {children}
    </span>
  )
}
