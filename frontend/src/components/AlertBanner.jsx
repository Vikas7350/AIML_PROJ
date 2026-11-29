import React from 'react'
import { AlertTriangle, CheckCircle2, Info, XCircle } from 'lucide-react'

const LEFT_BAR = {
  error: { accent: 'var(--state-failure)', icon: XCircle },
  warning: { accent: 'var(--state-warning)', icon: AlertTriangle },
  info: { accent: 'var(--accent-primary)', icon: Info },
  success: { accent: 'var(--state-normal)', icon: CheckCircle2 },
}

export default function AlertBanner({ type = 'info', title, children, action, className = '' }) {
  const cfg = LEFT_BAR[type] || LEFT_BAR.info
  const Icon = cfg.icon

  return (
    <div
      className={`rounded-[3px] border px-4 py-3 text-sm transition-colors duration-200 ${className}`}
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderColor: 'var(--border-hairline)',
        borderLeftWidth: '3px',
        borderLeftColor: cfg.accent,
        color: 'var(--text-ink)',
      }}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-2.5 flex-1 min-w-0">
          <Icon className="h-4 w-4 mt-0.5 shrink-0" style={{ color: cfg.accent }} />
          <div className="space-y-1 flex-1 min-w-0">
            {title && (
              <div className="text-xs font-semibold uppercase tracking-wider" style={{ color: cfg.accent }}>
                {title}
              </div>
            )}
            {children && (
              <div className="text-xs leading-relaxed" style={{ color: 'var(--text-ink)' }}>
                {children}
              </div>
            )}
          </div>
        </div>
        {action && <div className="shrink-0">{action}</div>}
      </div>
    </div>
  )
}
