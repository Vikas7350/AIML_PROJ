import React from 'react'

const STYLES = {
  error: 'border-[#DDE2DC] border-l-[3px] border-l-[#B5473C] bg-[#FFFFFF] text-[#202923]',
  warning: 'border-[#DDE2DC] border-l-[3px] border-l-[#B98532] bg-[#FFFFFF] text-[#202923]',
  info: 'border-[#DDE2DC] border-l-[3px] border-l-[#315B4B] bg-[#FFFFFF] text-[#202923]',
  success: 'border-[#DDE2DC] border-l-[3px] border-l-[#47785C] bg-[#FFFFFF] text-[#202923]',
}

const TITLE_COLORS = {
  error: 'text-[#B5473C]',
  warning: 'text-[#9A6E26]',
  info: 'text-[#315B4B]',
  success: 'text-[#47785C]',
}

export default function AlertBanner({ type = 'info', title, children, action, className = '' }) {
  const box = STYLES[type] || STYLES.info
  const titleColor = TITLE_COLORS[type] || TITLE_COLORS.info

  return (
    <div className={`rounded-[3px] border px-4 py-3 text-sm ${box} ${className}`}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex-1 min-w-0 space-y-1">
          {title && <div className={`text-xs font-semibold uppercase tracking-wider ${titleColor}`}>{title}</div>}
          {children && <div className="text-xs leading-relaxed text-[#202923]">{children}</div>}
        </div>
        {action && <div className="shrink-0">{action}</div>}
      </div>
    </div>
  )
}
