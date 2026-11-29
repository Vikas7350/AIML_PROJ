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
      ? 'text-[#B5473C]'
      : state === 'warning'
      ? 'text-[#B98532]'
      : state === 'normal'
      ? 'text-[#47785C]'
      : 'text-[#202923]'

  return (
    <div className={`bg-[#FFFFFF] p-4 ${className}`}>
      <div className="text-[11px] font-medium uppercase tracking-wider text-[#69736D]">{label}</div>
      <div className="mt-1.5 flex items-baseline gap-2 flex-wrap">
        <span className={`text-xl font-semibold tracking-tight tabular-nums font-mono ${valueColor}`}>
          {value}
        </span>
        {badge}
      </div>
      {subvalue && <p className="mt-1.5 text-xs text-[#69736D] leading-relaxed">{subvalue}</p>}
    </div>
  )
}
