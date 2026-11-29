import React from 'react'

const VARIANTS = {
  normal: 'bg-[#EEF5F0] text-[#47785C] border-[#C6D9CD]',
  danger: 'bg-[#FBF0EE] text-[#B5473C] border-[#E5BFBA]',
  warning: 'bg-[#FBF6EB] text-[#9A6E26] border-[#E4D1AE]',
  info: 'bg-[#EEF3F0] text-[#315B4B] border-[#C3D1CB]',
  neutral: 'bg-[#F4F5F2] text-[#69736D] border-[#DDE2DC]',
}

export default function StatusBadge({ variant = 'neutral', dot = false, children, className = '' }) {
  const style = VARIANTS[variant] || VARIANTS.neutral
  const dotColor =
    variant === 'normal'
      ? 'bg-[#47785C]'
      : variant === 'danger'
      ? 'bg-[#B5473C]'
      : variant === 'warning'
      ? 'bg-[#B98532]'
      : variant === 'info'
      ? 'bg-[#315B4B]'
      : 'bg-[#69736D]'

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-[2px] border px-2 py-0.5 text-[11px] font-medium tracking-wide uppercase ${style} ${className}`}
    >
      {dot && <span className={`h-1.5 w-1.5 rounded-full ${dotColor}`} />}
      {children}
    </span>
  )
}
