import React from 'react'

export default function MetroGuardLogo({ size = 28, className = '' }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="MetroGuard AI Logo"
    >
      {/* Housing frame */}
      <rect
        x="2"
        y="2"
        width="28"
        height="28"
        rx="3"
        stroke="var(--accent-primary)"
        strokeWidth="1.75"
        fill="var(--bg-surface)"
      />
      {/* Pneumatic dial arc */}
      <path
        d="M8.5 18.5A7.5 7.5 0 0 1 23.5 18.5"
        stroke="var(--text-muted)"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      {/* Active pressure segment */}
      <path
        d="M8.5 18.5A7.5 7.5 0 0 1 19.8 12.1"
        stroke="var(--accent-primary)"
        strokeWidth="2"
        strokeLinecap="round"
      />
      {/* Gauge needle */}
      <line
        x1="16"
        y1="18.5"
        x2="20.4"
        y2="13.2"
        stroke="var(--accent-primary)"
        strokeWidth="1.75"
        strokeLinecap="round"
      />
      <circle cx="16" cy="18.5" r="1.75" fill="var(--accent-primary)" />
      {/* Railway sleeper / rail track bar */}
      <line
        x1="7"
        y1="24"
        x2="25"
        y2="24"
        stroke="var(--text-ink)"
        strokeWidth="1.75"
        strokeLinecap="round"
      />
      <line x1="10.5" y1="22.5" x2="10.5" y2="25.5" stroke="var(--text-muted)" strokeWidth="1.4" />
      <line x1="16" y1="22.5" x2="16" y2="25.5" stroke="var(--text-muted)" strokeWidth="1.4" />
      <line x1="21.5" y1="22.5" x2="21.5" y2="25.5" stroke="var(--text-muted)" strokeWidth="1.4" />
    </svg>
  )
}
