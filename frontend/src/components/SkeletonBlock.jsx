import React from 'react'

export default function SkeletonBlock({ className = '' }) {
  return <div className={`mg-skeleton rounded-[2px] ${className}`} aria-hidden="true" />
}
