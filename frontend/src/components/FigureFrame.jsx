import React, { useState } from 'react'
import { Maximize2, X } from 'lucide-react'

export default function FigureFrame({ src, title, caption }) {
  const [expanded, setExpanded] = useState(false)

  return (
    <>
      <div className="rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] overflow-hidden flex flex-col">
        <div className="flex items-center justify-between border-b border-[#DDE2DC] bg-[#F9FAF8] px-3.5 py-2">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[#202923] truncate pr-2">
            {title}
          </h4>
          <button
            type="button"
            onClick={() => setExpanded(true)}
            className="inline-flex items-center gap-1 rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2 py-0.5 text-[11px] font-medium text-[#202923] hover:bg-[#F4F5F2] shrink-0"
            title="Inspect full-resolution figure"
          >
            <Maximize2 className="h-3 w-3 text-[#69736D]" />
            <span>View</span>
          </button>
        </div>
        <div className="bg-[#FFFFFF] p-2.5 flex items-center justify-center">
          <img src={src} alt={title} className="max-h-72 w-full object-contain" loading="lazy" />
        </div>
        {caption && (
          <div className="border-t border-[#DDE2DC] px-3.5 py-2 text-xs text-[#69736D] leading-relaxed">
            {caption}
          </div>
        )}
      </div>

      {expanded && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#202923]/60 p-4"
          onClick={() => setExpanded(false)}
        >
          <div
            className="relative max-w-6xl w-full rounded-[3px] border border-[#DDE2DC] bg-[#FFFFFF] overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2.5">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#202923]">{title}</span>
              <button
                type="button"
                onClick={() => setExpanded(false)}
                className="rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] p-1 text-[#69736D] hover:text-[#202923]"
                aria-label="Close expanded figure"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="bg-[#FFFFFF] p-4 max-h-[82vh] overflow-auto flex justify-center">
              <img src={src} alt={title} className="max-w-full h-auto" />
            </div>
            {caption && (
              <div className="border-t border-[#DDE2DC] bg-[#F9FAF8] px-4 py-2 text-xs text-[#69736D]">{caption}</div>
            )}
          </div>
        </div>
      )}
    </>
  )
}
