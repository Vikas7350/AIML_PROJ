import React, { useState } from 'react'
import { Maximize2, X } from 'lucide-react'

export default function FigureFrame({ src, title, caption }) {
  const [expanded, setExpanded] = useState(false)

  return (
    <>
      <div
        className="rounded-[3px] border overflow-hidden flex flex-col"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
      >
        <div
          className="flex items-center justify-between border-b px-3.5 py-2"
          style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
        >
          <h4 className="text-[11px] font-semibold uppercase tracking-wider truncate pr-2" style={{ color: 'var(--text-ink)' }}>
            {title}
          </h4>
          <button
            type="button"
            onClick={() => setExpanded(true)}
            className="inline-flex items-center gap-1 rounded-[2px] border px-2 py-0.5 text-[11px] font-medium shrink-0 transition-colors"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--text-ink)',
            }}
            title="Inspect full-resolution figure"
          >
            <Maximize2 className="h-3 w-3" style={{ color: 'var(--text-muted)' }} />
            <span>View</span>
          </button>
        </div>
        <div className="bg-white p-2.5 flex items-center justify-center">
          <img src={src} alt={title} className="max-h-72 w-full object-contain" loading="lazy" />
        </div>
        {caption && (
          <div
            className="border-t px-3.5 py-2 text-xs leading-relaxed"
            style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-muted)' }}
          >
            {caption}
          </div>
        )}
      </div>

      {expanded && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          onClick={() => setExpanded(false)}
        >
          <div
            className="relative max-w-6xl w-full rounded-[3px] border overflow-hidden"
            style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
            onClick={(e) => e.stopPropagation()}
          >
            <div
              className="flex items-center justify-between border-b px-4 py-2.5"
              style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
            >
              <span className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
                {title}
              </span>
              <button
                type="button"
                onClick={() => setExpanded(false)}
                className="rounded-[2px] border p-1"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--text-muted)',
                }}
                aria-label="Close expanded figure"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="bg-white p-4 max-h-[82vh] overflow-auto flex justify-center">
              <img src={src} alt={title} className="max-w-full h-auto" />
            </div>
            {caption && (
              <div
                className="border-t px-4 py-2 text-xs"
                style={{
                  backgroundColor: 'var(--bg-subtle)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--text-muted)',
                }}
              >
                {caption}
              </div>
            )}
          </div>
        </div>
      )}
    </>
  )
}
