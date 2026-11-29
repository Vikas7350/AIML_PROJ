import React, { useState } from 'react'
import { NavLink } from 'react-router-dom'
import { Menu, RotateCcw, X } from 'lucide-react'
import { useMetroGuard } from '../hooks/useMetroGuard'
import { API_BASE_URL } from '../services/api'
import AlertBanner from '../components/AlertBanner'
import StatusBadge from '../components/StatusBadge'

const NAV_ITEMS = [
  { to: '/', label: 'Overview' },
  { to: '/monitoring', label: 'Live Monitoring' },
  { to: '/failure-detection', label: 'Failure Detection' },
  { to: '/rul-estimation', label: 'RUL Estimation' },
  { to: '/analytics', label: 'Analytics' },
  { to: '/model-performance', label: 'Model Performance' },
]

export default function DashboardLayout({ children }) {
  const [mobileOpen, setMobileOpen] = useState(false)
  const {
    backendStatus,
    replayState,
    apiError,
    clearApiError,
    refreshBackendStatus,
    resetAll,
  } = useMetroGuard()

  const navLinkClass = ({ isActive }) =>
    `block border-l-2 px-3.5 py-2 text-sm transition-colors ${
      isActive
        ? 'border-[#315B4B] bg-[#F4F5F2] font-medium text-[#202923]'
        : 'border-transparent text-[#69736D] hover:bg-[#F9FAF8] hover:text-[#202923]'
    }`

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between bg-[#FFFFFF] border-r border-[#DDE2DC]">
      <div>
        <div className="border-b border-[#DDE2DC] px-5 py-4">
          <div className="text-base font-semibold tracking-tight text-[#202923]">MetroGuard AI</div>
          <div className="text-xs text-[#69736D] mt-0.5">Predictive Maintenance System</div>
        </div>

        <nav className="py-3 space-y-0.5" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === '/'}
              className={navLinkClass}
              onClick={() => setMobileOpen(false)}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </div>

      {/* Bottom Backend / System Status */}
      <div className="border-t border-[#DDE2DC] bg-[#F9FAF8] p-4 space-y-2 text-xs">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-[#69736D]">
          System Status
        </div>
        <div className="flex items-center justify-between">
          <span className="text-[#69736D]">Backend</span>
          <StatusBadge
            variant={
              backendStatus.online === true
                ? 'normal'
                : backendStatus.online === false
                ? 'danger'
                : 'neutral'
            }
            dot
          >
            {backendStatus.online === true
              ? 'Connected'
              : backendStatus.online === false
              ? 'Unavailable'
              : 'Checking'}
          </StatusBadge>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-[#69736D]">Models</span>
          <span className="font-mono text-[11px] text-[#202923]">
            {backendStatus.health?.models_ready ? 'Ready (2/2)' : backendStatus.online ? 'Degraded' : '—'}
          </span>
        </div>
        <div className="truncate font-mono text-[11px] text-[#69736D] pt-1 border-t border-[#DDE2DC]" title={API_BASE_URL || 'Not configured'}>
          {API_BASE_URL || 'Not configured'}
        </div>
      </div>
    </div>
  )

  return (
    <div className="min-h-screen bg-[#F4F5F2] text-[#202923] flex">
      {/* Desktop Fixed Sidebar */}
      <aside className="hidden lg:block lg:w-60 lg:shrink-0 lg:sticky lg:top-0 lg:h-screen">
        {sidebarContent}
      </aside>

      {/* Mobile Collapsible Navigation */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-[#202923]/40" onClick={() => setMobileOpen(false)} />
          <div className="relative z-10 w-60 max-w-xs h-full">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-3.5 rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] p-1 text-[#69736D] hover:text-[#202923]"
              aria-label="Close navigation"
            >
              <X className="h-4 w-4" />
            </button>
            {sidebarContent}
          </div>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex flex-1 flex-col min-w-0">
        <header className="sticky top-0 z-30 border-b border-[#DDE2DC] bg-[#FFFFFF] px-4 py-2.5 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="rounded-[2px] border border-[#DDE2DC] bg-[#F9FAF8] p-1.5 text-[#202923] lg:hidden"
                aria-label="Open navigation"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div className="flex items-center gap-2 text-xs text-[#69736D]">
                <span className="font-medium text-[#202923]">UCI MetroPT-3 Compressor Unit</span>
                <span className="hidden sm:inline">·</span>
                <span className="hidden sm:inline font-mono">10s nominal · 30-row window · 60s gap reset</span>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {replayState.active && (
                <StatusBadge variant="warning" dot>
                  HISTORICAL REPLAY ({replayState.currentIndex}/{replayState.totalRows})
                </StatusBadge>
              )}

              <button
                type="button"
                onClick={() => refreshBackendStatus({ syncHistory: true })}
                disabled={backendStatus.checking}
                className="rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2.5 py-1 text-xs font-medium text-[#202923] hover:bg-[#F4F5F2] disabled:opacity-50"
              >
                {backendStatus.checking ? 'Checking...' : 'Check Status'}
              </button>

              <button
                type="button"
                onClick={resetAll}
                className="inline-flex items-center gap-1.5 rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2.5 py-1 text-xs font-medium text-[#202923] hover:bg-[#F4F5F2]"
                title="Reset backend rolling buffer and history"
              >
                <RotateCcw className="h-3 w-3 text-[#69736D]" />
                <span>Reset State</span>
              </button>
            </div>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 space-y-6 max-w-7xl w-full mx-auto">
          {backendStatus.online === false && (
            <AlertBanner
              type="error"
              title="FastAPI Backend Unavailable"
              action={
                <button
                  type="button"
                  onClick={() => refreshBackendStatus({ syncHistory: true })}
                  className="rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2.5 py-1 text-xs font-medium text-[#202923] hover:bg-[#F4F5F2]"
                >
                  Retry
                </button>
              }
            >
              {backendStatus.error} Expected server at <code className="font-mono">{API_BASE_URL || '(unconfigured VITE_API_BASE_URL)'}</code>. No fallback or synthetic predictions are displayed while offline.
            </AlertBanner>
          )}

          {backendStatus.online === true && !backendStatus.health?.models_ready && (
            <AlertBanner type="warning" title="Backend Connected — Models Degraded">
              {backendStatus.error || 'One or more exported model artifacts are not ready.'}
            </AlertBanner>
          )}

          {apiError && (
            <AlertBanner
              type="error"
              title="API Request Failed"
              action={
                <button
                  type="button"
                  onClick={clearApiError}
                  className="rounded-[2px] border border-[#DDE2DC] bg-[#FFFFFF] px-2 py-0.5 text-xs font-medium text-[#202923] hover:bg-[#F4F5F2]"
                >
                  Dismiss
                </button>
              }
            >
              {apiError}
            </AlertBanner>
          )}

          {children}
        </main>

        <footer className="border-t border-[#DDE2DC] bg-[#FFFFFF] px-6 py-2.5 text-xs text-[#69736D] flex flex-wrap items-center justify-between gap-2">
          <span>MetroGuard AI — Decision-support diagnostics only. Hardware interlocks retain safety authority.</span>
          <span className="font-mono">Classifier: XGBoost (thresh 0.008338) · Companion RUL: DecisionTree (0–12 h)</span>
        </footer>
      </div>
    </div>
  )
}
