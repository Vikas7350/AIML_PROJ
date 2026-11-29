import React, { useState } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import {
  Activity,
  AlertOctagon,
  BarChart3,
  Clock,
  Cpu,
  LayoutDashboard,
  Menu,
  Moon,
  RotateCcw,
  Sun,
  TrainFront,
  X,
} from 'lucide-react'
import { useMetroGuard } from '../hooks/useMetroGuard'
import { API_BASE_URL } from '../services/api'
import AlertBanner from '../components/AlertBanner'
import MetroGuardLogo from '../components/MetroGuardLogo'
import SkeletonBlock from '../components/SkeletonBlock'
import StatusBadge from '../components/StatusBadge'

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/monitoring', label: 'Live Monitoring', icon: Activity },
  { to: '/failure-detection', label: 'Failure Detection', icon: AlertOctagon },
  { to: '/rul-estimation', label: 'RUL Estimation', icon: Clock },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/model-performance', label: 'Model Performance', icon: Cpu },
]

export default function DashboardLayout({ children }) {
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()
  const {
    theme,
    toggleTheme,
    backendStatus,
    replayState,
    apiError,
    clearApiError,
    refreshBackendStatus,
    resetAll,
  } = useMetroGuard()

  const sidebarContent = (
    <div
      className="flex h-full flex-col justify-between border-r transition-colors duration-200"
      style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
    >
      <div>
        <div
          className="border-b px-4 py-4 flex items-center gap-3"
          style={{ borderColor: 'var(--border-hairline)' }}
        >
          <MetroGuardLogo size={30} className="shrink-0" />
          <div>
            <div className="text-sm font-semibold tracking-tight" style={{ color: 'var(--text-ink)' }}>
              MetroGuard AI
            </div>
            <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
              Predictive Maintenance System
            </div>
          </div>
        </div>

        <nav className="py-3 space-y-0.5" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                onClick={() => setMobileOpen(false)}
                className="block"
              >
                {({ isActive }) => (
                  <span
                    className="flex items-center gap-2.5 border-l-2 px-3.5 py-2 text-sm transition-colors duration-150"
                    style={{
                      borderLeftColor: isActive ? 'var(--accent-primary)' : 'transparent',
                      backgroundColor: isActive ? 'var(--bg-canvas)' : 'transparent',
                      color: isActive ? 'var(--text-ink)' : 'var(--text-muted)',
                      fontWeight: isActive ? 500 : 400,
                    }}
                  >
                    <Icon className="h-4 w-4 shrink-0" style={{ color: isActive ? 'var(--accent-primary)' : 'var(--text-muted)' }} />
                    <span>{item.label}</span>
                  </span>
                )}
              </NavLink>
            )
          })}
        </nav>
      </div>

      {/* Bottom Backend / System Status */}
      <div
        className="border-t p-4 space-y-2 text-xs"
        style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
      >
        <div className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
          System Status
        </div>
        <div className="flex items-center justify-between">
          <span style={{ color: 'var(--text-muted)' }}>Backend</span>
          <StatusBadge
            variant={
              backendStatus.online === true
                ? 'normal'
                : backendStatus.online === false
                ? 'danger'
                : 'neutral'
            }
            dot
            pulse={backendStatus.online === true}
          >
            {backendStatus.online === true
              ? 'Connected'
              : backendStatus.online === false
              ? 'Unavailable'
              : 'Checking'}
          </StatusBadge>
        </div>
        <div className="flex items-center justify-between">
          <span style={{ color: 'var(--text-muted)' }}>Models</span>
          <span className="font-mono text-[11px]" style={{ color: 'var(--text-ink)' }}>
            {backendStatus.checking && backendStatus.online === null ? (
              <SkeletonBlock className="h-3.5 w-16 inline-block" />
            ) : backendStatus.health?.models_ready ? (
              'Ready (2/2)'
            ) : backendStatus.online ? (
              'Degraded'
            ) : (
              '—'
            )}
          </span>
        </div>
        <div
          className="truncate font-mono text-[11px] pt-1.5 border-t"
          style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-muted)' }}
          title={API_BASE_URL || 'Not configured'}
        >
          {API_BASE_URL || 'Not configured'}
        </div>
      </div>
    </div>
  )

  return (
    <div className="min-h-screen flex transition-colors duration-200" style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--text-ink)' }}>
      {/* Desktop Fixed Sidebar */}
      <aside className="hidden lg:block lg:w-60 lg:shrink-0 lg:sticky lg:top-0 lg:h-screen">
        {sidebarContent}
      </aside>

      {/* Mobile Collapsible Navigation */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/45" onClick={() => setMobileOpen(false)} />
          <div className="relative z-10 w-60 max-w-xs h-full">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-3.5 rounded-[2px] border p-1"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--text-muted)',
              }}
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
        <header
          className="sticky top-0 z-30 border-b px-4 py-2.5 sm:px-6 transition-colors duration-200"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="rounded-[2px] border p-1.5 lg:hidden"
                style={{
                  backgroundColor: 'var(--bg-subtle)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--text-ink)',
                }}
                aria-label="Open navigation"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div className="flex items-center gap-2 text-xs" style={{ color: 'var(--text-muted)' }}>
                <TrainFront className="h-3.5 w-3.5 hidden sm:inline" style={{ color: 'var(--accent-primary)' }} />
                <span className="font-medium" style={{ color: 'var(--text-ink)' }}>
                  UCI MetroPT-3 Compressor Unit
                </span>
                <span className="hidden md:inline">·</span>
                <span className="hidden md:inline font-mono">10s nominal · 30-row window · 60s gap reset</span>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {replayState.active && (
                <StatusBadge variant="warning" dot pulse>
                  HISTORICAL REPLAY ({replayState.currentIndex}/{replayState.totalRows})
                </StatusBadge>
              )}

              <button
                type="button"
                onClick={toggleTheme}
                className="inline-flex items-center gap-1.5 rounded-[2px] border px-2.5 py-1 text-xs font-medium transition-colors"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--text-ink)',
                }}
                title="Switch between default industrial light and dark control-room theme"
              >
                {theme === 'dark' ? (
                  <>
                    <Sun className="h-3.5 w-3.5" style={{ color: 'var(--state-warning)' }} />
                    <span className="hidden sm:inline">Light</span>
                  </>
                ) : (
                  <>
                    <Moon className="h-3.5 w-3.5" style={{ color: 'var(--text-muted)' }} />
                    <span className="hidden sm:inline">Control Dark</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => refreshBackendStatus({ syncHistory: true })}
                disabled={backendStatus.checking}
                className="rounded-[2px] border px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-50"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--text-ink)',
                }}
              >
                {backendStatus.checking ? 'Checking...' : 'Check Status'}
              </button>

              <button
                type="button"
                onClick={resetAll}
                className="inline-flex items-center gap-1.5 rounded-[2px] border px-2.5 py-1 text-xs font-medium transition-colors"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--text-ink)',
                }}
                title="Reset backend rolling buffer and history"
              >
                <RotateCcw className="h-3 w-3" style={{ color: 'var(--text-muted)' }} />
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
                  className="rounded-[2px] border px-2.5 py-1 text-xs font-medium"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-ink)',
                  }}
                >
                  Retry
                </button>
              }
            >
              {backendStatus.error} Expected server at{' '}
              <code className="font-mono">{API_BASE_URL || '(unconfigured VITE_API_BASE_URL)'}</code>. No fallback or synthetic predictions are displayed while offline.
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
                  className="rounded-[2px] border px-2 py-0.5 text-xs font-medium"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-ink)',
                  }}
                >
                  Dismiss
                </button>
              }
            >
              {apiError}
            </AlertBanner>
          )}

          <div key={location.pathname} className="mg-page-enter space-y-6">
            {children}
          </div>
        </main>

        <footer
          className="border-t px-6 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2 transition-colors duration-200"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-hairline)',
            color: 'var(--text-muted)',
          }}
        >
          <span>MetroGuard AI — Decision-support diagnostics only. Hardware interlocks retain safety authority.</span>
          <span className="font-mono">Classifier: XGBoost (thresh 0.008338) · Companion RUL: DecisionTree (0–12 h)</span>
        </footer>
      </div>
    </div>
  )
}
