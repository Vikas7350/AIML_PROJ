import React, { useMemo, useState } from 'react'
import { formatNumber, formatProbability, formatTimestamp } from '../utils/sensors'
import StatusBadge from './StatusBadge'

const SUBSYSTEM_INFO = {
  motor: {
    title: 'Three-Phase Drive Motor & Sump',
    sensors: ['Motor_current', 'Oil_temperature', 'Oil_level', 'COMP'],
    description:
      'Drives the twin-stage reciprocating compressor block. Motor current > 1.0 A indicates loaded operation; oil temperature and level monitor lubrication integrity.',
  },
  compressor: {
    title: 'Twin-Stage Compressor Head (TP2)',
    sensors: ['TP2', 'COMP', 'Caudal_impulses'],
    description:
      'Compresses intake air when intake valve COMP is active. Sustained TP2 elevation or abnormal duty cycles occur during active air-leak stress.',
  },
  separator: {
    title: 'Cyclonic Separator & Air Dryer (H1 / DV)',
    sensors: ['H1', 'DV_pressure', 'DV_eletric', 'Towers'],
    description:
      'Removes condensate and moisture across alternating desiccant towers. H1 and DV_pressure tracks pressure drops across separator and dryer solenoid.',
  },
  reservoir: {
    title: 'Pneumatic Control & Main Reservoirs (TP3 / LPS)',
    sensors: ['TP3', 'Reservoirs', 'Pressure_switch', 'LPS'],
    description:
      'Stores compressed braking and suspension air supply. Pressure_switch regulates cut-in/cut-out pressure; LPS flags low-pressure safety alarms.',
  },
}

export default function CompressorSchematic({ observation, prediction, compact = false }) {
  const [selectedPart, setSelectedPart] = useState('compressor')

  const stateInfo = useMemo(() => {
    if (!observation && !prediction) {
      return {
        mode: 'IDLE',
        label: 'Awaiting Telemetry',
        color: 'var(--text-muted)',
        bg: 'var(--bg-subtle)',
        border: 'var(--border-hairline)',
        badgeVariant: 'neutral',
      }
    }

    const isPredFailure = prediction?.predicted_failure_state === 1
    if (isPredFailure) {
      return {
        mode: 'FAILURE',
        label: 'Detected Failure · Active Air-Leak Stress',
        color: 'var(--state-failure)',
        bg: 'var(--state-failure-bg)',
        border: 'var(--state-failure-border)',
        badgeVariant: 'danger',
      }
    }

    const oilTemp = Number(observation?.Oil_temperature ?? 0)
    const lpsAlarm = Number(observation?.LPS ?? 0) === 1
    const oilLow = observation?.Oil_level !== undefined && Number(observation.Oil_level) === 0
    const warmingUp = prediction && !prediction.has_sufficient_history

    if (lpsAlarm || oilTemp >= 78 || oilLow || warmingUp) {
      return {
        mode: 'WARNING',
        label: warmingUp
          ? `Warming Window (${prediction.window_observations}/${prediction.min_history_required})`
          : 'Warning · Elevated Sensor Reading',
        color: 'var(--state-warning-text)',
        bg: 'var(--state-warning-bg)',
        border: 'var(--state-warning-border)',
        badgeVariant: 'warning',
      }
    }

    return {
      mode: 'NORMAL',
      label: 'Normal Operation',
      color: 'var(--state-normal)',
      bg: 'var(--state-normal-bg)',
      border: 'var(--state-normal-border)',
      badgeVariant: 'normal',
    }
  }, [observation, prediction])

  const motorActive = Number(observation?.Motor_current ?? 0) > 1.0
  const airFlowActive = Number(observation?.TP2 ?? 0) > 0.4 || Number(observation?.Caudal_impulses ?? 0) === 1
  const oilTemp = Number(observation?.Oil_temperature ?? 0)
  const thermalColor =
    oilTemp >= 82
      ? 'var(--state-failure)'
      : oilTemp >= 74
      ? 'var(--state-warning)'
      : 'var(--state-normal)'

  const partMeta = SUBSYSTEM_INFO[selectedPart] || SUBSYSTEM_INFO.compressor

  return (
    <section
      className="rounded-[3px] border transition-colors duration-200"
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderColor: 'var(--border-hairline)',
      }}
    >
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
        style={{
          backgroundColor: 'var(--bg-subtle)',
          borderColor: 'var(--border-hairline)',
        }}
      >
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
            APU Air Compressor Pneumatic Mimic
          </h2>
          <StatusBadge variant={stateInfo.badgeVariant} dot pulse={stateInfo.mode === 'FAILURE'}>
            {stateInfo.label}
          </StatusBadge>
        </div>
        <div className="text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>
          {observation ? `Sample: ${formatTimestamp(observation.timestamp)}` : 'Click any component to inspect sensors'}
        </div>
      </div>

      <div className={`grid grid-cols-1 ${compact ? '' : 'lg:grid-cols-3'} divide-y ${compact ? '' : 'lg:divide-y-0 lg:divide-x'}`} style={{ borderColor: 'var(--border-hairline)' }}>
        <div className={`${compact ? '' : 'lg:col-span-2'} p-3 sm:p-4`}>
          <svg
            viewBox="0 0 820 265"
            className="w-full h-auto select-none"
            role="img"
            aria-label="Interactive MetroPT-3 Railway Air Compressor Schematic"
          >
            {/* Grid frame */}
            <rect
              x="6"
              y="6"
              width="808"
              height="253"
              rx="3"
              fill="var(--bg-canvas)"
              stroke="var(--border-hairline)"
              strokeWidth="1"
            />

            {/* Main Pneumatic Pipe Line (Motor/Comp -> Separator/Dryer -> Reservoir) */}
            <path
              d="M 278 122 L 352 122 L 352 104 L 404 104"
              fill="none"
              stroke={stateInfo.mode === 'FAILURE' ? 'var(--state-failure)' : 'var(--text-muted)'}
              strokeWidth="4"
            />
            <path
              d="M 526 104 L 584 104 L 584 120 L 622 120"
              fill="none"
              stroke={stateInfo.mode === 'FAILURE' ? 'var(--state-failure)' : 'var(--text-muted)'}
              strokeWidth="4"
            />

            {/* Animated Airflow Overlay when active */}
            {airFlowActive && (
              <>
                <path
                  d="M 278 122 L 352 122 L 352 104 L 404 104"
                  fill="none"
                  stroke={stateInfo.mode === 'FAILURE' ? 'var(--state-failure-bg)' : 'var(--accent-primary)'}
                  strokeWidth="2.2"
                  className="mg-airflow"
                />
                <path
                  d="M 526 104 L 584 104 L 584 120 L 622 120"
                  fill="none"
                  stroke={stateInfo.mode === 'FAILURE' ? 'var(--state-failure-bg)' : 'var(--accent-primary)'}
                  strokeWidth="2.2"
                  className="mg-airflow"
                />
              </>
            )}

            {/* Direction arrows */}
            <polygon points="334,116 346,122 334,128" fill="var(--accent-primary)" />
            <polygon points="564,98 576,104 564,110" fill="var(--accent-primary)" />

            {/* 1. DRIVE MOTOR */}
            <g
              className="cursor-pointer"
              onClick={() => setSelectedPart('motor')}
              role="button"
              tabIndex={0}
            >
              <rect
                x="24"
                y="72"
                width="126"
                height="100"
                rx="3"
                fill="var(--bg-surface)"
                stroke={selectedPart === 'motor' ? 'var(--accent-primary)' : 'var(--border-hairline)'}
                strokeWidth={selectedPart === 'motor' ? '2' : '1.4'}
              />
              {/* Cooling fins */}
              <line x1="32" y1="84" x2="112" y2="84" stroke="var(--border-hairline)" strokeWidth="2" />
              <line x1="32" y1="92" x2="112" y2="92" stroke="var(--border-hairline)" strokeWidth="2" />
              <line x1="32" y1="154" x2="112" y2="154" stroke="var(--border-hairline)" strokeWidth="2" />
              <line x1="32" y1="162" x2="112" y2="162" stroke="var(--border-hairline)" strokeWidth="2" />
              {/* Rotor fan */}
              <circle cx="87" cy="122" r="21" fill="var(--bg-subtle)" stroke="var(--text-muted)" strokeWidth="1.2" />
              <g className={motorActive ? 'mg-rotor-spin' : ''}>
                <line x1="87" y1="104" x2="87" y2="140" stroke={motorActive ? 'var(--accent-primary)' : 'var(--text-muted)'} strokeWidth="2" />
                <line x1="69" y1="122" x2="105" y2="122" stroke={motorActive ? 'var(--accent-primary)' : 'var(--text-muted)'} strokeWidth="2" />
              </g>
              <text x="87" y="59" textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--text-ink)">
                DRIVE MOTOR
              </text>
              <text x="87" y="191" textAnchor="middle" fontSize="11" fontFamily="monospace" fill="var(--text-ink)">
                {observation ? `${formatNumber(observation.Motor_current, 2)} A` : '— A'}
              </text>
              <text x="87" y="206" textAnchor="middle" fontSize="10" fontFamily="monospace" fill={thermalColor}>
                Oil: {observation ? `${formatNumber(observation.Oil_temperature, 1)} °C` : '— °C'}
              </text>
            </g>

            {/* Drive shaft coupling */}
            <rect x="150" y="114" width="24" height="16" fill="var(--text-muted)" />

            {/* 2. COMPRESSOR BODY (TP2) */}
            <g
              className="cursor-pointer"
              onClick={() => setSelectedPart('compressor')}
              role="button"
              tabIndex={0}
            >
              <rect
                x="174"
                y="62"
                width="104"
                height="120"
                rx="3"
                fill={stateInfo.mode === 'FAILURE' ? 'var(--state-failure-bg)' : 'var(--bg-surface)'}
                stroke={
                  stateInfo.mode === 'FAILURE'
                    ? 'var(--state-failure)'
                    : selectedPart === 'compressor'
                    ? 'var(--accent-primary)'
                    : 'var(--border-hairline)'
                }
                strokeWidth={selectedPart === 'compressor' || stateInfo.mode === 'FAILURE' ? '2' : '1.4'}
              />
              {/* Twin cylinders */}
              <rect x="190" y="76" width="28" height="44" rx="2" fill="var(--bg-subtle)" stroke="var(--text-muted)" strokeWidth="1.2" />
              <rect x="234" y="76" width="28" height="44" rx="2" fill="var(--bg-subtle)" stroke="var(--text-muted)" strokeWidth="1.2" />
              {/* Crankcase sump */}
              <rect x="188" y="128" width="76" height="40" rx="2" fill="var(--bg-subtle)" stroke="var(--border-hairline)" strokeWidth="1.2" />
              <rect x="192" y="148" width="68" height="16" fill={thermalColor} opacity="0.28" />
              <text x="226" y="48" textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--text-ink)">
                COMPRESSOR
              </text>
              <text x="226" y="152" textAnchor="middle" fontSize="10" fontFamily="monospace" fill="var(--text-ink)">
                COMP={observation ? Number(observation.COMP) : '-'}
              </text>
              <text x="226" y="200" textAnchor="middle" fontSize="11" fontFamily="monospace" fill="var(--text-ink)">
                TP2: {observation ? `${formatNumber(observation.TP2, 2)} bar` : '—'}
              </text>
              {stateInfo.mode === 'FAILURE' && (
                <text x="226" y="216" textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--state-failure)">
                  AIR-LEAK STRESS
                </text>
              )}
            </g>

            {/* 3. CYCLONIC SEPARATOR & DRYER TOWERS (H1 / DV) */}
            <g
              className="cursor-pointer"
              onClick={() => setSelectedPart('separator')}
              role="button"
              tabIndex={0}
            >
              <rect
                x="404"
                y="54"
                width="122"
                height="128"
                rx="3"
                fill="var(--bg-surface)"
                stroke={selectedPart === 'separator' ? 'var(--accent-primary)' : 'var(--border-hairline)'}
                strokeWidth={selectedPart === 'separator' ? '2' : '1.4'}
              />
              {/* Tower A & Tower B */}
              <rect
                x="420"
                y="72"
                width="34"
                height="86"
                rx="2"
                fill={Number(observation?.Towers) === 1 ? 'var(--accent-tint)' : 'var(--bg-subtle)'}
                stroke={Number(observation?.Towers) === 1 ? 'var(--accent-primary)' : 'var(--border-hairline)'}
                strokeWidth="1.4"
              />
              <rect
                x="474"
                y="72"
                width="34"
                height="86"
                rx="2"
                fill={observation && Number(observation.Towers) === 0 ? 'var(--accent-tint)' : 'var(--bg-subtle)'}
                stroke={observation && Number(observation.Towers) === 0 ? 'var(--accent-primary)' : 'var(--border-hairline)'}
                strokeWidth="1.4"
              />
              <text x="437" y="118" textAnchor="middle" fontSize="10" fontFamily="monospace" fill="var(--text-ink)">T1</text>
              <text x="491" y="118" textAnchor="middle" fontSize="10" fontFamily="monospace" fill="var(--text-ink)">T2</text>
              <text x="465" y="40" textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--text-ink)">
                SEPARATOR &amp; DRYER
              </text>
              <text x="465" y="200" textAnchor="middle" fontSize="11" fontFamily="monospace" fill="var(--text-ink)">
                H1: {observation ? `${formatNumber(observation.H1, 2)} bar` : '—'}
              </text>
              <text x="465" y="216" textAnchor="middle" fontSize="10" fontFamily="monospace" fill="var(--text-muted)">
                DV: {observation ? `${formatNumber(observation.DV_pressure, 2)} bar` : '—'}
              </text>
            </g>

            {/* 4. AIR TANK & PNEUMATIC CONTROL (Reservoirs / TP3 / LPS) */}
            <g
              className="cursor-pointer"
              onClick={() => setSelectedPart('reservoir')}
              role="button"
              tabIndex={0}
            >
              <rect
                x="622"
                y="66"
                width="164"
                height="108"
                rx="24"
                fill={Number(observation?.LPS) === 1 ? 'var(--state-failure-bg)' : 'var(--bg-surface)'}
                stroke={
                  Number(observation?.LPS) === 1
                    ? 'var(--state-failure)'
                    : selectedPart === 'reservoir'
                    ? 'var(--accent-primary)'
                    : 'var(--border-hairline)'
                }
                strokeWidth={selectedPart === 'reservoir' ? '2' : '1.4'}
              />
              <line x1="652" y1="68" x2="652" y2="172" stroke="var(--border-hairline)" strokeWidth="1" />
              <line x1="756" y1="68" x2="756" y2="172" stroke="var(--border-hairline)" strokeWidth="1" />
              <text x="704" y="52" textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--text-ink)">
                MAIN RESERVOIRS
              </text>
              <text x="704" y="108" textAnchor="middle" fontSize="12" fontWeight="600" fontFamily="monospace" fill="var(--text-ink)">
                {observation ? `${formatNumber(observation.Reservoirs, 2)} bar` : '— bar'}
              </text>
              <text x="704" y="128" textAnchor="middle" fontSize="10" fontFamily="monospace" fill="var(--text-muted)">
                TP3: {observation ? `${formatNumber(observation.TP3, 2)} bar` : '—'}
              </text>
              <text
                x="704"
                y="148"
                textAnchor="middle"
                fontSize="10"
                fontWeight="600"
                fontFamily="monospace"
                fill={Number(observation?.LPS) === 1 ? 'var(--state-failure)' : 'var(--state-normal)'}
              >
                LPS={observation ? Number(observation.LPS) : '-'} · PS={observation ? Number(observation.Pressure_switch) : '-'}
              </text>
            </g>

            {/* Footer telemetry strip inside SVG */}
            <text x="24" y="246" fontSize="10" fontFamily="monospace" fill="var(--text-muted)">
              FLOW={airFlowActive ? 'ACTIVE' : 'IDLE'} · OIL_TEMP_INDICATOR={oilTemp >= 74 ? 'ELEVATED' : 'NOMINAL'} · CLASSIFIER={prediction ? prediction.failure_status : 'WAITING'}
            </text>
          </svg>
        </div>

        {/* Interactive Subsystem Inspector */}
        {!compact && (
          <div className="p-4 flex flex-col justify-between gap-4">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
                  Subsystem Inspector
                </span>
                <span className="text-[11px] font-mono" style={{ color: 'var(--accent-primary)' }}>
                  {selectedPart.toUpperCase()}
                </span>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {Object.entries(SUBSYSTEM_INFO).map(([key, item]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setSelectedPart(key)}
                    className="rounded-[2px] border px-2 py-1 text-[11px] font-medium transition-colors"
                    style={{
                      backgroundColor: selectedPart === key ? 'var(--accent-primary)' : 'var(--bg-surface)',
                      borderColor: selectedPart === key ? 'var(--accent-primary)' : 'var(--border-hairline)',
                      color: selectedPart === key ? '#FFFFFF' : 'var(--text-ink)',
                    }}
                  >
                    {key}
                  </button>
                ))}
              </div>

              <div>
                <h3 className="text-sm font-medium" style={{ color: 'var(--text-ink)' }}>
                  {partMeta.title}
                </h3>
                <p className="mt-1 text-xs leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                  {partMeta.description}
                </p>
              </div>

              <div
                className="divide-y rounded-[2px] border text-xs"
                style={{ borderColor: 'var(--border-hairline)', backgroundColor: 'var(--bg-subtle)' }}
              >
                {partMeta.sensors.map((sensorKey) => (
                  <div key={sensorKey} className="flex items-center justify-between px-3 py-1.5">
                    <span className="font-mono" style={{ color: 'var(--text-muted)' }}>{sensorKey}</span>
                    <span className="font-mono font-medium tabular-nums" style={{ color: 'var(--text-ink)' }}>
                      {observation && observation[sensorKey] !== undefined
                        ? formatNumber(observation[sensorKey], 3)
                        : '—'}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div
              className="rounded-[2px] border p-2.5 text-[11px] leading-relaxed"
              style={{
                backgroundColor: stateInfo.bg,
                borderColor: stateInfo.border,
                color: 'var(--text-ink)',
              }}
            >
              <strong>Backend Model Output:</strong>{' '}
              {prediction
                ? `Prob ${formatProbability(prediction.failure_probability)} · State ${prediction.predicted_failure_state} · Advisory RUL ${formatNumber(prediction.rul_estimate_hours, 2)} h`
                : 'Awaiting live FastAPI prediction.'}
              <div className="mt-1 opacity-80">
                XGBoost detects active air-leak stress only; it does not predict distant future failures.
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  )
}
