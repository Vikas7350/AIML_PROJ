export const ANALOGUE_SENSORS = [
  { key: 'TP2', label: 'TP2 Head Pressure', unit: 'bar', precision: 3, desc: 'Compressor head outlet pressure' },
  { key: 'TP3', label: 'TP3 Control Pressure', unit: 'bar', precision: 3, desc: 'Pneumatic control panel pressure' },
  { key: 'H1', label: 'H1 Separator Drop', unit: 'bar', precision: 3, desc: 'Cyclonic filter separator pressure' },
  { key: 'DV_pressure', label: 'DV Dryer Pressure', unit: 'bar', precision: 3, desc: 'Air dryer discharge tower drop' },
  { key: 'Reservoirs', label: 'Reservoirs Pressure', unit: 'bar', precision: 3, desc: 'Downstream main air reservoir' },
  { key: 'Oil_temperature', label: 'Oil Temperature', unit: '°C', precision: 2, desc: 'Compressor lubrication oil temp' },
  { key: 'Motor_current', label: 'Motor Current', unit: 'A', precision: 3, desc: 'Three-phase drive motor current' },
]

export const DIGITAL_SENSORS = [
  { key: 'COMP', label: 'COMP', desc: 'Intake electro-pneumatic valve' },
  { key: 'DV_eletric', label: 'DV_eletric', desc: 'Outlet solenoid discharge valve' },
  { key: 'Towers', label: 'Towers', desc: 'Active desiccant drying tower' },
  { key: 'MPG', label: 'MPG', desc: 'Governor start trigger signal' },
  { key: 'LPS', label: 'LPS', desc: 'Low-pressure safety alarm' },
  { key: 'Pressure_switch', label: 'Pressure_switch', desc: 'Discharge pressure switch' },
  { key: 'Oil_level', label: 'Oil_level', desc: 'Oil reservoir level switch' },
  { key: 'Caudal_impulses', label: 'Caudal_impulses', desc: 'Air flowmeter pulse flag' },
]

export const ALL_RAW_SENSOR_KEYS = [
  ...ANALOGUE_SENSORS.map((s) => s.key),
  ...DIGITAL_SENSORS.map((s) => s.key),
]

export function formatTimestamp(ts) {
  if (!ts) return '—'
  return String(ts).replace('T', ' ').slice(0, 19)
}

export function formatProbability(prob) {
  if (prob === null || prob === undefined || Number.isNaN(Number(prob))) return '—'
  return `${(Number(prob) * 100).toFixed(3)}%`
}

export function formatNumber(val, digits = 3) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—'
  return Number(val).toFixed(digits)
}

export function extractApiErrorMessage(err) {
  if (!err) return 'Unknown error communicating with backend.'
  if (err.isConfigError) {
    return err.message || 'Backend URL is not configured (set VITE_API_BASE_URL and rebuild).'
  }
  if (err.code === 'ECONNABORTED') {
    return 'Request timed out while waiting for the FastAPI backend (note: Render free instances may need 30-60s on cold start).'
  }
  if (!err.response) {
    return 'FastAPI backend is unavailable or unreachable. Verify the server is running and CORS is allowed.'
  }
  const { status, data } = err.response
  const detail = data?.detail
  if (Array.isArray(detail)) {
    const msgs = detail.map((d) => {
      const loc = Array.isArray(d.loc) ? d.loc.slice(1).join('.') : 'input'
      return `${loc}: ${d.msg}`
    })
    return `Validation error (${status}): ${msgs.join('; ')}`
  }
  if (typeof detail === 'string') {
    return `API error (${status}): ${detail}`
  }
  return `Unexpected API error (HTTP ${status}).`
}
