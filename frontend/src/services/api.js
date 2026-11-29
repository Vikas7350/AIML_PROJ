import axios from 'axios'

const ENV_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').trim()
const RAW_BASE_URL = ENV_BASE_URL || (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '')

export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, '')
export const isApiConfigured = Boolean(API_BASE_URL)

const apiClient = axios.create({
  baseURL: API_BASE_URL || undefined,
  timeout: 15000,
  headers: {
    'Content-Type': 'application/json',
  },
})

apiClient.interceptors.request.use((config) => {
  if (!API_BASE_URL) {
    const err = new Error('VITE_API_BASE_URL is not configured for this production build.')
    err.isConfigError = true
    return Promise.reject(err)
  }
  return config
})

export async function fetchHealth() {
  const { data } = await apiClient.get('/health')
  return data
}

export async function fetchModelInfo() {
  const { data } = await apiClient.get('/api/model-info')
  return data
}

export async function postSensorData(observation) {
  const { data } = await apiClient.post('/api/sensor-data', observation)
  return data
}

export async function postPredict(observation) {
  const { data } = await apiClient.post('/api/predict', observation)
  return data
}

export async function fetchHistory(limit = 50) {
  const { data } = await apiClient.get('/api/history', { params: { limit } })
  return data
}

export async function postReset() {
  const { data } = await apiClient.post('/api/reset')
  return data
}

export default apiClient
