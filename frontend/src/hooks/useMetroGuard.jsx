import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import historicalDemo from '../data/historicalDemoSamples.json'
import {
  fetchHealth,
  fetchHistory,
  fetchModelInfo,
  postPredict,
  postReset,
  postSensorData,
} from '../services/api'
import { extractApiErrorMessage } from '../utils/sensors'

const MetroGuardContext = createContext(null)

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

export function MetroGuardProvider({ children }) {
  const [backendStatus, setBackendStatus] = useState({
    online: null,
    checking: true,
    health: null,
    modelInfo: null,
    error: null,
    lastCheckedAt: null,
  })

  const [history, setHistory] = useState([])
  const [telemetryStream, setTelemetryStream] = useState([])
  const [latestObservation, setLatestObservation] = useState(null)
  const [latestPrediction, setLatestPrediction] = useState(null)
  const [latestIngest, setLatestIngest] = useState(null)
  const [submitting, setSubmitting] = useState(false)
  const [apiError, setApiError] = useState(null)

  const [replayState, setReplayState] = useState({
    active: false,
    scenarioId: null,
    scenarioName: null,
    currentIndex: 0,
    totalRows: 0,
    speedMs: 300,
    completed: false,
    statusNote: null,
  })

  const replayLockRef = useRef(false)
  const cancelReplayRef = useRef(false)
  const speedRef = useRef(300)

  const refreshBackendStatus = useCallback(async ({ syncHistory = true } = {}) => {
    setBackendStatus((prev) => ({ ...prev, checking: true }))
    try {
      const health = await fetchHealth()
      let modelInfo = null
      try {
        modelInfo = await fetchModelInfo()
      } catch (infoErr) {
        if (health.models_ready) {
          throw infoErr
        }
      }

      if (syncHistory) {
        try {
          const histResp = await fetchHistory(100)
          setHistory(histResp.predictions || [])
          if (!replayLockRef.current && histResp.predictions?.length > 0) {
            setLatestPrediction((prev) => prev || histResp.predictions[0])
          }
        } catch {
          // History failure alone does not mark health offline
        }
      }

      setBackendStatus({
        online: true,
        checking: false,
        health,
        modelInfo,
        error: health.models_ready ? null : 'Backend reachable, but ML models are not ready (degraded).',
        lastCheckedAt: new Date().toISOString(),
      })
      return true
    } catch (err) {
      setBackendStatus((prev) => ({
        online: false,
        checking: false,
        health: null,
        modelInfo: prev.modelInfo,
        error: extractApiErrorMessage(err),
        lastCheckedAt: new Date().toISOString(),
      }))
      return false
    }
  }, [])

  useEffect(() => {
    refreshBackendStatus({ syncHistory: true })
    const timer = setInterval(() => {
      if (!replayLockRef.current) {
        refreshBackendStatus({ syncHistory: false })
      }
    }, 15000)
    return () => clearInterval(timer)
  }, [refreshBackendStatus])

  const submitObservation = useCallback(async (observation, { predict = true, sourceLabel = 'MANUAL_SUBMISSION' } = {}) => {
    setSubmitting(true)
    setApiError(null)
    try {
      if (predict) {
        const pred = await postPredict(observation)
        setLatestObservation(observation)
        setLatestPrediction(pred)
        setHistory((prev) => [pred, ...prev].slice(0, 200))
        setTelemetryStream((prev) => [
          ...prev.slice(-119),
          {
            timestamp: observation.timestamp,
            observation,
            prediction: pred,
            sourceLabel,
          },
        ])
        return { ok: true, data: pred }
      } else {
        const ingest = await postSensorData(observation)
        setLatestObservation(observation)
        setLatestIngest(ingest)
        setTelemetryStream((prev) => [
          ...prev.slice(-119),
          {
            timestamp: observation.timestamp,
            observation,
            prediction: null,
            ingest,
            sourceLabel,
          },
        ])
        return { ok: true, data: ingest }
      }
    } catch (err) {
      const msg = extractApiErrorMessage(err)
      setApiError(msg)
      if (!err?.response) {
        setBackendStatus((prev) => ({
          ...prev,
          online: false,
          error: msg,
          lastCheckedAt: new Date().toISOString(),
        }))
      }
      return { ok: false, error: msg }
    } finally {
      setSubmitting(false)
    }
  }, [])

  const stopReplay = useCallback(() => {
    if (replayLockRef.current) {
      cancelReplayRef.current = true
      setReplayState((prev) => ({
        ...prev,
        statusNote: 'Stopping historical replay after current request...',
      }))
    }
  }, [])

  const resetAll = useCallback(async () => {
    if (replayLockRef.current) {
      cancelReplayRef.current = true
      // Give active step a brief chance to unwind
      await sleep(150)
    }
    setApiError(null)
    try {
      await postReset()
      setHistory([])
      setTelemetryStream([])
      setLatestObservation(null)
      setLatestPrediction(null)
      setLatestIngest(null)
      setReplayState((prev) => ({
        ...prev,
        active: false,
        currentIndex: 0,
        completed: false,
        statusNote: 'Backend rolling buffer and prediction history reset.',
      }))
      await refreshBackendStatus({ syncHistory: false })
      return true
    } catch (err) {
      const msg = extractApiErrorMessage(err)
      setApiError(msg)
      return false
    }
  }, [refreshBackendStatus])

  const setReplaySpeed = useCallback((ms) => {
    speedRef.current = ms
    setReplayState((prev) => ({ ...prev, speedMs: ms }))
  }, [])

  const startHistoricalReplay = useCallback(
    async (scenarioId, { speedMs = 300, resetFirst = true } = {}) => {
      if (replayLockRef.current) {
        setApiError('A historical replay session is already running. Stop it before starting a new one.')
        return
      }

      const scenario = historicalDemo.scenarios.find((s) => s.id === scenarioId)
      if (!scenario) {
        setApiError(`Unknown historical scenario: ${scenarioId}`)
        return
      }

      replayLockRef.current = true
      cancelReplayRef.current = false
      speedRef.current = speedMs
      setApiError(null)

      setReplayState({
        active: true,
        scenarioId: scenario.id,
        scenarioName: scenario.name,
        currentIndex: 0,
        totalRows: scenario.observations.length,
        speedMs,
        completed: false,
        statusNote: resetFirst ? 'Resetting backend buffer before chronological replay...' : 'Starting replay...',
      })

      try {
        if (resetFirst) {
          await postReset()
          setHistory([])
          setTelemetryStream([])
          setLatestObservation(null)
          setLatestPrediction(null)
          setLatestIngest(null)
        }

        for (let i = 0; i < scenario.observations.length; i += 1) {
          if (cancelReplayRef.current) {
            setReplayState((prev) => ({
              ...prev,
              active: false,
              statusNote: `Historical replay stopped manually at observation ${i}/${scenario.observations.length}.`,
            }))
            return
          }

          const obs = scenario.observations[i]
          const pred = await postPredict(obs)

          setLatestObservation(obs)
          setLatestPrediction(pred)
          setHistory((prev) => [pred, ...prev].slice(0, 200))
          setTelemetryStream((prev) => [
            ...prev.slice(-119),
            {
              timestamp: obs.timestamp,
              observation: obs,
              prediction: pred,
              sourceLabel: 'HISTORICAL_DEMO_REPLAY',
            },
          ])

          setReplayState((prev) => ({
            ...prev,
            currentIndex: i + 1,
            statusNote:
              pred.gap_reset_triggered
                ? `Gap reset detected at step ${i + 1}; re-warming 30-row window.`
                : pred.has_sufficient_history
                ? `Full 30-row window active (${i + 1}/${scenario.observations.length}).`
                : `Warming causal rolling buffer (${pred.window_observations}/30)...`,
          }))

          if (i < scenario.observations.length - 1) {
            await sleep(speedRef.current)
          }
        }

        setReplayState((prev) => ({
          ...prev,
          active: false,
          completed: true,
          statusNote: `Completed historical replay (${scenario.observations.length}/${scenario.observations.length} observations).`,
        }))
        setBackendStatus((prev) => ({ ...prev, online: true, error: null }))
      } catch (err) {
        const msg = extractApiErrorMessage(err)
        setApiError(msg)
        setReplayState((prev) => ({
          ...prev,
          active: false,
          statusNote: `Replay aborted: ${msg}`,
        }))
        if (!err?.response) {
          setBackendStatus((prev) => ({
            ...prev,
            online: false,
            error: msg,
            lastCheckedAt: new Date().toISOString(),
          }))
        }
      } finally {
        replayLockRef.current = false
        cancelReplayRef.current = false
      }
    },
    []
  )

  return (
    <MetroGuardContext.Provider
      value={{
        backendStatus,
        history,
        telemetryStream,
        latestObservation,
        latestPrediction,
        latestIngest,
        submitting,
        apiError,
        clearApiError: () => setApiError(null),
        replayState,
        scenarios: historicalDemo.scenarios,
        refreshBackendStatus,
        submitObservation,
        startHistoricalReplay,
        stopReplay,
        setReplaySpeed,
        resetAll,
      }}
    >
      {children}
    </MetroGuardContext.Provider>
  )
}

export function useMetroGuard() {
  const ctx = useContext(MetroGuardContext)
  if (!ctx) {
    throw new Error('useMetroGuard must be used within MetroGuardProvider')
  }
  return ctx
}
