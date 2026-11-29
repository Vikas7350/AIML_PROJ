import { useEffect, useRef, useState } from 'react'

/**
 * Smoothly interpolates numeric telemetry readouts over a short duration
 * while respecting prefers-reduced-motion.
 */
export function useAnimatedNumber(target, durationMs = 220) {
  const numericTarget =
    target === null || target === undefined || Number.isNaN(Number(target)) ? null : Number(target)
  const [displayValue, setDisplayValue] = useState(numericTarget)
  const currentRef = useRef(numericTarget)

  useEffect(() => {
    if (numericTarget === null) {
      currentRef.current = null
      setDisplayValue(null)
      return undefined
    }

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches

    if (prefersReduced || currentRef.current === null) {
      currentRef.current = numericTarget
      setDisplayValue(numericTarget)
      return undefined
    }

    const startValue = currentRef.current
    const delta = numericTarget - startValue
    if (Math.abs(delta) < 1e-9) {
      setDisplayValue(numericTarget)
      return undefined
    }

    let rafId = null
    const startTime = performance.now()

    const tick = (now) => {
      const elapsed = now - startTime
      const progress = Math.min(1, elapsed / durationMs)
      const eased = 1 - (1 - progress) ** 3
      const next = startValue + delta * eased
      currentRef.current = next
      setDisplayValue(next)
      if (progress < 1) {
        rafId = requestAnimationFrame(tick)
      } else {
        currentRef.current = numericTarget
        setDisplayValue(numericTarget)
      }
    }

    rafId = requestAnimationFrame(tick)
    return () => {
      if (rafId !== null) cancelAnimationFrame(rafId)
    }
  }, [numericTarget, durationMs])

  return displayValue
}
