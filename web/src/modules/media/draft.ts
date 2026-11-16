import { useCallback, useEffect, useRef, useState } from 'react'

/**
 * State kept in localStorage so a form survives a reload. Storage may be blocked: everything is
 * wrapped, and the form simply starts from `initial`. Returns the time of the last save.
 */
export function useDraft<T extends object>(
  key: string,
  initial: T,
): readonly [T, (next: T | ((prev: T) => T)) => void, Date | null] {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(key)
      if (raw) return { ...initial, ...(JSON.parse(raw) as Partial<T>) }
    } catch {
      /* blocked or corrupted: start fresh */
    }
    return initial
  })
  const [savedAt, setSavedAt] = useState<Date | null>(null)
  const first = useRef(true)

  useEffect(() => {
    if (first.current) {
      first.current = false
      return
    }
    const id = setTimeout(() => {
      try {
        localStorage.setItem(key, JSON.stringify(value))
        setSavedAt(new Date())
      } catch {
        /* storage full or blocked */
      }
    }, 300)
    return () => {
      clearTimeout(id)
    }
  }, [key, value])

  const set = useCallback((next: T | ((prev: T) => T)) => {
    setValue(next)
  }, [])
  return [value, set, savedAt]
}
