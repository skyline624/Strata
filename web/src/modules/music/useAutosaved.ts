import { useCallback, useEffect, useRef, useState } from 'react'

/**
 * A text field kept on the server: `value` is what is typed, `save` is called with it shortly after the last key
 * (and at once on blur or when the page goes away). While there is something typed that was not sent, a new value from the
 * server (a drafting that finished, another tab) does not replace it.
 */
export function useAutosaved(server: string, save: (value: string) => void, delay = 800) {
  const [value, setValue] = useState(server)
  const latest = useRef(server)
  const dirty = useRef(false)
  const seen = useRef(server)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const saver = useRef(save)
  useEffect(() => {
    saver.current = save
  })

  useEffect(() => {
    if (server === seen.current) return
    seen.current = server
    if (!dirty.current) {
      latest.current = server
      setValue(server)
    }
  }, [server])

  const flush = useCallback(() => {
    clearTimeout(timer.current)
    timer.current = undefined
    if (!dirty.current) return
    dirty.current = false
    seen.current = latest.current
    saver.current(latest.current)
  }, [])

  // Leaving the step sends what is left.
  useEffect(() => flush, [flush])

  const set = useCallback(
    (next: string) => {
      latest.current = next
      dirty.current = true
      setValue(next)
      clearTimeout(timer.current)
      timer.current = setTimeout(flush, delay)
    },
    [flush, delay],
  )

  return { value, set, flush }
}
