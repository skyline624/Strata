import { useSyncExternalStore } from 'react'

export type ThemePref = 'system' | 'light' | 'dark'
const STORAGE_KEY = 'sia.theme'
const listeners = new Set<() => void>()

function read(): ThemePref {
  try {
    const v = localStorage.getItem(STORAGE_KEY)
    if (v === 'light' || v === 'dark') return v
  } catch {
    /* storage blocked */
  }
  return 'system'
}

let current: ThemePref = read()

function apply(pref: ThemePref): void {
  const root = document.documentElement
  if (pref === 'system') delete root.dataset.theme
  else root.dataset.theme = pref
}
apply(current)

export function setTheme(pref: ThemePref): void {
  current = pref
  apply(pref)
  try {
    if (pref === 'system') localStorage.removeItem(STORAGE_KEY)
    else localStorage.setItem(STORAGE_KEY, pref)
  } catch {
    /* storage blocked */
  }
  listeners.forEach((l) => {
    l()
  })
}

export function useTheme(): [ThemePref, (p: ThemePref) => void] {
  const pref = useSyncExternalStore(
    (cb) => {
      listeners.add(cb)
      return () => listeners.delete(cb)
    },
    () => current,
  )
  return [pref, setTheme]
}
