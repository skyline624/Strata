import type { IconName } from '../../ui/Icon'
import type { SourceKind } from './api'

export const KIND_ICON: Record<SourceKind, IconName> = { web: 'globe', academic: 'book', discussions: 'chat', onion: 'globe' }

export const hostOf = (url: string): string => {
  try {
    return new URL(url).hostname
  } catch {
    return url
  }
}

/** "3 min 16 s" / "42 s". */
export function dur(seconds: number): string {
  const s = Math.max(0, Math.round(seconds))
  return s >= 60 ? `${String(Math.floor(s / 60))} min ${String(s % 60).padStart(2, '0')} s` : `${String(s)} s`
}

/** For search boxes: no accents, no case. */
export const norm = (s: string) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase()

export type DayGroup = 'today' | 'yesterday' | 'week' | 'older'

export function dayGroup(iso: string, now = new Date()): DayGroup {
  const day = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()
  const days = Math.round((day(now) - day(new Date(iso))) / 86_400_000)
  return days <= 0 ? 'today' : days === 1 ? 'yesterday' : days < 7 ? 'week' : 'older'
}

/** "Mon 17 Nov, 14:02". */
export const whenText = (iso: string, locale: string) =>
  new Date(iso).toLocaleString(locale, { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })

/** Same guess as the mock-up: enough to tell the reader which language the search will use. */
export const guessLanguage = (q: string): 'fr' | 'en' | null =>
  q.trim() === '' ? null : /\b(the|what|how|why|is|are|which|should|does)\b/i.test(q) ? 'en' : 'fr'

/** The address, with "https://" when the reader left the scheme out; null when it cannot be an http(s) page. */
export function normalizeUrl(input: string): string | null {
  const text = input.trim()
  try {
    const url = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(text) ? text : `https://${text}`)
    const host = url.hostname
    if (!/^https?:$/.test(url.protocol) || (!host.includes('.') && !/^(localhost|\[::1\])$/.test(host))) return null
    return url.href
  } catch {
    return null
  }
}
