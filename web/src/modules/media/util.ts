import type { Lora } from './api'

/** 75.4 -> "1:15" */
export function clock(seconds: number): string {
  const total = Math.max(0, Math.round(seconds))
  return `${String(Math.floor(total / 60))}:${String(total % 60).padStart(2, '0')}`
}

/** 4.5 -> "4.5 s" (locale decimals). */
export function seconds(value: number, locale: string): string {
  return `${new Intl.NumberFormat(locale, { maximumFractionDigits: 1 }).format(value)} s`
}

/** Remaining time, "≈ 2 min 05 s". */
export function eta(sec: number): string {
  const s = Math.max(0, Math.round(sec))
  return s >= 60 ? `≈ ${String(Math.floor(s / 60))} min ${String(s % 60).padStart(2, '0')} s` : `≈ ${String(s)} s`
}

/** Estimated duration of a generation, given in minutes: "≈ 5 min", "≈ 1 h 05". */
export function minutes(min: number): string {
  if (min < 1.5) return '≈ 1 min'
  if (min < 60) return `≈ ${String(Math.round(min))} min`
  return `≈ ${String(Math.floor(min / 60))} h ${String(Math.round(min % 60)).padStart(2, '0')}`
}

export const hhmm = (d: Date, locale: string) =>
  d.toLocaleTimeString(locale, { hour: '2-digit', minute: '2-digit' })

/** Library dates: "2026-11-16T14:02:00Z" -> short local date and time. */
export const when = (iso: string, locale: string) =>
  new Intl.DateTimeFormat(locale, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(iso))

export const roundTo = (v: number, step: number) => Math.max(step, Math.round(v / step) * step)
export const ceilTo = (v: number, step: number) => Math.ceil(v / step) * step

export type Ratio = '16:9' | '9:16' | '1:1' | '4:3' | '3:4'
export const RATIOS: Record<Ratio, number> = { '16:9': 16 / 9, '9:16': 9 / 16, '1:1': 1, '4:3': 4 / 3, '3:4': 3 / 4 }

/** Same pixel count, other ratio, sides on a multiple of `step`. */
export function resize(w: number, h: number, ratio: Ratio, step: number): { w: number; h: number } {
  const r = RATIOS[ratio]
  const area = w * h
  const nw = roundTo(Math.sqrt(area * r), step)
  return { w: nw, h: roundTo(nw / r, step) }
}

export const ratioOf = (w: number, h: number): Ratio => (w > h ? '16:9' : w < h ? '9:16' : '1:1')

/** LoRAs trained for this model (or the family it is a variant of). */
export const lorasFor = (loras: Lora[], ...modelIds: (string | undefined | null)[]) =>
  loras.filter((l) => modelIds.includes(l.baseModel))

/** Stable hue 0..359 from a string, to tint placeholders. */
export function hueOf(s: string): number {
  let h = 7
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) % 360
  return h
}
