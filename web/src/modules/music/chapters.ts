/**
 * Chapters of the assembled audio, computed like the brain does (modules/music/.../Chapters.cs):
 * track `i` starts at the end of the previous one minus the fade, and times are cut to the second.
 */

export const MAX_FADE = 10
export const MAX_TRACKS = 60

export interface ChapterInput {
  title: string
  durationSeconds: number
}

export interface Chapter {
  startSeconds: number
  /** "MM:SS", or "H:MM:SS" from an hour. */
  timestamp: string
  title: string
  durationSeconds: number
}

/** A title on one line (a chapter is one line of the description). */
export const oneLine = (title: string) => title.split(/\s+/).filter(Boolean).join(' ')

/** Start of every track. */
export function starts(durations: number[], fade: number): number[] {
  const out: number[] = []
  let elapsed = 0
  durations.forEach((d, i) => {
    const start = Math.max(0, elapsed - (i > 0 ? fade : 0))
    out.push(start)
    elapsed = start + d
  })
  return out
}

/** Length of the assembled audio. */
export function totalSeconds(durations: number[], fade: number): number {
  const last = durations.at(-1)
  return last === undefined ? 0 : (starts(durations, fade).at(-1) ?? 0) + last
}

/** Seconds are cut so the link lands at or before the start; a start within 10 ms of the next second counts as it. */
export function timestamp(seconds: number): string {
  const total = Math.floor(Math.max(0, seconds) + 0.01)
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  const two = (n: number) => String(n).padStart(2, '0')
  return h > 0 ? `${String(h)}:${two(m)}:${two(s)}` : `${two(m)}:${two(s)}`
}

/** A fade fits in every track, start and end: at most half of the shortest (steps of 0.5 s), never above 10 s. */
export function maxFade(durations: number[]): number {
  if (durations.length < 2) return MAX_FADE
  return Math.min(MAX_FADE, Math.floor(Math.min(...durations)) / 2)
}

export function chaptersOf(items: ChapterInput[], fade: number): Chapter[] {
  const from = starts(
    items.map((i) => i.durationSeconds),
    fade,
  )
  return items.map((item, i) => {
    const startSeconds = from[i] ?? 0
    return { startSeconds, timestamp: timestamp(startSeconds), title: oneLine(item.title), durationSeconds: item.durationSeconds }
  })
}

/** One "timestamp title" line per chapter, to paste in a YouTube description. */
export const chaptersText = (chapters: Chapter[]) => chapters.map((c) => `${c.timestamp} ${c.title}`).join('\n')

/** Reads "MM:SS title" or "H:MM:SS title" lines back (the text may have been edited by hand). */
export function parseChapters(text: string): { seconds: number; title: string }[] {
  return text.split('\n').flatMap((line) => {
    const m = /^\s*(?:(\d+):)?(\d{1,2}):(\d{2})\s+(.+?)\s*$/.exec(line)
    return m?.[3] && m[2] && m[4] ? [{ seconds: Number(m[1] ?? 0) * 3600 + Number(m[2]) * 60 + Number(m[3]), title: m[4] }] : []
  })
}
