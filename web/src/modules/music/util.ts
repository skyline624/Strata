import type { Playlist, Track } from './api'

/** A length of music: "12 min", "1 h 05". */
export function length(seconds: number): string {
  const total = Math.max(0, Math.round(seconds))
  if (total < 3600) return `${String(Math.max(1, Math.round(total / 60)))} min`
  return `${String(Math.floor(total / 3600))} h ${String(Math.round((total % 3600) / 60)).padStart(2, '0')}`
}

const LINK = /^(https?:\/\/|www\.|youtu\.?be|youtube\.com)\S*$/i

/** The first line of the source that is not a link: the title of the original video. */
export const sourceTitle = (source: string) =>
  source
    .split('\n')
    .map((l) => l.trim())
    .find((l) => l && !LINK.test(l)) ?? ''

/** Texts of the thumbnail when none is typed: the title of the video (or the name) cut at its "|" (before: title, after: subtitle). */
export function thumbnailTexts(o: { name: string; videoTitle: string; title: string; subtitle: string }): { title: string; subtitle: string } {
  const base = (o.videoTitle.trim() || o.name).split('|')
  const rest = base.slice(1).join('|').trim()
  const own = o.title.trim()
  return { title: own || (base[0] ?? '').trim(), subtitle: o.subtitle.trim() || (own ? '' : rest) }
}

/** The description as it is pasted into YouTube: chapters added when the text does not carry them, then the channel links. */
export function fullDescription(description: string, chapters: string, links: string): string {
  const text = description.trim()
  const chap = chapters.trim()
  const parts = chap && !text.includes(chap) ? [text, `\u{1F4FB} Playlist:\n${chap}`] : [text]
  return [...parts, links.trim()].filter(Boolean).join('\n\n')
}

/** A new video title replaces the old one on the first line of the description (the LLM writes it there). */
export function retitle(description: string, oldTitle: string, newTitle: string): string {
  const [first = '', ...rest] = description.split('\n')
  return oldTitle && first.trim() === oldTitle.trim() ? [newTitle, ...rest].join('\n') : description
}

export type StepKey = 'morceaux' | 'recomposer' | 'publication'
export const STEPS: StepKey[] = ['morceaux', 'recomposer', 'publication']

export interface Progress {
  /** Done flags of the three steps. */
  done: [boolean, boolean, boolean]
  /** Step to open (1..3). */
  current: 1 | 2 | 3
  label: 'draft' | 'pickTakes' | 'finish' | 'ready' | 'publish' | 'rendered' | 'composing' | 'rendering' | 'failed'
  tone: 'neutral' | 'accent' | 'warn' | 'ok' | 'danger'
}

/** Where a playlist stands, from what the brain says (works for a list item as for a detail). */
export function progressOf(p: Playlist): Progress {
  const n = p.trackCount
  const k = p.retainedCount
  const done: Progress['done'] = [n > 0 && k === n, p.assembly.mediaId !== null, p.publication.videoMediaId !== null]
  const running = (state: string | null) => state === 'Queued' || state === 'Running'
  if (running(p.assembly.job.state)) return { done, current: 2, label: 'composing', tone: 'accent' }
  if (running(p.publication.video.state)) return { done, current: 3, label: 'rendering', tone: 'accent' }
  if (p.assembly.job.state === 'Failed') return { done, current: 2, label: 'failed', tone: 'danger' }
  if (p.publication.video.state === 'Failed') return { done, current: 3, label: 'failed', tone: 'danger' }
  if (done[2]) return { done, current: 3, label: 'rendered', tone: 'ok' }
  if (done[1]) return { done, current: 3, label: 'publish', tone: 'accent' }
  if (done[0]) return { done, current: 2, label: 'ready', tone: 'accent' }
  if (n > 0 && k > 0) return { done, current: 1, label: 'finish', tone: 'warn' }
  if (n > 0) return { done, current: 1, label: 'pickTakes', tone: 'warn' }
  return { done, current: 1, label: 'draft', tone: 'neutral' }
}

/** Track label: its title, else the one of the source playlist. */
export const trackLabel = (t: Pick<Track, 'title' | 'originalTitle'>) => t.title || t.originalTitle

/** Move one item of a list. */
export function move<T>(list: T[], from: number, to: number): T[] {
  if (from === to || from < 0 || to < 0 || from >= list.length || to >= list.length) return list
  const next = [...list]
  const [item] = next.splice(from, 1)
  if (item !== undefined) next.splice(to, 0, item)
  return next
}
