/**
 * Pure logic of the song form: the sections of the lyrics with the exact tags YuE2 expects, the checks made while
 * typing (computed here, the brain only refuses what is out of its limits), the estimates, the presets.
 */
import type { IconName } from '../../ui/Icon'
import { LIMITS, type Cot, type Song } from './songs-api'

/** Tags exactly as the model reads them (case matters). */
export const SECTION_TYPES = [
  'Intro',
  'Verse',
  'Pre-Chorus',
  'Chorus',
  'Post-Chorus',
  'Hook',
  'Bridge',
  'Interlude',
  'Break',
  'Solo',
  'Instrumental',
  'Outro',
] as const
export type SectionType = (typeof SECTION_TYPES)[number]

interface Meta {
  /** Sung or not: an instrumental section is fine empty. */
  instrumental?: true
  /** May stay empty. */
  optional?: true
  /** Length of an empty section, in seconds. */
  seconds?: number
}
export const SECTION_META: Record<SectionType, Meta> = {
  Intro: { instrumental: true, optional: true, seconds: 10 },
  Verse: {},
  'Pre-Chorus': {},
  Chorus: {},
  'Post-Chorus': {},
  Hook: {},
  Bridge: {},
  Interlude: { instrumental: true, optional: true, seconds: 12 },
  Break: { instrumental: true, optional: true, seconds: 8 },
  Solo: { instrumental: true, optional: true, seconds: 18 },
  Instrumental: { instrumental: true, optional: true, seconds: 20 },
  Outro: { optional: true, seconds: 10 },
}

export interface Section {
  id: string
  t: SectionType
  x: string
}

export const newId = () => crypto.randomUUID()
export const section = (t: SectionType, x = ''): Section => ({ id: newId(), t, x })
/** The same sections with new ids (a copy to edit, not to share). */
export const cloneSections = (a: Section[]): Section[] => a.map((s) => section(s.t, s.x))

/** Style suggestions (English, as the model reads them), by group. */
export const TAG_GROUPS = [
  { id: 'genre', tags: ['pop', 'rock', 'indie', 'electronic', 'synthwave', 'hip-hop', 'r&b', 'folk', 'jazz', 'metal', 'ambient', 'country'] },
  { id: 'mood', tags: ['uplifting', 'melancholic', 'energetic', 'dreamy', 'dark', 'romantic', 'epic', 'chill', 'nostalgic'] },
  { id: 'instruments', tags: ['piano', 'acoustic guitar', 'electric guitar', 'synth', 'drums', 'bass', 'strings', 'saxophone', 'violin'] },
  { id: 'voice', tags: ['female vocal', 'male vocal', 'breathy vocal', 'powerful vocal', 'choir', 'duet'] },
] as const

export type PresetId = 'draft' | 'standard' | 'quality'
export const PRESET_IDS: PresetId[] = ['draft', 'standard', 'quality']
export const PRESETS: Record<PresetId, { steps: number; cot: Cot; icon: IconName }> = {
  draft: { steps: 12, cot: 'off', icon: 'bolt' },
  standard: { steps: 30, cot: 'melody', icon: 'sparkle' },
  quality: { steps: 60, cot: 'full', icon: 'layers' },
}
export const COT_IDS: Cot[] = ['full', 'melody', 'off']

/** The form, as kept in the draft. */
export interface SongDraft {
  style: string
  sections: Section[]
  abcOn: boolean
  abc: string
  /** The score in the box was written by the model (the first edit makes it the user's). */
  abcGen: boolean
  cot: Cot
  steps: number
  cfg: number
  /** cfg follows the score: 1.01 without, 1 with (the fastest value). */
  cfgAuto: boolean
  seed: number
}

export const cfgFor = (abcOn: boolean) => (abcOn ? 1 : 1.01)
export const randomSeed = () => Math.floor(Math.random() * 1e9)

export const initialDraft = (): SongDraft => ({
  style: 'pop, uplifting, female vocal, bright synths, steady drums, catchy hook',
  sections: [section('Verse'), section('Chorus')],
  abcOn: false,
  abc: '',
  abcGen: false,
  cot: PRESETS.standard.cot,
  steps: PRESETS.standard.steps,
  cfg: cfgFor(false),
  cfgAuto: true,
  seed: 42,
})

/** The preset the settings match, or null when they are custom. */
export const presetOf = (d: Pick<SongDraft, 'steps' | 'cot' | 'cfgAuto'>): PresetId | null =>
  PRESET_IDS.find((k) => PRESETS[k].steps === d.steps && PRESETS[k].cot === d.cot && d.cfgAuto) ?? null

export const lines = (x: string) =>
  x
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean)

/** The lyrics as sent to the model: `[Verse]` then its lines, a blank line between sections. */
export const lyricsText = (secs: Section[]) =>
  secs.map((c) => `[${c.t}]${c.x.trim() ? `\n${lines(c.x).join('\n')}` : ''}`).join('\n\n')

/** Length of the song the lyrics describe, in seconds (YuE2 sings a line in about 5 s). */
export const songSeconds = (secs: Section[]) =>
  secs.reduce((total, c) => {
    const n = lines(c.x).length
    return total + (n ? Math.max(8, n * 5.2) : (SECTION_META[c.t].seconds ?? 0))
  }, 0)

export const MAX_SECONDS = 360
export const WARN_SECONDS = 300
const MAX_SECTIONS = 14
const MAX_LINE = 80
const MAX_LINES = 12
const MAX_TAGS = 12

export const splitTags = (s: string) =>
  s
    .split(',')
    .map((x) => x.trim())
    .filter(Boolean)
export const hasTag = (s: string, tag: string) => splitTags(s).some((x) => x.toLowerCase() === tag.toLowerCase())
/** Adds the tag to the style, or removes it when it is there. */
export function toggleTag(style: string, tag: string): string {
  const tags = splitTags(style)
  const i = tags.findIndex((x) => x.toLowerCase() === tag.toLowerCase())
  if (i >= 0) tags.splice(i, 1)
  else tags.push(tag)
  return tags.join(', ')
}

/** Rough compute time of a song, in seconds (one RTX 3090): steps, planning and cfg above 1 (twice the tokens) cost. */
export function estimateSeconds(songSecs: number, o: { steps: number; cot: Cot; cfg: number; abcOn: boolean }): number {
  const stepFactor = (o.steps / 30) * 0.6 + 0.4
  const cotFactor = { full: 1.15, melody: 1, off: 0.85 }[o.cot]
  const cfgFactor = o.cfg === 1 ? 0.6 : 1
  const abcFactor = o.abcOn ? 0.9 : 1
  return Math.max(10, Math.round((songSecs / 60) * 120 * stepFactor * cotFactor * cfgFactor * abcFactor))
}

/** Compute time of a song already made, from its lyrics and settings. */
export const estimateOfSong = (x: Song) =>
  estimateSeconds(Math.max(30, songSeconds(parseLyrics(x.lyrics).sections)), {
    steps: x.steps,
    cot: x.chainOfThought,
    cfg: x.cfg ?? cfgFor(false),
    abcOn: x.abcScore !== null,
  })

/** "45 s", "2 min 05 s". */
export function humanSeconds(sec: number): string {
  const s = Math.max(0, Math.round(sec))
  return s < 60 ? `${String(s)} s` : `${String(Math.floor(s / 60))} min${s % 60 ? ` ${String(s % 60).padStart(2, '0')} s` : ''}`
}

/** What the checks found, as ids the page turns into copy. */
export interface Flag {
  level: 'err' | 'warn'
  id: string
  params?: Record<string, number | string>
  fix?: 'addChorus' | 'stripAccents'
}
export interface SectionFlag {
  id: 'empty' | 'longLines' | 'manyLines'
  count?: number
}
export type Blocker = 'noStyle' | 'noSection' | 'noLyrics' | 'tooLong' | 'noAbc' | 'abcTooLong' | 'abcNeedsCot'

export interface Analysis {
  /** Lyrics-wide alerts. */
  flags: Flag[]
  /** Alerts of each section, by section id. */
  perSection: Record<string, SectionFlag[]>
  /** Alerts on the style text. */
  styleFlags: Flag[]
  /** What stops the Generate button, most important first. */
  blockers: Blocker[]
  seconds: number
  chars: number
  tagCount: number
}

const ACCENTS = /[\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF\u0152\u0153]/
const OTHER_SCRIPTS = /\p{Script=Cyrillic}|\p{Script=Hebrew}|\p{Script=Arabic}|\p{Script=Devanagari}|\p{Script=Thai}|\p{Script=Hiragana}|\p{Script=Katakana}|\p{Script=Hangul}/u
const CHINESE = /\p{Script=Han}/u

export function analyze(d: Pick<SongDraft, 'style' | 'sections' | 'abcOn' | 'abc' | 'cot'>): Analysis {
  const secs = d.sections
  const all = secs.map((s) => s.x).join('\n')
  const chars = lyricsText(secs).length
  const seconds = songSeconds(secs)
  const flags: Flag[] = []
  const blockers: Blocker[] = []
  const perSection: Record<string, SectionFlag[]> = {}

  if (!d.style.trim()) blockers.push('noStyle')
  if (secs.length === 0) blockers.push('noSection')
  else if (!secs.some((s) => lines(s.x).length > 0)) blockers.push('noLyrics')
  if (chars > LIMITS.lyrics) blockers.push('tooLong')
  if (d.abcOn) {
    if (!d.abc.trim()) blockers.push('noAbc')
    else if (d.abc.length > LIMITS.abc) blockers.push('abcTooLong')
    // The brain refuses a score when the model does not plan.
    if (d.cot === 'off') blockers.push('abcNeedsCot')
  }

  for (const s of secs) {
    const w: SectionFlag[] = []
    const ls = lines(s.x)
    if (ls.length === 0 && !SECTION_META[s.t].optional) w.push({ id: 'empty' })
    const long = ls.filter((l) => l.length > MAX_LINE).length
    if (long) w.push({ id: 'longLines', count: long })
    if (ls.length > MAX_LINES) w.push({ id: 'manyLines' })
    perSection[s.id] = w
  }

  if (chars > LIMITS.lyrics) flags.push({ level: 'err', id: 'tooLong', params: { chars, max: LIMITS.lyrics } })
  if (seconds > MAX_SECONDS) flags.push({ level: 'err', id: 'tooLongSong', params: { seconds } })
  else if (seconds > WARN_SECONDS) flags.push({ level: 'warn', id: 'nearMax', params: { seconds } })
  if (secs.length > MAX_SECTIONS) flags.push({ level: 'warn', id: 'manySections', params: { count: secs.length } })
  const hasVerse = secs.some((s) => s.t === 'Verse')
  const hasChorus = secs.some((s) => s.t === 'Chorus')
  if (secs.length > 0 && !hasVerse && !hasChorus) flags.push({ level: 'warn', id: 'noStructure', fix: 'addChorus' })
  else if (secs.length > 0 && !hasChorus) flags.push({ level: 'warn', id: 'noChorus', fix: 'addChorus' })
  if (ACCENTS.test(all)) flags.push({ level: 'warn', id: 'accents', fix: 'stripAccents' })
  if (OTHER_SCRIPTS.test(all)) flags.push({ level: 'warn', id: 'scripts' })
  if (/[A-Za-z]{3}/.test(all) && CHINESE.test(all)) flags.push({ level: 'warn', id: 'mixed' })

  const styleFlags: Flag[] = []
  const tags = splitTags(d.style)
  if (/[\u0080-\uFFFF]/.test(d.style)) styleFlags.push({ level: 'warn', id: 'styleEnglish' })
  if (tags.length > MAX_TAGS) styleFlags.push({ level: 'warn', id: 'styleMany' })

  return { flags, perSection, styleFlags, blockers, seconds, chars, tagCount: tags.length }
}

/** Name of the downloaded file. */
export const fileNameOf = (title: string) => `${title.replace(/[\\/:*?"<>|]+/g, ' ').trim() || 'song'}.wav`

export const stripAccents = (x: string) =>
  x
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/œ/g, 'oe')
    .replace(/Œ/g, 'Oe')
    .replace(/æ/g, 'ae')

const ALIAS: Record<string, SectionType> = {
  couplet: 'Verse',
  strophe: 'Verse',
  refrain: 'Chorus',
  pont: 'Bridge',
  'pré-refrain': 'Pre-Chorus',
  'pre-refrain': 'Pre-Chorus',
  prechorus: 'Pre-Chorus',
  'pre chorus': 'Pre-Chorus',
  postchorus: 'Post-Chorus',
  'post chorus': 'Post-Chorus',
  conclusion: 'Outro',
  fin: 'Outro',
  introduction: 'Intro',
  pause: 'Break',
  accroche: 'Hook',
}
const CANON = new Map(SECTION_TYPES.map((x) => [x.toLowerCase(), x]))

export interface ParsedLyrics {
  sections: Section[]
  /** "[verse] → [Verse]": what was corrected. */
  fixes: string[]
  /** Tags that no section matches (read as [Verse]). */
  unknown: string[]
}

/** Tagged text ("[verse]", "[Chorus 2]") to sections: tags are put in the exact case, text without a tag starts a verse. */
export function parseLyrics(text: string): ParsedLyrics {
  const sections: Section[] = []
  const fixes: string[] = []
  const unknown: string[] = []
  let cur: Section | null = null
  for (const raw of text.replace(/\r/g, '').split('\n')) {
    const l = raw.trim()
    const m = /^\[([^\]]+)\]$/.exec(l)
    if (m?.[1] !== undefined) {
      const name = m[1].trim().replace(/\s*\d+$/, '').toLowerCase()
      const known = CANON.get(name)
      const type = known ?? ALIAS[name]
      if (!type) unknown.push(m[1])
      if (!known || `[${type ?? ''}]` !== l) fixes.push(`${l} → [${type ?? 'Verse'}]`)
      cur = section(type ?? 'Verse')
      sections.push(cur)
      continue
    }
    if (!l) continue
    if (!cur) {
      cur = section('Verse')
      sections.push(cur)
      fixes.push('→ [Verse]')
    }
    cur.x += (cur.x ? '\n' : '') + l
  }
  return { sections, fixes, unknown }
}

/** The title of a song: the first line of its first chorus, else of its first sung section. */
export function autoTitle(secs: Section[], fallback: string): string {
  const pick = secs.find((s) => s.t === 'Chorus' && lines(s.x).length) ?? secs.find((s) => lines(s.x).length)
  const first = pick ? (lines(pick.x)[0] ?? '') : ''
  const line = first.replace(/[,.!?;:，。！？]+$/, '')
  if (!line) return fallback
  return line.length > 34 ? `${line.slice(0, 32).trim()}…` : line
}

/** The title of a saved song, from its lyrics. */
export const songTitle = (s: Pick<Song, 'lyrics'>, fallback: string) => autoTitle(parseLyrics(s.lyrics).sections, fallback)

/** The form that would make this song again. The score is not carried (the model writes its own unless one is chosen). */
export function draftFromSong(s: Song): SongDraft {
  const parsed = parseLyrics(s.lyrics).sections
  return {
    style: s.style,
    sections: parsed.length ? parsed : [section('Verse')],
    abcOn: false,
    abc: '',
    abcGen: false,
    cot: s.chainOfThought,
    steps: s.steps,
    cfg: s.cfg ?? cfgFor(false),
    cfgAuto: s.cfg === null || s.cfg === cfgFor(false),
    seed: s.seed ?? randomSeed(),
  }
}

/** The family of an engine failure, to give the person a way out. */
export type FailureKind = 'context' | 'memory' | 'weights' | 'other'
export function failureKind(message: string): FailureKind {
  if (/context|contexte/i.test(message)) return 'context'
  if (/out of memory|outofmemory|oom|mémoire/i.test(message)) return 'memory'
  if (/weights|poids|not found|introuvable|no such file/i.test(message)) return 'weights'
  return 'other'
}
