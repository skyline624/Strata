/**
 * What a file name says about its track, as the brain reads it (TrackNames.cs): "01 - Title.mp3" is rank 1, title "Title",
 * and a trailing " (2)" is not part of the title. Only used to preview an import; the brain does the real grouping.
 */

export interface ParsedName {
  rank: number | null
  title: string
}

const RANKED = /^\s*(\d+)\s*(?:[-–—._)]\s*|\s+)(.*)$/
const RANK_ONLY = /^\s*(\d+)\s*$/
const TAKE_SUFFIX = /\s*\(\d+\)\s*$/

export function parseName(fileName: string): ParsedName {
  const name = fileName.replace(/\.[^./\\]+$/, '').trim()
  let rank: number | null = null
  let title = name
  const ranked = RANKED.exec(name)
  const only = RANK_ONLY.exec(name)
  if (ranked?.[1]) {
    rank = Number(ranked[1])
    title = ranked[2]?.trim() || name
  } else if (only?.[1]) rank = Number(only[1])
  const stripped = title.replace(TAKE_SUFFIX, '').trim()
  return { rank, title: stripped || title }
}

/** A comparable form of a title: no accents, no case, punctuation reduced to one space. */
export const titleKey = (title: string) =>
  title
    .normalize('NFD')
    .replace(/\p{Mn}/gu, '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()

export const isDescriptionFile = (fileName: string) =>
  /\.txt$/i.test(fileName) && titleKey(fileName.replace(/\.[^.]+$/, '')).includes('titre et description')

const AUDIO = /\.(mp3|wav|flac|m4a|aac|ogg|opus|wma)$/i
export const isAudioFile = (f: Pick<File, 'name' | 'type'>) => f.type.startsWith('audio/') || AUDIO.test(f.name)

export interface PreviewTrack {
  rank: number | null
  title: string
  files: string[]
}

/** What an upload will probably give: files with equal titles are takes of one track, ranked ones first. */
export function previewTracks(fileNames: string[]): PreviewTrack[] {
  const groups = new Map<string, PreviewTrack>()
  for (const name of fileNames) {
    const p = parseName(name)
    const key = titleKey(p.title)
    const known = groups.get(key)
    if (known) {
      known.files.push(name)
      known.rank ??= p.rank
    } else groups.set(key, { rank: p.rank, title: p.title, files: [name] })
  }
  return [...groups.values()].sort(
    (a, b) => (a.rank ?? Number.MAX_SAFE_INTEGER) - (b.rank ?? Number.MAX_SAFE_INTEGER) || (a.files[0] ?? '').localeCompare(b.files[0] ?? ''),
  )
}
