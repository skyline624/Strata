import { useMemo } from 'react'
import { useGeneratedImageIds, useMedia, type MediaItem } from '../media/api'
import { useMontages, useSequences, type Montage, type Sequence } from './api'

export type LibItem =
  | { type: 'sequence'; id: string; at: string; sequence: Sequence; media?: MediaItem | undefined }
  | { type: 'montage'; id: string; at: string; montage: Montage; media?: MediaItem | undefined }
  | { type: 'import'; id: string; at: string; media: MediaItem }

/** Card title: the prompt, the file name or the montage name. */
export const titleOf = (i: LibItem, fallback: string): string =>
  i.type === 'import' ? (i.media.originalName ?? i.media.id) : i.type === 'montage' ? i.montage.name : i.sequence.params.prompt?.trim() || fallback

/**
 * The video library: sequences and montages (with their file), plus the library files nobody produced
 * (videos and images the user imported), newest first.
 */
export function useVideoLibrary() {
  const sequences = useSequences()
  const montages = useMontages()
  const videos = useMedia('video')
  const images = useMedia('image')
  const generated = useGeneratedImageIds()

  const items = useMemo<LibItem[]>(() => {
    const media = new Map([...(videos.data ?? []), ...(images.data ?? [])].map((m) => [m.id, m]))
    const taken = new Set<string>()
    const out: LibItem[] = []
    for (const sequence of sequences.data ?? []) {
      if (sequence.mediaId) taken.add(sequence.mediaId)
      out.push({ type: 'sequence', id: sequence.id, at: sequence.createdAt, sequence, media: sequence.mediaId ? media.get(sequence.mediaId) : undefined })
    }
    for (const montage of montages.data ?? []) {
      if (montage.mediaId) taken.add(montage.mediaId)
      out.push({ type: 'montage', id: montage.id, at: montage.createdAt, montage, media: montage.mediaId ? media.get(montage.mediaId) : undefined })
    }
    for (const m of media.values()) {
      if (!taken.has(m.id) && !generated.data?.has(m.id)) out.push({ type: 'import', id: m.id, at: m.createdAt, media: m })
    }
    return out.sort((a, b) => b.at.localeCompare(a.at))
  }, [sequences.data, montages.data, videos.data, images.data, generated.data])

  const pending = sequences.isPending || montages.isPending || videos.isPending || images.isPending
  const error = sequences.error ?? montages.error ?? videos.error ?? images.error
  return { items, isPending: pending, error, sequences: sequences.data ?? [], montages: montages.data ?? [] }
}
