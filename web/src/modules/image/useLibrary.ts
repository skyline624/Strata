import { useMemo } from 'react'
import { useMedia, type MediaItem } from '../media/api'
import { useGenerations, type Generation } from './api'

/**
 * `id` is what the `sel` search param holds: the file id for an image or an import, the generation id for a failure.
 */
export type LibItem =
  | { type: 'image'; id: string; at: string; generation: Generation; index: number; media?: MediaItem | undefined }
  | { type: 'failed'; id: string; at: string; generation: Generation }
  | { type: 'import'; id: string; at: string; media: MediaItem }

/**
 * The image library: one entry per image of each generation, the generations that produced nothing
 * (failed or cancelled), and the image files nobody generated (imports), newest first.
 */
export function useImageLibrary() {
  const generations = useGenerations()
  const images = useMedia('image')

  const items = useMemo<LibItem[]>(() => {
    const media = new Map((images.data ?? []).map((m) => [m.id, m]))
    const taken = new Set<string>()
    const out: LibItem[] = []
    for (const generation of generations.data ?? []) {
      for (const id of generation.mediaIds) taken.add(id)
      generation.mediaIds.forEach((id, index) => {
        out.push({ type: 'image', id, at: generation.createdAt, generation, index, media: media.get(id) })
      })
      const lost = generation.state === 'Failed' || generation.state === 'Cancelled'
      if (lost && generation.mediaIds.length === 0) out.push({ type: 'failed', id: generation.id, at: generation.createdAt, generation })
    }
    for (const m of media.values()) {
      if (!taken.has(m.id)) out.push({ type: 'import', id: m.id, at: m.createdAt, media: m })
    }
    // Stable: images of one generation keep their order, generations are newest first.
    return out.sort((a, b) => b.at.localeCompare(a.at))
  }, [generations.data, images.data])

  return {
    items,
    isPending: generations.isPending || images.isPending,
    isFetching: generations.isFetching || images.isFetching,
    error: generations.error ?? images.error,
    generations: generations.data ?? [],
    media: images.data ?? [],
  }
}
