/**
 * Shared media library and LoRA store, used by the Video and Image modules.
 * These types mirror the brain contract (GET/POST/DELETE /api/media, /api/loras): align them with
 * the C# DTOs once the endpoints exist.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api, apiForm } from '../../api/client'

export type MediaKind = 'video' | 'image' | 'audio' | 'model'

/** One content-addressed file of the account (`MediaView`). */
export interface MediaItem {
  id: string
  kind: MediaKind
  mimeType: string
  bytes: number
  sha256: string
  width?: number | null
  height?: number | null
  durationSeconds?: number | null
  originalName?: string | null
  createdAt: string
  url: string
  thumbnailUrl: string
  sheetUrl: string
}

/** Free-form card stored with a LoRA (`card`); every key is optional. */
export interface LoraCard {
  step?: string
  recommendedWeight?: number
  note?: string
}

/** `LoraDto` of `GET /api/loras` (the LoRA store shared by the Video and Image modules). */
export interface Lora {
  id: string
  name: string
  /** Model id the LoRA was trained for. */
  baseModel: string
  bytes: number
  sha256: string
  card?: LoraCard | null
  source: 'imported' | 'uploaded'
  createdAt: string
}

export interface LoraWeight {
  loraId: string
  weight: number
}

/** A reference file given to a generation, with its role. */
export interface MediaReference {
  mediaId: string
  role?: string | null
}

export const mediaKeys = {
  all: ['media'] as const,
  kind: (kind: MediaKind) => ['media', kind] as const,
  loras: ['media', 'loras'] as const,
}

export const mediaUrl = (id: string) => `/api/media/${encodeURIComponent(id)}`
export const thumbnailUrl = (id: string) => `${mediaUrl(id)}/thumbnail`
export const sheetUrl = (id: string) => `${mediaUrl(id)}/sheet`

export const useMedia = (kind: MediaKind) =>
  useQuery({ queryKey: mediaKeys.kind(kind), queryFn: () => api<MediaItem[]>(`/api/media?kind=${kind}&limit=200`) })

export const useLoras = () => useQuery({ queryKey: mediaKeys.loras, queryFn: () => api<Lora[]>('/api/loras') })

export function useUploadMedia() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (file: File) => {
      const form = new FormData()
      form.append('file', file, file.name)
      return apiForm<MediaItem>('/api/media', form)
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: mediaKeys.all }),
  })
}

/** 409 means the file is still used by a sequence or a montage. */
export function useDeleteMedia() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(mediaUrl(id), { method: 'DELETE' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: mediaKeys.all }),
  })
}

/**
 * Ids of the images made by the Image module (`mediaIds` of GET /api/image/generations), so the video
 * library does not list them as imports. A failing call just means "none".
 */
export const useGeneratedImageIds = () =>
  useQuery({
    queryKey: ['image', 'generations', 'media-ids'] as const,
    queryFn: async () => {
      try {
        const all = await api<{ mediaIds: string[] }[]>('/api/image/generations?limit=200')
        return new Set(all.flatMap((g) => g.mediaIds))
      } catch {
        return new Set<string>()
      }
    },
  })

/** Name shown for a file: the original name, else its id. */
export const mediaName = (m: MediaItem) => m.originalName ?? m.id
