/**
 * Request and response types of the Image module (routes under /api/image). Implemented by modules/image/ServeurIa.Modules.Image;
 * this file is the contract the brain implements, in the shape of the Video module
 * (modules/video/ServeurIa.Modules.Video/Dtos.cs) and of protos/image/v1/image.proto. Media are ids of the shared
 * library (`/api/media`).
 *
 * Routes (scope `image`, errors are ProblemDetails):
 *   GET    /api/image/models                              -> ImageModel[]
 *   POST   /api/image/generations         GenerationBody  -> 202 Generation (taskId: follow /api/tasks/{taskId}/events)
 *   GET    /api/image/generations?state=&model=&limit=&offset=  -> Generation[] (newest first, 50 by default, 200 max)
 *   GET    /api/image/generations/{id}                    -> Generation (mediaIds grows as each image is finished)
 *   DELETE /api/image/generations/{id}                    -> 204; cancels the task if it runs, deletes the record and
 *                                                            its images from the library (409 if a video uses one)
 *   DELETE /api/image/generations/{id}/images/{mediaId}   -> 204; removes one image (and the record when it was the last)
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../../api/client'
import type { LoraWeight, MediaReference } from '../media/api'
import type { JobState } from '../video/api'

const BASE = '/api/image'

/** edit = image-to-image source, subject = what to keep, style = overall look. */
export type ImageRole = 'edit' | 'subject' | 'style'

/**
 * `GET /api/image/models`. `state` and `licenseAccepted` come from the model store; the other fields come from
 * the engine (ImageModelInfo) and are null until a running engine has reported them.
 */
export interface ImageModel {
  id: string
  engineId: string
  state?: string | null
  licenseAccepted?: boolean | null
  imageToImage?: boolean | null
  loras?: boolean | null
  /** Most images per generation. */
  maxCount?: number | null
}

/** Body of `POST /generations`. Everything but the prompt is optional (zero or missing = engine default). */
export interface GenerationBody {
  model?: string
  prompt?: string
  negativePrompt?: string
  /** Roles: edit | subject | style. */
  references?: MediaReference[]
  /** Image-to-image strength in [0, 1]; only meaningful with an "edit" reference. */
  strength?: number
  width?: number
  height?: number
  steps?: number
  guidance?: number
  /** Image i uses seed + i. */
  seed?: number
  count?: number
  loras?: LoraWeight[]
}

/** `GenerationDto`. `params` is the stored body (model filled in). */
export interface Generation {
  id: string
  engineId: string
  modelId: string
  state: JobState
  taskId: string
  /** Finished images, in order; grows while the generation runs. */
  mediaIds: string[]
  seed?: number | null
  params: GenerationBody
  createdAt: string
  endedAt?: string | null
  error?: string | null
}

export const imageKeys = {
  models: ['image', 'models'] as const,
  generations: ['image', 'generations'] as const,
  generation: (id: string) => ['image', 'generations', id] as const,
}

const active = (s: JobState) => s === 'Queued' || s === 'Running'

export const useImageModels = () => useQuery({ queryKey: imageKeys.models, queryFn: () => api<ImageModel[]>(`${BASE}/models`) })

/** Newest first; refreshed while something is queued or running. */
export const useGenerations = () =>
  useQuery({
    queryKey: imageKeys.generations,
    queryFn: () => api<Generation[]>(`${BASE}/generations?limit=200`),
    refetchInterval: (q) => (q.state.data?.some((x) => active(x.state)) ? 4000 : false),
  })

/** One generation; refetched on a timer while it runs (the pages also refetch on each task event). */
export const useGeneration = (id: string | null) =>
  useQuery({
    queryKey: imageKeys.generation(id ?? ''),
    queryFn: () => api<Generation>(`${BASE}/generations/${encodeURIComponent(id ?? '')}`),
    enabled: id !== null,
    refetchInterval: (q) => (q.state.data && active(q.state.data.state) ? 3000 : false),
  })

export function useStartGeneration() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (body: GenerationBody) => api<Generation>(`${BASE}/generations`, { method: 'POST', body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: imageKeys.generations }),
  })
}

export function useDeleteGeneration() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(`${BASE}/generations/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    onSuccess: async () => {
      await qc.invalidateQueries({ queryKey: ['image'] })
      await qc.invalidateQueries({ queryKey: ['media'] })
    },
  })
}

export function useDeleteGeneratedImage() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (p: { generationId: string; mediaId: string }) =>
      api<void>(`${BASE}/generations/${encodeURIComponent(p.generationId)}/images/${encodeURIComponent(p.mediaId)}`, { method: 'DELETE' }),
    onSuccess: async () => {
      await qc.invalidateQueries({ queryKey: ['image'] })
      await qc.invalidateQueries({ queryKey: ['media'] })
    },
  })
}
