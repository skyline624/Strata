/**
 * Request and response types of the Video module. They mirror the brain contract
 * (modules/video/ServeurIa.Modules.Video/Dtos.cs, VideoModels.cs, Prompt/Ref2Va.cs; routes under /api/video):
 * keep them aligned with the C# DTOs. Media are ids of the shared library (`/api/media`).
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../../api/client'
import type { LoraWeight, MediaReference } from '../media/api'

const BASE = '/api/video'

export type VideoMode = 'text' | 'frames' | 'references' | 'continuation'
export type JobState = 'Queued' | 'Running' | 'Succeeded' | 'Failed' | 'Cancelled'
export type ReferenceRole = 'structure' | 'character' | 'style'
export type Transition = 'cut' | 'fade'
export type MontageProfile = '720p' | '1080p'

/**
 * `GET /api/video/models`. `state` and `licenseAccepted` come from the model store; the other fields come from
 * the engine and are null until a running engine has reported them.
 */
export interface VideoModel {
  id: string
  engineId: string
  state?: string | null
  licenseAccepted?: boolean | null
  modes?: VideoMode[] | null
  /** "17n+5" or "8n+1". */
  frameGrid?: string | null
  defaultFps?: number | null
  turbo?: boolean | null
  loras?: boolean | null
}

/** Body of `POST /sequences` and `POST /sequences/{id}/continue`. Everything but the prompt is optional. */
export interface SequenceBody {
  model?: string
  mode?: VideoMode
  prompt?: string
  negativePrompt?: string
  firstFrameMediaId?: string
  lastFrameMediaId?: string
  references?: MediaReference[]
  audioMediaId?: string
  parentSequenceId?: string
  loras?: LoraWeight[]
  width?: number
  height?: number
  frames?: number
  fps?: number
  steps?: number
  seed?: number
  guidance?: number
  turbo?: boolean
}

/** `SequenceDto`. `params` is the body that was stored (model and mode filled in). */
export interface Sequence {
  id: string
  engineId: string
  modelId: string
  mode: VideoMode
  state: JobState
  taskId: string
  mediaId?: string | null
  parentSequenceId?: string | null
  seed?: number | null
  params: SequenceBody
  createdAt: string
  endedAt?: string | null
  error?: string | null
}

/** One clip of a montage, as sent: a sequence or a library video. */
export interface MontageItemBody {
  sequenceId?: string
  mediaId?: string
  /** How the clip comes in after the previous one. */
  transition: Transition
  transitionSeconds: number
}

export interface MontageBody {
  name: string
  items: MontageItemBody[]
  musicMediaId?: string
  profile: MontageProfile
}

/** A clip as stored: resolved to a library video. */
export interface MontageItem {
  mediaId: string
  sequenceId?: string | null
  transition: Transition
  transitionSeconds: number
}

/** `MontageDto`. */
export interface Montage {
  id: string
  name: string
  items: MontageItem[]
  musicMediaId?: string | null
  profile: MontageProfile
  state: JobState
  taskId: string
  mediaId?: string | null
  error?: string | null
  createdAt: string
}

// ---- Prompt helper (POST /prompt/ref2va) ----

export interface Ref2VaReference {
  path: string
  video: boolean
  /** structure | decor | style (a character is described by the card of its LoRA). */
  role: 'structure' | 'decor' | 'style'
  description?: string
  provides?: string
  keeps?: string
  preservation?: 'fully_preserved' | 'partially_preserved' | 'weak_reference'
}

export interface Ref2VaCharacter {
  name: string
  description: string
  anatomy: string
  action: string
  gestures?: string
  placement?: string
  support?: string
  constants?: string[]
}

export interface Ref2VaRequest {
  framing: string
  style: string
  summary: string
  characters: Ref2VaCharacter[]
  references: Ref2VaReference[]
  elements: { description: string; retained: string; invented?: string; organic?: boolean }[]
  details: string[]
  sound?: string
  music?: string
  constraints: string[]
  fixedCamera: boolean
  continuation: boolean
}

export interface Ref2VaResult {
  prompt: string
  /** Tags the prompt uses: references in order, character name -> tag, set elements. */
  labels: { references: string[]; characters: Record<string, string>; elements: string[] }
}

/** Extensions of the 422 answer of the prompt helper. */
export interface Ref2VaProblem {
  code: 'field_required' | 'unknown_role' | 'unsupported_role' | 'multiple_structures' | 'structure_not_video' | 'duplicate_character' | 'unknown_preservation'
  details?: { where?: string; fields?: string[] }
}

// ---- Hooks ----

export const videoKeys = {
  models: ['video', 'models'] as const,
  sequences: ['video', 'sequences'] as const,
  sequence: (id: string) => ['video', 'sequences', id] as const,
  montages: ['video', 'montages'] as const,
}

const active = (s: JobState) => s === 'Queued' || s === 'Running'

export const useVideoModels = () => useQuery({ queryKey: videoKeys.models, queryFn: () => api<VideoModel[]>(`${BASE}/models`) })

/** Newest first; refreshed while something is queued or running. */
export const useSequences = () =>
  useQuery({
    queryKey: videoKeys.sequences,
    queryFn: () => api<Sequence[]>(`${BASE}/sequences?limit=200`),
    refetchInterval: (q) => (q.state.data?.some((x) => active(x.state)) ? 4000 : false),
  })

export const useSequence = (id: string | null) =>
  useQuery({
    queryKey: videoKeys.sequence(id ?? ''),
    queryFn: () => api<Sequence>(`${BASE}/sequences/${encodeURIComponent(id ?? '')}`),
    enabled: id !== null,
    refetchInterval: (q) => (q.state.data && active(q.state.data.state) ? 3000 : false),
  })

export function useStartSequence() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ body, continueFrom }: { body: SequenceBody; continueFrom?: string }) =>
      api<Sequence>(
        continueFrom ? `${BASE}/sequences/${encodeURIComponent(continueFrom)}/continue` : `${BASE}/sequences`,
        { method: 'POST', body },
      ),
    onSuccess: () => qc.invalidateQueries({ queryKey: videoKeys.sequences }),
  })
}

/** Cancels the task if it still runs; the video stays in the media library. */
export function useDeleteSequence() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(`${BASE}/sequences/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: videoKeys.sequences }),
  })
}

export const useMontages = () =>
  useQuery({
    queryKey: videoKeys.montages,
    queryFn: () => api<Montage[]>(`${BASE}/montages?limit=200`),
    refetchInterval: (q) => (q.state.data?.some((x) => active(x.state)) ? 4000 : false),
  })

export function useStartMontage() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (body: MontageBody) => api<Montage>(`${BASE}/montages`, { method: 'POST', body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: videoKeys.montages }),
  })
}

export function useDeleteMontage() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(`${BASE}/montages/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: videoKeys.montages }),
  })
}

export const useRef2va = () =>
  useMutation({ mutationFn: (body: Ref2VaRequest) => api<Ref2VaResult>(`${BASE}/prompt/ref2va`, { method: 'POST', body }) })
