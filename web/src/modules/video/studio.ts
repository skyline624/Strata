import { useOutletContext } from 'react-router'
import type { RefValue } from '../media/RefSlots'
import type { RunView } from '../media/run'
import { ratioOf, type Ratio } from '../media/util'
import type { MontageProfile, Sequence, SequenceBody, Transition, VideoMode, VideoModel } from './api'

/** Keys of the engine stages, in order (the brain reports "encode", "denoise 3/6", "decode", "mux"). */
export const STAGE_KEYS = ['encode', 'denoise', 'decode', 'mux'] as const

export type PresetId = 'draft' | 'std' | 'hq'

// ---- Model knowledge kept on the client ----
// The brain only reports what a running engine says about its models (and nothing before it started),
// so the known models carry defaults here. shortcut: unknown models get the LTX defaults, add a row when one ships.

export interface Preset {
  w: number
  h: number
  seconds: number
  steps: number
  turbo?: boolean
}

const LTX_PRESETS: Record<PresetId, Preset> = {
  draft: { w: 640, h: 352, seconds: 3, steps: 8 },
  std: { w: 1024, h: 576, seconds: 5, steps: 8 },
  hq: { w: 1280, h: 704, seconds: 5, steps: 12 },
}
const PRESETS: Record<string, Record<PresetId, Preset>> = {
  'minimax-h3': {
    draft: { w: 768, h: 432, seconds: 4, steps: 6, turbo: true },
    std: { w: 1024, h: 576, seconds: 8, steps: 6, turbo: true },
    hq: { w: 1024, h: 576, seconds: 8, steps: 20, turbo: false },
  },
  'ltx-2.5': LTX_PRESETS,
}
export const presetsFor = (modelId: string) => PRESETS[modelId] ?? LTX_PRESETS

/** Minutes of compute per second of video, per diffusion step, at 768 x 432. */
const SPEED: Record<string, number> = { 'minimax-h3': 0.19, 'ltx-2.5': 0.04 }

const KNOWN: Record<string, Required<Omit<VideoModel, 'id' | 'engineId' | 'state' | 'licenseAccepted'>>> = {
  'minimax-h3': { modes: ['text', 'frames', 'references', 'continuation'], frameGrid: '17n+5', defaultFps: 24, turbo: true, loras: true },
  'ltx-2.5': { modes: ['text', 'frames', 'continuation'], frameGrid: '8n+1', defaultFps: 24, turbo: false, loras: false },
}

export interface Capabilities {
  modes: VideoMode[]
  grid: [number, number]
  fps: number
  turbo: boolean
  loras: boolean
  references: boolean
  /** An imposed soundtrack goes with the reference mode. */
  musicInput: boolean
}

export function capabilities(model: VideoModel | undefined): Capabilities {
  const known = KNOWN[model?.id ?? ''] ?? KNOWN['ltx-2.5']
  const modes = model?.modes ?? known?.modes ?? []
  const m = /^(\d+)n\+(\d+)$/.exec(model?.frameGrid ?? known?.frameGrid ?? '8n+1')
  return {
    modes,
    grid: [Number(m?.[1] ?? 8), Number(m?.[2] ?? 1)],
    fps: model?.defaultFps ?? known?.defaultFps ?? 24,
    turbo: model?.turbo ?? known?.turbo ?? false,
    loras: model?.loras ?? known?.loras ?? false,
    references: modes.includes('references'),
    musicInput: modes.includes('references'),
  }
}

const ceil32 = (v: number) => Math.ceil(v / 32) * 32

/** Frame count on the model grid, real duration, file size (the engine rounds sides up to 32) and compute estimate. */
export function plan(modelId: string, caps: Capabilities, s: { w: number; h: number; seconds: number; steps: number }) {
  const [a, b] = caps.grid
  const n = Math.max(1, Math.round((s.seconds * caps.fps - b) / a))
  const frames = a * n + b
  const ow = ceil32(s.w)
  const oh = ceil32(s.h)
  const minutes = 0.5 + s.seconds * s.steps * (SPEED[modelId] ?? 0.1) * ((ow * oh) / (768 * 432))
  return { frames, real: frames / caps.fps, ow, oh, minutes }
}

// ---- State shared by the three spaces (kept by the layout, saved in localStorage) ----

export interface GuidedFields {
  style: string
  framing: string
  summary: string
  structureProvides: string
  structureKeeps: string
  styleDescription: string
  characterName: string
  characterDescription: string
  characterAnatomy: string
  characterAction: string
  constraints: string
  fixedCamera: boolean
}

export interface CreateDraft {
  model: string
  preset: PresetId | 'custom'
  prompt: string
  guided: boolean
  guide: GuidedFields
  /** structure | character | style */
  refs: Record<string, RefValue | undefined>
  loras: Record<string, number>
  turbo: boolean
  ratio: Ratio
  seconds: number
  w: number
  h: number
  steps: number
  seed: number
  seedLock: boolean
  audio: 'native' | 'music'
  music?: RefValue | undefined
  /** Set when the form continues a previous sequence. */
  parent?: { id: string; title: string } | undefined
}

export const EMPTY_GUIDE: GuidedFields = {
  style: '',
  framing: '',
  summary: '',
  structureProvides: '',
  structureKeeps: '',
  styleDescription: '',
  characterName: '',
  characterDescription: '',
  characterAnatomy: '',
  characterAction: '',
  constraints: '',
  fixedCamera: true,
}

export const INITIAL_CREATE: CreateDraft = {
  model: '',
  preset: 'draft',
  prompt: '',
  guided: false,
  guide: EMPTY_GUIDE,
  refs: {},
  loras: {},
  turbo: true,
  ratio: '16:9',
  seconds: 4,
  w: 768,
  h: 432,
  steps: 6,
  seed: 42,
  seedLock: true,
  audio: 'native',
}

export interface MontageClip {
  mediaId: string
  sequenceId?: string
  /** How this clip comes in after the previous one (ignored for the first). */
  transition: Transition
}

export interface MontageDraft {
  name: string
  clips: MontageClip[]
  music?: { mediaId: string; name: string; durationSeconds: number } | undefined
  profile: MontageProfile
  /** mediaId of the selected clip. */
  selected?: string | undefined
  /** Timeline zoom, pixels per second. */
  pps: number
}

export const INITIAL_MONTAGE: MontageDraft = { name: '', clips: [], profile: '720p', pps: 34 }

/** A generation or a render the layout follows (for the "in progress" pill and the progress card). */
export interface ActiveRun {
  /** Sequence id (generation) or montage id (render). */
  id: string
  taskId: string
  /** Estimate made at launch, in minutes. */
  minutes?: number
}

/** What the layout hands to its pages through the router outlet. */
export interface VideoContext {
  create: CreateDraft
  setCreate: (next: CreateDraft | ((prev: CreateDraft) => CreateDraft)) => void
  createSavedAt: Date | null
  montage: MontageDraft
  setMontage: (next: MontageDraft | ((prev: MontageDraft) => MontageDraft)) => void
  run: ActiveRun | null
  setRun: (run: ActiveRun | null) => void
  /** Live view of the generation task. */
  runView: RunView
  renderRun: ActiveRun | null
  setRenderRun: (run: ActiveRun | null) => void
}

export const useVideoContext = () => useOutletContext<VideoContext>()

// ---- Drafts made from an existing sequence ----

const titleFrom = (p: SequenceBody) => (p.prompt ?? '').slice(0, 60)

/** The form that would make this sequence again. `names` gives the file names of the library media. */
export function draftFromSequence(seq: Sequence, names: ReadonlyMap<string, string>): CreateDraft {
  const p = seq.params
  const model = p.model ?? seq.modelId
  const w = p.width ?? INITIAL_CREATE.w
  const h = p.height ?? INITIAL_CREATE.h
  const fps = p.fps ?? 24
  const seconds = Math.max(2, Math.min(15, Math.round((p.frames ?? 97) / fps)))
  const steps = p.steps ?? INITIAL_CREATE.steps
  const refs: CreateDraft['refs'] = {}
  for (const r of p.references ?? []) {
    if (r.role) refs[r.role] = { mediaId: r.mediaId, name: names.get(r.mediaId) ?? r.mediaId }
  }
  const match = (Object.entries(presetsFor(model)) as [PresetId, Preset][]).find(
    ([, pr]) => pr.w === w && pr.h === h && pr.seconds === seconds && pr.steps === steps,
  )
  return {
    ...INITIAL_CREATE,
    model,
    preset: match?.[0] ?? 'custom',
    prompt: p.prompt ?? '',
    refs,
    loras: Object.fromEntries((p.loras ?? []).map((l) => [l.loraId, l.weight])),
    turbo: p.turbo ?? false,
    ratio: ratioOf(w, h),
    seconds,
    w,
    h,
    steps,
    seed: p.seed ?? seq.seed ?? INITIAL_CREATE.seed,
    seedLock: true,
    audio: p.audioMediaId ? 'music' : 'native',
    music: p.audioMediaId ? { mediaId: p.audioMediaId, name: names.get(p.audioMediaId) ?? p.audioMediaId } : undefined,
  }
}

/** The form that continues this sequence: same model and size (locked), next seed, new text. */
export function continuationDraft(seq: Sequence, names: ReadonlyMap<string, string>): CreateDraft {
  const base = draftFromSequence(seq, names)
  return {
    ...base,
    preset: 'custom',
    prompt: '',
    refs: {},
    audio: 'native',
    music: undefined,
    seed: base.seed + 1,
    parent: { id: seq.id, title: titleFrom(seq.params) || seq.id },
  }
}
