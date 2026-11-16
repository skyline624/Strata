import { useOutletContext } from 'react-router'
import type { RunView } from '../media/run'
import type { RefValue } from '../media/RefSlots'
import { ceilTo, resize, RATIOS, type Ratio } from '../media/util'
import type { Generation } from './api'

export type PresetId = 'draft' | 'std' | 'hq'

export const PRESET_IDS: PresetId[] = ['draft', 'std', 'hq']
export const RATIO_LIST: Ratio[] = ['1:1', '4:3', '3:4', '16:9', '9:16']
/** Keys of the engine stages, in order (the brain reports "encode", "denoise 3/20", "decode"). */
export const STAGE_KEYS = ['encode', 'denoise', 'decode'] as const
export const MAX_COUNT = 8
export const SIDE_STEP = 16

export interface Preset {
  w: number
  h: number
  steps: number
}

// shortcut: one preset table for every model (square base size, resized to the chosen ratio); add per-model rows when a model needs other sizes.
export const PRESETS: Record<PresetId, Preset> = {
  draft: { w: 768, h: 768, steps: 8 },
  std: { w: 1024, h: 1024, steps: 20 },
  hq: { w: 1328, h: 1328, steps: 40 },
}

export function presetSize(id: PresetId, ratio: Ratio): { w: number; h: number } {
  const p = PRESETS[id]
  return resize(p.w, p.h, ratio, SIDE_STEP)
}

/** Minutes of compute for one image (the engine rounds sides up to 16). Measured on one RTX 3090 at 1024 x 1024. */
export function imageMinutes(s: { w: number; h: number; steps: number }): number {
  return 0.3 + s.steps * 0.045 * ((ceilTo(s.w, SIDE_STEP) * ceilTo(s.h, SIDE_STEP)) / (1024 * 1024))
}

export function nearestRatio(w: number, h: number): Ratio {
  if (w <= 0 || h <= 0) return '1:1'
  const target = Math.log(w / h)
  let best: Ratio = '1:1'
  let gap = Infinity
  for (const r of RATIO_LIST) {
    const d = Math.abs(Math.log(RATIOS[r]) - target)
    if (d < gap) {
      gap = d
      best = r
    }
  }
  return best
}

export const randomSeed = () => Math.floor(Math.random() * 99_999)

/** Seed for "another variant": with a locked seed, the first one no image of the last batch used. */
export const nextSeed = (seed: number, count: number, lock: boolean) => (lock ? seed + Math.max(1, count) : randomSeed())

export interface CreateDraft {
  model: string
  preset: PresetId | 'custom'
  prompt: string
  negative: string
  /** edit | subject | style */
  refs: Record<string, RefValue | undefined>
  strength: number
  loras: Record<string, number>
  ratio: Ratio
  count: number
  w: number
  h: number
  steps: number
  guidance: number
  seed: number
  seedLock: boolean
}

export const INITIAL_CREATE: CreateDraft = {
  model: '',
  preset: 'draft',
  prompt: '',
  negative: '',
  refs: {},
  strength: 0.6,
  loras: {},
  ratio: '1:1',
  count: 1,
  w: PRESETS.draft.w,
  h: PRESETS.draft.h,
  steps: PRESETS.draft.steps,
  guidance: 4,
  seed: 42,
  seedLock: true,
}

/** The form that would make this generation again. `names` gives the file names of the references. */
export function draftFromGeneration(g: Generation, names: ReadonlyMap<string, string>): CreateDraft {
  const p = g.params
  const base = INITIAL_CREATE
  const w = p.width || base.w
  const h = p.height || base.h
  const steps = p.steps || base.steps
  const ratio = nearestRatio(w, h)
  const refs: CreateDraft['refs'] = {}
  for (const r of p.references ?? []) {
    if (r.role) refs[r.role] = { mediaId: r.mediaId, name: names.get(r.mediaId) ?? r.mediaId }
  }
  const match = PRESET_IDS.find((id) => {
    const size = presetSize(id, ratio)
    return size.w === w && size.h === h && PRESETS[id].steps === steps
  })
  return {
    ...base,
    model: g.modelId,
    preset: match ?? 'custom',
    prompt: p.prompt ?? '',
    negative: p.negativePrompt ?? '',
    refs,
    strength: p.strength || base.strength,
    loras: Object.fromEntries((p.loras ?? []).map((l) => [l.loraId, l.weight])),
    ratio,
    count: p.count || 1,
    w,
    h,
    steps,
    guidance: p.guidance ?? base.guidance,
    seed: p.seed ?? g.seed ?? base.seed,
    seedLock: true,
  }
}

/** A generation the layout follows (for the "in progress" pill and the progress card). */
export interface ActiveRun {
  generationId: string
  taskId: string
  /** Estimate made at launch, in minutes. */
  minutes: number
}

/** What the layout hands to its pages through the router outlet. */
export interface ImageContext {
  create: CreateDraft
  setCreate: (next: CreateDraft | ((prev: CreateDraft) => CreateDraft)) => void
  createSavedAt: Date | null
  run: ActiveRun | null
  setRun: (run: ActiveRun | null) => void
  runView: RunView
}

export const useImageContext = () => useOutletContext<ImageContext>()
