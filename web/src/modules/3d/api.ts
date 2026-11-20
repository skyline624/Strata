/**
 * Request and response types of the 3D module (routes under /api/3d, scope `3d`, errors are ProblemDetails).
 * Media are ids of the shared library (`/api/media`).
 *
 *   GET  /api/3d/options             -> Model3dOptions (what the form may offer, and the defaults)
 *   POST /api/3d/models  Model3dBody -> 202 { taskId }; follow /api/tasks/{taskId}/events (module "3d",
 *                                       kind "mesh" or "texturing"). The task ends with a resultJson
 *                                       `{ mediaId, imageId, meshId, engine }`: mediaId is the produced GLB.
 */
import { useMutation, useQuery } from '@tanstack/react-query'
import { api } from '../../api/client'

export interface Range {
  min: number
  max: number
  default: number
}

/** The three samplers of Pixal3D. */
export type Stage = 'structure' | 'shape' | 'texture'

/** What one engine accepts, inside `GET /api/3d/options`. */
export interface Model3dEngineOptions {
  id: string
  /** Installed on this server: an engine that is not cannot be chosen. */
  available: boolean
  resolutions: string[]
  /** The resolutions allowed when a mesh is given (texturing mode). Empty when the engine cannot texture. */
  texturingResolutions: string[]
  /** Names of the extra reference views ("face" is the main image). */
  views: string[]
  textureSizes: number[]
  seed: Range
  faces: Range
  /** Pixal3D only: sampling steps per stage. */
  steps?: Range
  /** Pixal3D only: guidance per stage. */
  guidance?: { min: number; max: number; defaults: Record<Stage, number> }
  /** Pixal3D only: field of view in degrees. */
  fov?: { min: number; max: number }
  defaults: { resolution: string; textureSize: number; removeBackground: boolean; symmetric: boolean }
  supports: { texturing: boolean; symmetric: boolean; sampling: boolean; fov: boolean }
}

/** `GET /api/3d/options`. */
export interface Model3dOptions {
  defaultEngine: string
  engines: Model3dEngineOptions[]
}

/** Body of `POST /api/3d/models`. Missing or null fields = the defaults of the engine. */
export interface Model3dBody {
  imageId: string
  /** `trellis2` (default) or `pixal3d`. */
  engine?: string
  /** A GLB of the library: texturing mode (TRELLIS.2 only). */
  meshId?: string | null
  /** View name -> image id. Generation mode only. */
  views?: Record<string, string> | null
  /** Mirror the missing side view; needs `gauche` or `droite` in views. TRELLIS.2 generation only. */
  symmetric?: boolean
  resolution?: string
  seed?: number
  /** Target face count after decimation. Generation mode only. */
  faces?: number
  textureSize?: number
  removeBackground?: boolean
  /** Pixal3D only: steps of each stage. */
  steps?: Partial<Record<Stage, number>>
  /** Pixal3D only: guidance of each stage. */
  guidance?: Partial<Record<Stage, number>>
  /** Pixal3D only: horizontal field of view in degrees. */
  fov?: number
}

/** The `resultJson` of a finished task. */
export interface Model3dResult {
  mediaId: string
  imageId: string
  meshId: string | null
  engine?: string
}

export const model3dKeys = { options: ['3d', 'options'] as const }

export const useModel3dOptions = () =>
  useQuery({ queryKey: model3dKeys.options, queryFn: () => api<Model3dOptions>('/api/3d/options') })

export const useStartModel3d = () =>
  useMutation({ mutationFn: (body: Model3dBody) => api<{ taskId: string }>('/api/3d/models', { method: 'POST', body }) })
