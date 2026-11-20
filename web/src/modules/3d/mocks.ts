import { http, HttpResponse, type HttpHandler } from 'msw'
import type { TaskInfo } from '../../api/types'
import { db } from '../../mocks/db'
import { addMedia, guarded, mediaMock, nextId, nowIso, problem } from '../media/mocks'
import type { Model3dBody, Model3dOptions, Model3dResult } from './api'

export interface Model3dMockState {
  /** What `GET /api/3d/options` answers. */
  options: Model3dOptions
  /** Bodies received by POST /models, newest last (even the rejected ones). */
  calls: Model3dBody[]
}

const states = new WeakMap<object, Model3dMockState>()

export const MODEL3D_OPTIONS: Model3dOptions = {
  defaultEngine: 'trellis2',
  engines: [
    {
      id: 'trellis2',
      available: true,
      resolutions: ['512', '1024', '1024_cascade', '1536_cascade'],
      texturingResolutions: ['512', '1024'],
      views: ['arriere', 'gauche', 'droite'],
      textureSizes: [1024, 2048, 4096],
      seed: { min: 0, max: 2147483647, default: 42 },
      faces: { min: 10000, max: 1000000, default: 100000 },
      defaults: { resolution: '512', textureSize: 1024, removeBackground: true, symmetric: false },
      supports: { texturing: true, symmetric: true, sampling: false, fov: false },
    },
    {
      id: 'pixal3d',
      available: true,
      resolutions: ['1024_cascade', '1536_cascade'],
      texturingResolutions: [],
      views: ['arriere', 'gauche', 'droite'],
      textureSizes: [1024, 2048, 4096],
      seed: { min: 0, max: 2147483647, default: 42 },
      faces: { min: 10000, max: 1000000, default: 1000000 },
      steps: { min: 4, max: 50, default: 12 },
      guidance: { min: 1, max: 15, defaults: { structure: 7.5, shape: 7.5, texture: 1 } },
      fov: { min: 10, max: 120 },
      defaults: { resolution: '1536_cascade', textureSize: 4096, removeBackground: true, symmetric: false },
      supports: { texturing: false, symmetric: false, sampling: true, fov: true },
    },
  ],
}

export function model3dMock(): Model3dMockState {
  let st = states.get(db)
  if (!st) {
    st = { options: structuredClone(MODEL3D_OPTIONS), calls: [] }
    states.set(db, st)
  }
  return st
}

function newTask(texturing: boolean): TaskInfo {
  const task: TaskInfo = {
    id: nextId('t3'),
    module: '3d',
    kind: texturing ? 'texturing' : 'mesh',
    priority: 'Batch',
    state: 'Running',
    progressDone: 0,
    progressTotal: 100,
    stage: 'sampling',
    createdAt: nowIso(),
    startedAt: nowIso(),
  }
  db.tasks.push(task)
  return task
}

/** The GLB joins the library and the task carries it in its resultJson. */
function attachResult(task: TaskInfo): void {
  const result: Model3dResult = { mediaId: addMedia('model', { originalName: `${task.id}.glb` }).id, imageId: '', meshId: null, engine: 'trellis2' }
  task.resultJson = JSON.stringify(result)
}

/** What the engine does at the end: the task succeeds with its GLB, ready for emitSse(). */
export function completeModel3dTask(taskId: string, patch: Partial<TaskInfo> = {}): TaskInfo {
  const task = db.tasks.find((x) => x.id === taskId)
  if (!task) throw new Error(`no task ${taskId}`)
  attachResult(task)
  Object.assign(task, { state: 'Succeeded', progressDone: task.progressTotal, endedAt: nowIso() }, patch)
  return task
}

/** For `npm run dev:mock`: a simulated 3D task that just succeeded gets its GLB. */
export function model3dTaskTick(task: TaskInfo): void {
  if (task.module === '3d' && task.state === 'Succeeded' && !task.resultJson) attachResult(task)
}

/** Loose validation, with the brain's French messages. */
function check(body: Model3dBody): Response | null {
  const { options } = model3dMock()
  const found = (id: string | null | undefined) => !id || mediaMock().items.some((m) => m.id === id)
  if (!body.imageId) return problem(400, 'L’image de référence est obligatoire.')
  const engine = options.engines.find((e) => e.id === (body.engine ?? options.defaultEngine))
  if (!engine) return problem(400, `Moteur inconnu « ${body.engine ?? ''} ».`)
  if (!engine.available) return problem(503, 'Pixal3D n’est pas installé sur ce serveur.')
  const views = body.views ?? {}
  if (body.meshId && !engine.supports.texturing) return problem(400, 'Ce moteur ne texture pas un maillage existant.')
  if (body.symmetric && !engine.supports.symmetric) return problem(400, 'La symétrie n’existe pas avec ce moteur.')
  if ((body.steps ?? body.guidance ?? body.fov) !== undefined && !engine.supports.sampling) return problem(400, 'Les pas, la guidance et le champ de vision sont des réglages de Pixal3D.')
  if (body.meshId && Object.keys(views).length > 0) return problem(400, 'Les vues supplémentaires ne s’utilisent pas pour texturer un maillage.')
  if (body.meshId && body.faces !== undefined) return problem(400, 'Le nombre de faces ne s’applique pas au texturage.')
  if (body.symmetric && !views['gauche'] && !views['droite']) return problem(400, 'La symétrie demande une vue gauche ou droite.')
  const allowed = body.meshId ? engine.texturingResolutions : engine.resolutions
  if (body.resolution !== undefined && !allowed.includes(body.resolution)) return problem(400, `Résolution non disponible : ${body.resolution}.`)
  if (!found(body.imageId) || !found(body.meshId) || !Object.values(views).every(found)) return problem(404, 'Média introuvable.')
  return null
}

export const model3dHandlers: HttpHandler[] = [
  http.get('/api/3d/options', () => HttpResponse.json(model3dMock().options)),
  http.post('/api/3d/models', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const body = (await request.json()) as Model3dBody
    model3dMock().calls.push(body)
    return check(body) ?? HttpResponse.json({ taskId: newTask(!!body.meshId).id }, { status: 202 })
  }),
]
