import { http, HttpResponse, type HttpHandler } from 'msw'
import type { EngineManifestInfo, ModelInfo, TaskInfo } from '../../api/types'
import { db } from '../../mocks/db'
import type { MediaItem } from '../media/api'
import { addMedia, guarded, mediaMock, nextId, noContent, nowIso, problem } from '../media/mocks'
import { videoMock } from '../video/mocks'
import type { Generation, GenerationBody, ImageModel } from './api'

export interface ImageMockState {
  generations: Generation[]
  /** What `GET /api/image/models` answers. Tests may push other models. */
  models: ImageModel[]
  /** Bodies received by POST /generations, newest last. */
  calls: GenerationBody[]
}

const states = new WeakMap<object, ImageMockState>()

export const IMAGE_MODEL: ImageModel = {
  id: 'qwen-image-2.1',
  engineId: 'image-qwen',
  state: 'Ready',
  licenseAccepted: false,
  imageToImage: true,
  loras: true,
  maxCount: 8,
}

export function imageMock(): ImageMockState {
  let st = states.get(db)
  if (!st) {
    st = { generations: [], models: [{ ...IMAGE_MODEL }], calls: [] }
    states.set(db, st)
    // An image a video uses as a reference cannot be deleted (409), like the brain.
    mediaMock().usage.push((id) =>
      videoMock().sequences.some(
        (s) => s.params.references?.some((r) => r.mediaId === id) || s.params.firstFrameMediaId === id || s.params.lastFrameMediaId === id,
      ),
    )
  }
  return st
}

const GIB = 1024 ** 3
/** The model-store view of the image model (licence and weights), and its engine. */
export function imageStoreModels(): ModelInfo[] {
  return [
    {
      engineId: 'image-qwen',
      modelId: 'qwen-image-2.1',
      module: 'image',
      licenseId: 'qwen-research',
      licenseUrl: 'https://example.org/qwen-research-license',
      licenseAccepted: false,
      state: 'Ready',
      bytes: 41 * GIB,
      downloadedBytes: 41 * GIB,
      repo: 'Qwen/Qwen-Image',
      revision: 'main',
    },
  ]
}
export function imageEngines(): EngineManifestInfo[] {
  return [
    {
      id: 'image-qwen',
      module: 'image',
      version: '0.1.0',
      requirements: { gpus: { min: 1, max: 2 }, vramMibPerGpu: 22000, hostRamMib: 40000, startupTimeoutSeconds: 600, maxConcurrency: 1 },
      profiles: ['normal'],
      models: ['qwen-image-2.1'],
      installed: true,
    },
  ]
}

/** Registers the image model in the model store, the way a booted brain lists it. */
export function installImageModels(): void {
  db.models.push(...imageStoreModels())
  db.engines.push(...imageEngines())
}

function newTask(): TaskInfo {
  const task: TaskInfo = {
    id: nextId('it'),
    module: 'image',
    kind: 'generation',
    priority: 'Batch',
    state: 'Running',
    progressDone: 0,
    progressTotal: 100,
    stage: 'encode',
    createdAt: nowIso(),
    startedAt: nowIso(),
  }
  db.tasks.push(task)
  return task
}

/** Marks a mock task as done (what the engine would do), ready for emitSse(). */
export function completeImageTask(taskId: string, patch: Partial<TaskInfo> = {}): TaskInfo {
  const task = db.tasks.find((x) => x.id === taskId)
  if (!task) throw new Error(`no task ${taskId}`)
  Object.assign(task, { state: 'Succeeded', progressDone: task.progressTotal, endedAt: nowIso() }, patch)
  return task
}

const find = (id: unknown) => imageMock().generations.find((g) => g.id === id)

/** The engine finished one more image: it joins the library and the generation's `mediaIds`. */
export function addGeneratedImage(generationId: string): MediaItem {
  const g = find(generationId)
  if (!g) throw new Error(`no generation ${generationId}`)
  const count = g.params.count || 1
  if (g.mediaIds.length >= count) throw new Error(`generation ${generationId} already has its ${String(count)} images`)
  const media = addMedia('image', {
    originalName: `${g.id}-${String(g.mediaIds.length + 1)}.png`,
    width: Math.ceil((g.params.width ?? 1024) / 16) * 16,
    height: Math.ceil((g.params.height ?? 1024) / 16) * 16,
  })
  g.mediaIds.push(media.id)
  return media
}

const endOf = (task: TaskInfo | undefined) =>
  task?.state === 'Succeeded' || task?.state === 'Failed' || task?.state === 'Cancelled' ? task.state : undefined

/**
 * A running generation follows its task: images appear with the progress (as many as the share of the task done),
 * and the rest when it succeeds. Tests may also add them by hand with addGeneratedImage().
 */
function refresh(g: Generation): Generation {
  if (g.state !== 'Queued' && g.state !== 'Running') return g
  const task = db.tasks.find((x) => x.id === g.taskId)
  const count = g.params.count || 1
  const end = endOf(task)
  const due = end === 'Succeeded' ? count : task && task.progressTotal > 0 ? Math.floor((task.progressDone / task.progressTotal) * count) : 0
  while (g.mediaIds.length < Math.min(due, count)) addGeneratedImage(g.id)
  if (!end) {
    g.state = task?.state === 'Queued' ? 'Queued' : 'Running'
    return g
  }
  g.state = end
  g.endedAt = nowIso()
  if (end !== 'Succeeded') g.error = task?.error ?? (end === 'Cancelled' ? 'cancelled' : 'failed')
  return g
}

function start(body: GenerationBody): Generation | Response {
  if (!body.prompt?.trim()) return problem(400, 'A prompt is required.')
  const model = imageMock().models.find((m) => m.id === (body.model ?? imageMock().models[0]?.id))
  if (!model) return problem(404, `Unknown image model '${body.model ?? ''}'.`)
  if ((body.count ?? 1) < 1 || (body.count ?? 1) > (model.maxCount ?? 8)) return problem(400, `count must be between 1 and ${String(model.maxCount ?? 8)}.`)
  const task = newTask()
  const gen: Generation = {
    id: nextId('gen'),
    engineId: model.engineId,
    modelId: model.id,
    state: 'Running',
    taskId: task.id,
    mediaIds: [],
    seed: body.seed ?? 42,
    params: { ...body, model: model.id, count: body.count ?? 1 },
    createdAt: nowIso(),
    endedAt: null,
    error: null,
  }
  imageMock().generations.push(gen)
  return gen
}

const used = (id: string) => mediaMock().usage.some((u) => u(id))

function dropMedia(ids: string[]): void {
  const st = mediaMock()
  st.items = st.items.filter((m) => !ids.includes(m.id))
}

export const imageHandlers: HttpHandler[] = [
  http.get('/api/image/models', () => HttpResponse.json(imageMock().models)),

  http.post('/api/image/generations', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const body = (await request.json()) as GenerationBody
    imageMock().calls.push(body)
    const gen = start(body)
    return gen instanceof Response ? gen : HttpResponse.json(gen, { status: 202 })
  }),
  http.get('/api/image/generations', ({ request }) => {
    const url = new URL(request.url)
    const state = url.searchParams.get('state')
    const model = url.searchParams.get('model')
    const offset = Number(url.searchParams.get('offset') ?? 0)
    const limit = Math.min(200, Number(url.searchParams.get('limit') ?? 50))
    const all = [...imageMock().generations]
      .reverse()
      .map(refresh)
      .filter((g) => (!state || g.state === state) && (!model || g.modelId === model))
    return HttpResponse.json(all.slice(offset, offset + limit))
  }),
  http.get('/api/image/generations/:id', ({ params }) => {
    const g = find(params['id'])
    return g ? HttpResponse.json(refresh(g)) : problem(404, 'Not found')
  }),
  http.delete('/api/image/generations/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const g = find(params['id'])
    if (!g) return problem(404, 'Not found')
    if (g.mediaIds.some(used)) return problem(409, 'An image of this generation is used by a video.')
    const task = db.tasks.find((x) => x.id === g.taskId)
    if (task?.state === 'Running' || task?.state === 'Queued') task.state = 'Cancelled'
    dropMedia(g.mediaIds)
    imageMock().generations = imageMock().generations.filter((x) => x !== g)
    return noContent()
  }),
  http.delete('/api/image/generations/:id/images/:mediaId', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const g = find(params['id'])
    const mediaId = String(params['mediaId'])
    if (!g?.mediaIds.includes(mediaId)) return problem(404, 'Not found')
    if (used(mediaId)) return problem(409, 'This image is used by a video.')
    dropMedia([mediaId])
    g.mediaIds = g.mediaIds.filter((x) => x !== mediaId)
    if (g.mediaIds.length === 0 && g.state !== 'Queued' && g.state !== 'Running') {
      imageMock().generations = imageMock().generations.filter((x) => x !== g)
    }
    return noContent()
  }),
]

/** A finished generation with its images already in the library (what the brain would hold after a run). */
export function seedGeneration(id: string, body: GenerationBody, images: number, state: Generation['state'] = 'Succeeded', error: string | null = null): Generation {
  const w = body.width ?? 1024
  const h = body.height ?? 1024
  const mediaIds = Array.from({ length: images }, (_, i) => addMedia('image', { id: `img-${id}-${String(i)}`, originalName: `${id}-${String(i + 1)}.png`, width: w, height: h }).id)
  const gen: Generation = {
    id,
    engineId: 'image-qwen',
    modelId: 'qwen-image-2.1',
    state,
    taskId: `done-${id}`,
    mediaIds,
    seed: body.seed ?? 42,
    params: { model: 'qwen-image-2.1', width: w, height: h, steps: 20, guidance: 4, seed: 42, count: Math.max(1, images), ...body },
    createdAt: nowIso(),
    endedAt: nowIso(),
    error,
  }
  imageMock().generations.push(gen)
  return gen
}

/** Demo content for `npm run dev:mock`: the model, LoRAs and a small library. */
export function seedImageDemo(): void {
  installImageModels()
  mediaMock().loras.push(
    { id: 'qlora-1', name: 'aquarelle', baseModel: 'qwen-image-2.1', bytes: 190_000_000, sha256: 'd'.repeat(64), card: { step: '1500', recommendedWeight: 0.8, note: 'Lavis doux, bords diffus' }, source: 'imported', createdAt: nowIso() },
    { id: 'qlora-2', name: 'encre-de-chine', baseModel: 'qwen-image-2.1', bytes: 190_000_000, sha256: 'e'.repeat(64), card: { step: '2500', recommendedWeight: 1, note: 'Traits nets, fort contraste' }, source: 'imported', createdAt: nowIso() },
  )
  seedGeneration('gen-a', { prompt: 'A small white spirit sitting on a neon-lit dashboard, rain on the windshield', width: 1328, height: 752 }, 4)
  seedGeneration('gen-b', { prompt: 'Portrait of an old fisherman, soft morning light, 85mm', width: 896, height: 1184, loras: [{ loraId: 'qlora-1', weight: 0.8 }] }, 2)
  seedGeneration('gen-c', { prompt: 'Misty forest, light rays between the trunks' }, 1)
  seedGeneration('gen-fail', { prompt: 'Dancer under the snow, wide shot', width: 1328, height: 1328, steps: 40, count: 4 }, 0, 'Failed', 'CUDA out of memory on cuda:1 (tried 1.2 GiB, 20840 MiB free)')
  addMedia('image', { id: 'imp-sketch', originalName: 'croquis_esprit.png', width: 1024, height: 768 })
}
