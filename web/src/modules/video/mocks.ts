import { http, HttpResponse, type HttpHandler } from 'msw'
import type { EngineManifestInfo, ModelInfo, TaskInfo } from '../../api/types'
import { db } from '../../mocks/db'
import { addMedia, guarded, mediaMock, nextId, noContent, nowIso, problem } from '../media/mocks'
import type {
  JobState,
  Montage,
  MontageBody,
  MontageItem,
  Ref2VaRequest,
  Ref2VaResult,
  Sequence,
  SequenceBody,
  VideoModel,
} from './api'
import { capabilities } from './studio'

export interface VideoMockState {
  sequences: Sequence[]
  montages: Montage[]
  /** Bodies received by POST /sequences (and /continue), newest last. */
  calls: { continueFrom?: string; body: SequenceBody }[]
  montageCalls: MontageBody[]
}

const states = new WeakMap<object, VideoMockState>()

export function videoMock(): VideoMockState {
  let st = states.get(db)
  if (!st) {
    st = { sequences: [], montages: [], calls: [], montageCalls: [] }
    states.set(db, st)
    // A file used by a sequence or a montage cannot be deleted (409), like the brain.
    mediaMock().usage.push((id) => {
      const v = videoMock()
      return v.sequences.some((s) => s.mediaId === id) || v.montages.some((m) => m.mediaId === id || m.items.some((i) => i.mediaId === id))
    })
  }
  return st
}

/** What `GET /api/video/models` answers: the two engines report their capabilities. */
export const VIDEO_MODELS: VideoModel[] = [
  { id: 'minimax-h3', engineId: 'video-h3', state: 'Ready', licenseAccepted: true, modes: ['text', 'frames', 'references', 'continuation'], frameGrid: '17n+5', defaultFps: 24, turbo: true, loras: true },
  { id: 'ltx-2.5', engineId: 'video-ltx', state: 'Ready', licenseAccepted: false, modes: ['text', 'frames', 'continuation'], frameGrid: '8n+1', defaultFps: 24, turbo: false, loras: false },
]

const GIB = 1024 ** 3
/** The model-store view of the video models (licence and weights), and their engines. */
export function videoStoreModels(): ModelInfo[] {
  return [
    { engineId: 'video-h3', modelId: 'minimax-h3', module: 'video', licenseId: 'minimax-h3-community', licenseUrl: 'https://example.org/minimax-h3-license', licenseAccepted: true, state: 'Ready', bytes: 60 * GIB, downloadedBytes: 60 * GIB, repo: 'minimax/h3', revision: 'main' },
    { engineId: 'video-ltx', modelId: 'ltx-2.5', module: 'video', licenseId: 'ltx-2-community', licenseUrl: 'https://example.org/ltx-2-license', licenseAccepted: false, state: 'Ready', bytes: 40 * GIB, downloadedBytes: 40 * GIB, repo: 'Lightricks/LTX-2.5', revision: 'main' },
  ]
}
export function videoEngines(): EngineManifestInfo[] {
  const req = (min: number) => ({ gpus: { min, max: 2 }, vramMibPerGpu: 22000, hostRamMib: 40000, startupTimeoutSeconds: 600, maxConcurrency: 1 })
  return [
    { id: 'video-h3', module: 'video', version: '0.1.0', requirements: req(2), profiles: ['normal'], models: ['minimax-h3'], installed: true },
    { id: 'video-ltx', module: 'video', version: '0.1.0', requirements: req(1), profiles: ['normal'], models: ['ltx-2.5'], installed: true },
  ]
}

/** Registers the video models in the model store, the way a booted brain lists them. */
export function installVideoModels(): void {
  db.models.push(...videoStoreModels())
  db.engines.push(...videoEngines())
}

function newTask(kind: string): TaskInfo {
  const task: TaskInfo = {
    id: nextId('vt'),
    module: 'video',
    kind,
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
export function completeVideoTask(taskId: string, patch: Partial<TaskInfo> = {}): TaskInfo {
  const task = db.tasks.find((x) => x.id === taskId)
  if (!task) throw new Error(`no task ${taskId}`)
  Object.assign(task, { state: 'Succeeded', progressDone: task.progressTotal, endedAt: nowIso() }, patch)
  return task
}

const stateOf = (task: TaskInfo | undefined): JobState | undefined =>
  task?.state === 'Succeeded' || task?.state === 'Failed' || task?.state === 'Cancelled' ? task.state : undefined

/** A running sequence becomes final once its task is: the video appears in the library. */
function refreshSequence(s: Sequence): Sequence {
  if (s.state !== 'Queued' && s.state !== 'Running') return s
  const task = db.tasks.find((x) => x.id === s.taskId)
  const end = stateOf(task)
  if (!end) {
    s.state = task?.state === 'Queued' ? 'Queued' : 'Running'
    return s
  }
  s.state = end
  s.endedAt = nowIso()
  if (end === 'Succeeded') {
    const p = s.params
    const fps = p.fps ?? 24
    const media = addMedia('video', {
      originalName: `${s.id}.mp4`,
      width: Math.ceil((p.width ?? 768) / 32) * 32,
      height: Math.ceil((p.height ?? 432) / 32) * 32,
      durationSeconds: (p.frames ?? 97) / fps,
    })
    s.mediaId = media.id
  } else s.error = task?.error ?? (end === 'Cancelled' ? 'cancelled' : 'failed')
  return s
}

function refreshMontage(m: Montage): Montage {
  if (m.state !== 'Queued' && m.state !== 'Running') return m
  const task = db.tasks.find((x) => x.id === m.taskId)
  const end = stateOf(task)
  if (!end) return m
  m.state = end
  if (end === 'Succeeded') m.mediaId = addMedia('video', { originalName: `${m.name}.mp4`, durationSeconds: 20 }).id
  else m.error = task?.error ?? 'failed'
  return m
}

const find = (id: unknown) => videoMock().sequences.find((s) => s.id === id)

function start(body: SequenceBody, parent?: Sequence): Sequence | Response {
  const base: SequenceBody = parent ? { ...parent.params, ...body } : body
  if (!base.prompt?.trim() && !(parent ?? base.parentSequenceId)) return problem(400, 'A prompt is required.')
  const model = VIDEO_MODELS.find((m) => m.id === (base.model ?? VIDEO_MODELS[0]?.id))
  if (!model) return problem(404, `Unknown video model '${base.model ?? ''}'.`)
  const task = newTask('sequence')
  const caps = capabilities(model)
  const mode = parent || base.parentSequenceId ? 'continuation' : base.references?.length ? 'references' : base.firstFrameMediaId ? 'frames' : 'text'
  const seq: Sequence = {
    id: nextId('seq'),
    engineId: model.engineId,
    modelId: model.id,
    mode,
    state: 'Running',
    taskId: task.id,
    mediaId: null,
    parentSequenceId: parent?.id ?? base.parentSequenceId ?? null,
    seed: base.seed ?? 42,
    params: { ...base, model: model.id, mode, fps: base.fps ?? caps.fps },
    createdAt: nowIso(),
    endedAt: null,
    error: null,
  }
  videoMock().sequences.push(seq)
  return seq
}

// ---- Prompt helper: a short port of the official composer (same required fields, same error codes) ----

const net = (s: string | undefined) => (s ?? '').trim().replace(/\s+/g, ' ').replace(/[.;:,!? ]+$/, '')
const missing = (where: string, values: Record<string, string | undefined>) => {
  const fields = Object.entries(values).filter(([, v]) => net(v) === '').map(([k]) => k)
  return fields.length ? problem(422, 'Fields the prompt needs are empty.', { code: 'field_required', details: { where, fields } }) : null
}

function compose(r: Ref2VaRequest): Ref2VaResult | Response {
  const head = missing('request', { framing: r.framing, style: r.style, summary: r.summary })
  if (head) return head
  let videos = 0
  let images = 0
  const refLabels: string[] = []
  for (const [i, ref] of r.references.entries()) {
    const where = `references[${String(i)}]`
    const bad =
      ref.role === 'structure' ? missing(where, { provides: ref.provides, keeps: ref.keeps }) : missing(where, { description: ref.description })
    if (bad) return bad
    if (ref.role === 'structure' && !ref.video) return problem(422, 'The structure reference must be a video.', { code: 'structure_not_video', details: { where } })
    refLabels.push(ref.video ? `<Video ${String(++videos)}>` : `<Image ${String(++images)}>`)
  }
  const charLabels: Record<string, string> = {}
  for (const [i, c] of r.characters.entries()) {
    const bad = missing(`characters[${String(i)}]`, { name: c.name, description: c.description, anatomy: c.anatomy, action: c.action })
    if (bad) return bad
    charLabels[c.name] = `<Subject ${String(i + 1)}>`
  }
  const lines = [`The target video is ${net(r.style)}.`]
  r.references.forEach((ref, i) => lines.push(`${refLabels[i] ?? ''} ${ref.role === 'structure' ? `provides the STRUCTURE: ${net(ref.provides)}` : net(ref.description)}.`))
  r.characters.forEach((c) => lines.push(`${charLabels[c.name] ?? ''} is ${c.name}, ${net(c.description)}. ${net(c.action)}.`))
  lines.push(`${net(r.framing)}.`, `${net(r.summary)}.`)
  const constraints = [`one single continuous shot${r.fixedCamera ? ' and no camera movement' : ''}`, ...r.constraints.map(net).filter(Boolean), 'no readable text']
  lines.push(`CONSTRAINTS: ${constraints.join('; ')}.`)
  return { prompt: lines.join('\n'), labels: { references: refLabels, characters: charLabels, elements: [] } }
}

export const videoHandlers: HttpHandler[] = [
  http.get('/api/video/models', () => HttpResponse.json(VIDEO_MODELS)),

  http.post('/api/video/sequences', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const body = (await request.json()) as SequenceBody
    videoMock().calls.push({ body })
    const seq = start(body)
    return seq instanceof Response ? seq : HttpResponse.json(seq, { status: 202 })
  }),
  http.post('/api/video/sequences/:id/continue', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const parent = find(params['id'])
    if (!parent) return problem(404, 'Not found')
    const body = (await request.json()) as SequenceBody
    videoMock().calls.push({ continueFrom: parent.id, body })
    const seq = start(body, parent)
    return seq instanceof Response ? seq : HttpResponse.json(seq, { status: 202 })
  }),
  http.get('/api/video/sequences', () => HttpResponse.json([...videoMock().sequences].reverse().map(refreshSequence))),
  http.get('/api/video/sequences/:id', ({ params }) => {
    const seq = find(params['id'])
    return seq ? HttpResponse.json(refreshSequence(seq)) : problem(404, 'Not found')
  }),
  http.delete('/api/video/sequences/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = videoMock()
    const seq = find(params['id'])
    if (!seq) return problem(404, 'Not found')
    const task = db.tasks.find((x) => x.id === seq.taskId)
    if (task?.state === 'Running' || task?.state === 'Queued') task.state = 'Cancelled'
    st.sequences = st.sequences.filter((s) => s !== seq)
    return noContent()
  }),

  http.post('/api/video/montages', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const body = (await request.json()) as MontageBody
    if (body.items.length === 0) return problem(400, 'A montage needs at least one clip.')
    const st = videoMock()
    st.montageCalls.push(body)
    const task = newTask('montage')
    const items: MontageItem[] = body.items.map((i) => ({
      mediaId: i.mediaId ?? st.sequences.find((s) => s.id === i.sequenceId)?.mediaId ?? '',
      sequenceId: i.sequenceId ?? null,
      transition: i.transition,
      transitionSeconds: i.transitionSeconds,
    }))
    const montage: Montage = {
      id: nextId('mon'),
      name: body.name,
      items,
      musicMediaId: body.musicMediaId ?? null,
      profile: body.profile,
      state: 'Running',
      taskId: task.id,
      mediaId: null,
      error: null,
      createdAt: nowIso(),
    }
    st.montages.push(montage)
    return HttpResponse.json(montage, { status: 202 })
  }),
  http.get('/api/video/montages', () => HttpResponse.json([...videoMock().montages].reverse().map(refreshMontage))),
  http.get('/api/video/montages/:id', ({ params }) => {
    const m = videoMock().montages.find((x) => x.id === params['id'])
    return m ? HttpResponse.json(refreshMontage(m)) : problem(404, 'Not found')
  }),
  http.delete('/api/video/montages/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = videoMock()
    st.montages = st.montages.filter((x) => x.id !== params['id'])
    return noContent()
  }),

  http.post('/api/video/prompt/ref2va', async ({ request }) => {
    const out = compose((await request.json()) as Ref2VaRequest)
    return out instanceof Response ? out : HttpResponse.json(out)
  }),
]

/** Demo content for `npm run dev:mock`: the models, and a small library like the approved mock-up's. */
export function seedVideoDemo(): void {
  installVideoModels()
  const st = videoMock()
  const make = (id: string, over: Partial<Sequence> & { prompt: string; seconds: number; w?: number; h?: number }): void => {
    const { prompt, seconds, w = 768, h = 432, ...rest } = over
    const media = addMedia('video', { id: `v-${id}`, originalName: `${id}.mp4`, width: w, height: h, durationSeconds: seconds })
    st.sequences.push({
      id,
      engineId: 'video-h3',
      modelId: 'minimax-h3',
      mode: 'text',
      state: 'Succeeded',
      taskId: `done-${id}`,
      mediaId: media.id,
      parentSequenceId: null,
      seed: 42,
      params: { model: 'minimax-h3', prompt, width: w, height: h, frames: Math.round(seconds * 24), fps: 24, steps: 6, seed: 42, turbo: true },
      createdAt: nowIso(),
      endedAt: nowIso(),
      error: null,
      ...rest,
    })
  }
  make('seq-a', { prompt: 'Static shot from the back seat of a car, neon rain streaks across the windshield', seconds: 10.1 })
  make('seq-b', { prompt: 'The car slows down and stops in front of the glowing sign', seconds: 8.1, parentSequenceId: 'seq-a', mode: 'continuation' })
  make('seq-c', { prompt: 'A small white spirit stretches on the dashboard', seconds: 5.1 })
  st.sequences.push({
    id: 'seq-fail',
    engineId: 'video-h3',
    modelId: 'minimax-h3',
    mode: 'text',
    state: 'Failed',
    taskId: 'done-fail',
    parentSequenceId: null,
    seed: 42,
    params: { model: 'minimax-h3', prompt: 'Dancer under the snow, the camera circles around her', width: 1024, height: 576, frames: 289, fps: 24, steps: 20 },
    createdAt: nowIso(),
    error: 'CUDA out of memory on cuda:1 (tried 1.2 GiB, 20840 MiB free)',
  })
}
