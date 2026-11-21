import { http, HttpResponse, type HttpHandler } from 'msw'
import type { ProblemDetails, TaskInfo } from '../../api/types'
import { db } from '../../mocks/db'
import type {
  AssignSpeakerRequest,
  BuiltinVoice,
  Person,
  ReferenceVoice,
  SpeechModel,
  SpeechRequest,
  Summary,
  Transcription,
} from './types'

// Same contract as mocks/handlers.ts (kept local so that file needs no change).
const CSRF = 'mock-csrf-token'

const problem = (status: number, title: string, detail?: string) =>
  HttpResponse.json({ status, title, ...(detail ? { detail } : {}) } satisfies ProblemDetails, {
    status,
    headers: { 'Content-Type': 'application/problem+json' },
  })

function guarded(request: Request): Response | null {
  if (!db.session) return problem(401, 'Unauthorized')
  if (request.headers.get('x-csrf') !== CSRF) return problem(400, 'Bad CSRF token')
  return null
}

const created = (body: Person | ReferenceVoice) => HttpResponse.json(body, { status: 201 })
interface MockForm {
  fields: Record<string, string>
  /** Field name -> file name, for the parts that carry a file. */
  files: Record<string, string>
}

/**
 * Reads a multipart body by hand: request.formData() builds files with the global File class, which
 * jsdom replaces in tests. Fine for a mock; file bytes are not needed.
 */
async function readForm(request: Request): Promise<MockForm> {
  const boundary = /boundary=([^;]+)/.exec(request.headers.get('content-type') ?? '')?.[1]
  const form: MockForm = { fields: {}, files: {} }
  if (!boundary) return form
  for (const part of (await request.text()).split(`--${boundary}`)) {
    const m = /name="([^"]+)"(?:; filename="([^"]*)")?[^]*?\r\n\r\n([^]*?)\r\n$/.exec(part)
    if (!m?.[1]) continue
    if (m[2] === undefined) form.fields[m[1]] = m[3] ?? ''
    else form.files[m[1]] = m[2]
  }
  return form
}
const noContent = () => new HttpResponse(null, { status: 204 })

interface PendingSummary {
  taskId: string
  transcriptionId: string
  style: Summary['style']
  language: Summary['language']
}

export interface AudioMockState {
  transcriptions: Transcription[]
  persons: Person[]
  summaries: Summary[]
  pendingSummaries: PendingSummary[]
  voices: ReferenceVoice[]
  builtin: BuiltinVoice[]
  /** Answer of GET /api/audio/models, the default model first. */
  models: SpeechModel[]
  /** Bodies received by POST /v1/audio/speech. */
  speechCalls: SpeechRequest[]
  /** Text fields received by POST /api/audio/transcriptions. */
  uploads: Record<string, string>[]
  counter: number
}

// State hangs off the current db object, so resetDb() resets it too.
const states = new WeakMap<object, AudioMockState>()

export function audioMock(): AudioMockState {
  let st = states.get(db)
  if (!st) {
    st = {
      transcriptions: [],
      persons: [],
      summaries: [],
      pendingSummaries: [],
      voices: [],
      builtin: [
        { id: 'vivian', language: 'auto', model: 'qwen3-tts-1.7b-customvoice', cloning: false },
        { id: 'ryan', language: 'auto', model: 'qwen3-tts-1.7b-customvoice', cloning: false },
        { id: 'qwen3-clone', language: 'auto', model: 'qwen3-tts-1.7b-base', cloning: true },
      ],
      models: [
        { id: 'qwen3-tts', engineId: 'voice', sampleRate: 24000, cloning: true, builtinVoices: true, instructions: true, speed: true },
        { id: 'drama-3', engineId: 'drama', sampleRate: 44100, cloning: true, builtinVoices: false, instructions: false, speed: false },
      ],
      speechCalls: [],
      uploads: [],
      counter: 0,
    }
    states.set(db, st)
  }
  return st
}

const nextId = (prefix: string) => `${prefix}${String(++audioMock().counter)}`
const nowIso = () => new Date().toISOString()

function newTask(kind: string): TaskInfo {
  const task: TaskInfo = {
    id: nextId('at'),
    module: 'audio',
    kind,
    priority: 'Interactive',
    state: 'Running',
    progressDone: 0,
    progressTotal: 100,
    stage: kind,
    createdAt: nowIso(),
    startedAt: nowIso(),
  }
  db.tasks.push(task)
  return task
}

/** Marks a mock task as done (what the engine would do) and returns it, ready for emitSse(). */
export function completeAudioTask(taskId: string): TaskInfo {
  const task = db.tasks.find((x) => x.id === taskId)
  if (!task) throw new Error(`no task ${taskId}`)
  task.state = 'Succeeded'
  task.progressDone = task.progressTotal
  task.endedAt = nowIso()
  return task
}

/** A finished transcription with two speakers (the second one is too short to learn). */
export function sampleTranscription(id: string, taskId: string, title: string): Transcription {
  return {
    id,
    title,
    status: 'Succeeded',
    taskId,
    language: 'fr',
    durationSeconds: 9,
    speakerCount: 2,
    createdAt: nowIso(),
    error: null,
    mediaUrl: `/api/audio/transcriptions/${id}/media`,
    speakers: [
      { label: 'SPEAKER_00', personId: null, name: null, score: null, speechSeconds: 4, canLearn: true },
      { label: 'SPEAKER_01', personId: null, name: null, score: null, speechSeconds: 5, canLearn: false },
    ],
    turns: [
      { speaker: 'SPEAKER_00', start: 0, end: 4, text: 'Bonjour à tous.' },
      { speaker: 'SPEAKER_01', start: 4, end: 9, text: 'Merci d’être venus.' },
    ],
  }
}

/** A Queued/Running transcription becomes final once its task is done. */
function refresh(rec: Transcription): Transcription {
  if (rec.status !== 'Queued' && rec.status !== 'Running') return rec
  const task = db.tasks.find((x) => x.id === rec.taskId)
  if (task?.state === 'Succeeded') {
    Object.assign(rec, sampleTranscription(rec.id, rec.taskId, rec.title), { createdAt: rec.createdAt })
  } else if (task?.state === 'Failed' || task?.state === 'Cancelled') {
    rec.status = task.state
    rec.error = task.error ?? 'failed'
  }
  return rec
}

const findTranscription = (id: unknown) => audioMock().transcriptions.find((x) => x.id === id)
const findPerson = (id: unknown) => audioMock().persons.find((x) => x.id === id)
const wav = () => new HttpResponse(new Uint8Array([82, 73, 70, 70]), { headers: { 'Content-Type': 'audio/wav' } })

function exportBody(rec: Transcription, format: string): string {
  const name = (label: string | null) => rec.speakers.find((x) => x.label === label)?.name ?? label ?? '?'
  if (format === 'json') return JSON.stringify(rec)
  if (format === 'text') return rec.turns.map((x) => x.text).join(' ')
  return rec.turns.map((x) => `${name(x.speaker)}: ${x.text}`).join('\n')
}

export const audioHandlers: HttpHandler[] = [
  // ---- transcriptions ----
  http.get('/api/audio/transcriptions', () =>
    HttpResponse.json([...audioMock().transcriptions].reverse().map((x) => refresh(x))),
  ),
  http.post('/api/audio/transcriptions', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const form = await readForm(request)
    const title = form.files['file']
    if (title === undefined) return problem(400, 'Bad Request', 'file is required')
    audioMock().uploads.push(form.fields)
    const task = newTask('transcription')
    const id = nextId('tr')
    audioMock().transcriptions.push({
      ...sampleTranscription(id, task.id, title),
      status: 'Running',
      language: form.fields['language'] || null,
      durationSeconds: null,
      speakerCount: 0,
      speakers: [],
      turns: [],
    })
    return HttpResponse.json({ transcriptionId: id, taskId: task.id }, { status: 202 })
  }),
  http.get('/api/audio/transcriptions/:id', ({ params }) => {
    const rec = findTranscription(params['id'])
    return rec ? HttpResponse.json(refresh(rec)) : problem(404, 'Not Found')
  }),
  http.delete('/api/audio/transcriptions/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = audioMock()
    st.transcriptions = st.transcriptions.filter((x) => x.id !== params['id'])
    return noContent()
  }),
  http.get('/api/audio/transcriptions/:id/media', () => wav()),
  http.get('/api/audio/transcriptions/:id/export', ({ params, request }) => {
    const rec = findTranscription(params['id'])
    if (!rec) return problem(404, 'Not Found')
    const format = new URL(request.url).searchParams.get('format') ?? 'json'
    return new HttpResponse(exportBody(rec, format), {
      headers: {
        'Content-Type': format === 'json' ? 'application/json' : 'text/plain',
        'Content-Disposition': `attachment; filename="${rec.id}.${format}"`,
      },
    })
  }),
  http.put('/api/audio/transcriptions/:id/speakers/:label', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const rec = findTranscription(params['id'])
    const speaker = rec?.speakers.find((x) => x.label === params['label'])
    if (!rec || !speaker) return problem(404, 'Not Found')
    const body = (await request.json()) as Partial<AssignSpeakerRequest>
    if (body.addPrint && !body.consent) return problem(400, 'Bad Request', 'Consent is required to learn a voice.')
    if (body.addPrint && !speaker.canLearn) return problem(400, 'Bad Request', 'Not enough speech to learn this voice.')
    let person: Person | undefined
    if (body.personId) {
      person = findPerson(body.personId)
      if (!person) return problem(404, 'Not Found')
    } else if (body.name) {
      const wanted = body.name.toLowerCase()
      person = audioMock().persons.find((p) => p.name.toLowerCase() === wanted)
      if (!person) {
        person = { id: nextId('p'), name: body.name, aliases: [], prints: [], createdAt: nowIso() }
        audioMock().persons.push(person)
      }
    }
    speaker.personId = person?.id ?? null
    speaker.name = person?.name ?? null
    if (person && body.addPrint) {
      person.prints.push({
        id: nextId('pr'),
        modelId: 'wespeaker',
        speechSeconds: speaker.speechSeconds,
        source: `${rec.title} · ${speaker.label}`,
        consentAt: nowIso(),
        createdAt: nowIso(),
      })
    }
    return HttpResponse.json(rec)
  }),

  // ---- summaries ----
  http.post('/api/audio/summaries', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const b = (await request.json()) as { transcriptionId: string; style: Summary['style']; language?: Summary['language'] }
    if (!findTranscription(b.transcriptionId)) return problem(404, 'Not Found')
    const task = newTask('summary')
    audioMock().pendingSummaries.push({
      taskId: task.id,
      transcriptionId: b.transcriptionId,
      style: b.style,
      language: b.language ?? 'fr',
    })
    return HttpResponse.json({ taskId: task.id }, { status: 202 })
  }),
  http.get('/api/audio/transcriptions/:id/summaries', ({ params }) => {
    const st = audioMock()
    // A finished summary task turns into a summary the first time it is listed.
    st.pendingSummaries = st.pendingSummaries.filter((p) => {
      if (db.tasks.find((x) => x.id === p.taskId)?.state !== 'Succeeded') return true
      st.summaries.push({
        id: nextId('su'),
        transcriptionId: p.transcriptionId,
        style: p.style,
        model: 'maya/glm',
        language: p.language,
        text: p.style === 'structured' ? '- Greetings\n- Thanks to the audience' : 'The speakers greet each other.',
        createdAt: nowIso(),
      })
      return false
    })
    return HttpResponse.json(st.summaries.filter((x) => x.transcriptionId === params['id']))
  }),
  http.delete('/api/audio/summaries/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = audioMock()
    st.summaries = st.summaries.filter((x) => x.id !== params['id'])
    return noContent()
  }),

  // ---- persons ----
  http.get('/api/audio/persons', () => HttpResponse.json(audioMock().persons)),
  http.post('/api/audio/persons', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const b = (await request.json()) as { name: string; aliases?: string[] }
    if (audioMock().persons.some((p) => p.name.toLowerCase() === b.name.toLowerCase())) {
      return problem(409, 'Conflict', 'This person already exists.')
    }
    const person: Person = { id: nextId('p'), name: b.name, aliases: b.aliases ?? [], prints: [], createdAt: nowIso() }
    audioMock().persons.push(person)
    return created(person)
  }),
  http.put('/api/audio/persons/:id', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const person = findPerson(params['id'])
    if (!person) return problem(404, 'Not Found')
    const b = (await request.json()) as { name: string; aliases: string[] }
    person.name = b.name
    person.aliases = b.aliases
    return HttpResponse.json(person)
  }),
  http.post('/api/audio/persons/:id/merge', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const source = findPerson(params['id'])
    const { intoId } = (await request.json()) as { intoId: string }
    const target = findPerson(intoId)
    if (!source || !target || source === target) return problem(400, 'Bad Request')
    target.prints.push(...source.prints)
    target.aliases.push(...source.aliases.filter((a) => !target.aliases.includes(a)))
    const st = audioMock()
    for (const tr of st.transcriptions) {
      for (const sp of tr.speakers) {
        if (sp.personId === source.id) Object.assign(sp, { personId: target.id, name: target.name })
      }
    }
    st.persons = st.persons.filter((p) => p !== source)
    return HttpResponse.json(target)
  }),
  http.post('/api/audio/persons/:id/prints', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const person = findPerson(params['id'])
    if (!person) return problem(404, 'Not Found')
    const b = (await request.json()) as { transcriptionId: string; speaker: string; consent: boolean }
    if (!b.consent) return problem(400, 'Bad Request', 'Consent is required.')
    person.prints.push({
      id: nextId('pr'),
      modelId: 'wespeaker',
      speechSeconds: 5,
      source: `${b.transcriptionId} · ${b.speaker}`,
      consentAt: nowIso(),
      createdAt: nowIso(),
    })
    return HttpResponse.json(person)
  }),
  http.delete('/api/audio/persons/:id/prints/:printId', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const person = findPerson(params['id'])
    if (person) person.prints = person.prints.filter((p) => p.id !== params['printId'])
    return noContent()
  }),
  http.delete('/api/audio/persons/:id/prints', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const person = findPerson(params['id'])
    if (person) person.prints = []
    return noContent()
  }),
  http.delete('/api/audio/persons/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = audioMock()
    st.persons = st.persons.filter((p) => p.id !== params['id'])
    for (const tr of st.transcriptions) {
      for (const sp of tr.speakers) {
        if (sp.personId === params['id']) Object.assign(sp, { personId: null, name: null })
      }
    }
    return noContent()
  }),

  // ---- voices ----
  // Registered before /voices/:id/audio so "builtin" is never taken for an id.
  http.get('/api/audio/models', () => HttpResponse.json(audioMock().models)),
  http.get('/api/audio/voices/builtin', () => HttpResponse.json(audioMock().builtin)),
  http.get('/api/audio/voices', () => HttpResponse.json(audioMock().voices)),
  http.post('/api/audio/voices', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const form = await readForm(request)
    const name = (form.fields['name'] ?? '').trim()
    const text = (form.fields['text'] ?? '').trim()
    if (form.fields['consent'] !== 'true') return problem(400, 'Bad Request', 'Consent is required.')
    if (!name || !text || form.files['file'] === undefined) return problem(400, 'Bad Request', 'name, text and file are required.')
    const voice: ReferenceVoice = {
      id: nextId('v'),
      name,
      text,
      language: form.fields['language'] || 'fr',
      durationSeconds: 8,
      consentAt: nowIso(),
      createdAt: nowIso(),
    }
    audioMock().voices.push(voice)
    return created(voice)
  }),
  http.delete('/api/audio/voices/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = audioMock()
    st.voices = st.voices.filter((v) => v.id !== params['id'])
    return noContent()
  }),
  http.get('/api/audio/voices/:id/audio', () => wav()),

  // ---- speech (OpenAI-compatible) ----
  http.post('/v1/audio/speech', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    audioMock().speechCalls.push((await request.json()) as SpeechRequest)
    return wav()
  }),
]
