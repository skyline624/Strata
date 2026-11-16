import { http, HttpResponse, type HttpHandler } from 'msw'
import type { ModelInfo, TaskInfo } from '../../api/types'
import { db } from '../../mocks/db'
import { addMedia, guarded, mediaMock, nextId, noContent, nowIso, problem } from '../media/mocks'
import type { Track } from './api'
import { LIMITS, type Cot, type MusicModel, type ScoreBody, type Song, type SongBody, type VaryBody } from './songs-api'
import { addTrack, musicMock } from './mocks'

export interface SongsMockState {
  songs: Song[]
  /** Bodies received by the routes, newest last. */
  calls: { route: 'song' | 'vary' | 'score' | 'from-song'; body: Record<string, unknown> }[]
  /** Score asked by each score task. */
  scores: Map<string, ScoreBody>
}

const states = new WeakMap<object, SongsMockState>()

export function songsMock(): SongsMockState {
  let st = states.get(db)
  if (!st) {
    st = { songs: [], calls: [], scores: new Map() }
    states.set(db, st)
    // The audio of a song cannot be deleted through the library while the song exists (409), like the brain.
    mediaMock().usage.push((id) => songsMock().songs.some((x) => x.mediaId === id))
  }
  return st
}

const ENGINE = 'music-yue2'
const MODEL = 'yue2-3b'
const bad = (title: string) => problem(400, title)
const unknown = (what: string) => problem(404, `${what} not found.`)
const seedOf = () => Math.floor(Math.random() * 1e9)

/** The two models of YuE2 in the model store (`GET /api/models`). */
export function seedSongModels(o: { accepted?: boolean; state?: ModelInfo['state'] } = {}): void {
  const GIB = 1024 ** 3
  const base = { engineId: ENGINE, module: 'music', licenseId: 'cc-by-nc-4.0', licenseUrl: 'https://creativecommons.org/licenses/by-nc/4.0/', licenseAccepted: o.accepted ?? true, state: o.state ?? 'Ready', revision: 'main' } as const
  const ready = (b: number) => (base.state === 'Ready' ? b : 0)
  db.models = db.models.filter((x) => x.engineId !== ENGINE)
  db.models.push(
    { ...base, modelId: MODEL, bytes: 6.4 * GIB, downloadedBytes: ready(6.4 * GIB), repo: 'm-a-p/YuE-s1-7B' },
    { ...base, modelId: 'yue2-vae', bytes: 0.9 * GIB, downloadedBytes: ready(0.9 * GIB), repo: 'm-a-p/YuE-vae' },
  )
}

function newTask(kind: 'song' | 'score', stage: string): TaskInfo {
  const task: TaskInfo = {
    id: nextId('st'),
    module: 'music',
    kind,
    priority: 'Batch',
    state: 'Running',
    progressDone: 0,
    progressTotal: 100,
    stage,
    createdAt: nowIso(),
    startedAt: nowIso(),
  }
  db.tasks.push(task)
  return task
}

/** Marks a song task as done, ready for emitSse(); a failure is `finishSongTask(id, { state: 'Failed', error })`. */
export function finishSongTask(taskId: string, patch: Partial<TaskInfo> = {}): TaskInfo {
  const task = db.tasks.find((x) => x.id === taskId)
  if (!task) throw new Error(`no task ${taskId}`)
  const score = songsMock().scores.get(taskId)
  const result = score ? JSON.stringify({ abcScore: ABC(score.style), seed: score.seed ?? 3 }) : undefined
  Object.assign(task, { state: 'Succeeded', stage: 'done', progressDone: 100, endedAt: nowIso(), ...(result && { resultJson: result }) }, patch)
  return task
}

const ABC = (style: string) => `X:1\nT:Score\n%style=${style}\nM:4/4\nL:1/8\nQ:1/4=100\nK:Am\n|:"Am"A2 c2 e2 c2|"F"A2 c2 f2 c2|"G"d2 B2 G4:|`

const STAGES = [
  [0, 'queued'],
  [1, 'abc'],
  [10, 'tokens'],
  [70, 'synthesis'],
  [90, 'decode'],
  [98, 'import'],
] as const

/** For `npm run dev:mock`: the stage follows the bar, and a score task ends with its score. */
export function musicTaskTick(t: TaskInfo): void {
  if (t.module !== 'music' || (t.kind !== 'song' && t.kind !== 'score')) return
  if (t.state === 'Succeeded') {
    finishSongTask(t.id)
    return
  }
  t.stage = [...STAGES].reverse().find(([from]) => t.progressDone >= from)?.[1] ?? 'tokens'
}

const ended = (t: TaskInfo | undefined) => (t?.state === 'Succeeded' || t?.state === 'Failed' || t?.state === 'Cancelled' ? t.state : undefined)

/** A running song becomes final once its task is, with what the brain would have written. */
function refresh(song: Song): Song {
  if (song.state !== 'Queued' && song.state !== 'Running') return song
  const task = db.tasks.find((x) => x.id === song.taskId)
  const end = ended(task)
  song.state = end ?? (task?.state === 'Queued' ? 'Queued' : 'Running')
  if (end === 'Succeeded') {
    const media = addMedia('audio', { originalName: `song-${song.id}.wav`, mimeType: 'audio/wav', durationSeconds: 72, bytes: 72 * 192_000 })
    song.mediaId = media.id
    song.durationSeconds = 72
    // What the engine says of the lyrics (metrics_json.warnings).
    if (!/^\[(verse|chorus)\]$/im.test(song.lyrics)) song.warnings = ['no [Verse] nor [Chorus] section: the song may lack structure']
    song.seed ??= seedOf()
    if (song.chainOfThought !== 'off') song.abcScore ??= ABC(song.style)
    song.endedAt = task?.endedAt ?? nowIso()
  } else if (end) {
    song.error = task?.error ?? (end === 'Cancelled' ? null : 'failed')
    song.endedAt = task?.endedAt ?? nowIso()
  }
  return song
}

const find = (id: unknown) => songsMock().songs.find((x) => x.id === id)

function check(b: Partial<SongBody>): string | null {
  if (!b.lyrics?.trim()) return 'The lyrics are required.'
  if (!b.style?.trim()) return 'The style is required.'
  if (b.lyrics.length > LIMITS.lyrics) return 'The lyrics are too long.'
  if (b.style.length > LIMITS.style) return 'The style is too long.'
  if (b.abcScore && b.abcScore.length > LIMITS.abc) return 'The score is too long.'
  if (b.chainOfThought && !['full', 'melody', 'off'].includes(b.chainOfThought.toLowerCase())) return 'Unknown chain of thought.'
  if (b.chainOfThought?.toLowerCase() === 'off' && b.abcScore) return 'A score needs the model to plan: use full or melody.'
  if (b.steps !== undefined && (b.steps < LIMITS.stepsMin || b.steps > LIMITS.stepsMax)) return 'steps must be between 4 and 100.'
  if (b.cfg !== undefined && (b.cfg < LIMITS.cfgMin || b.cfg > LIMITS.cfgMax)) return 'cfg must be between 1 and 3.'
  if (b.seed !== undefined && b.seed < 0) return 'seed must be 0 or more.'
  return null
}

function makeSong(body: SongBody, over: Partial<Song> = {}): Song {
  const cot = (body.chainOfThought?.toLowerCase() as Cot | undefined) ?? 'full'
  const task = newTask('song', body.abcScore || cot === 'off' ? 'tokens' : 'abc')
  const song: Song = {
    id: crypto.randomUUID(),
    engineId: ENGINE,
    modelId: body.model ?? MODEL,
    lyrics: body.lyrics,
    style: body.style,
    abcScore: body.abcScore ?? null,
    chainOfThought: cot,
    steps: body.steps ?? 30,
    cfg: body.cfg ?? null,
    seed: body.seed ?? null,
    state: 'Running',
    taskId: task.id,
    mediaId: null,
    durationSeconds: null,
    warnings: [],
    parentSongId: null,
    createdAt: nowIso(),
    endedAt: null,
    error: null,
    ...over,
  }
  songsMock().songs.push(song)
  return song
}

const accepted = (status: number, song: Song) => HttpResponse.json(refresh(song), { status, headers: { Location: `/api/music/songs/${song.id}` } })
/** The JSON body of a request, `{}` when it has none (the vary route takes an optional body). */
async function body<T>(request: Request): Promise<T> {
  const raw = await request.text()
  return (raw ? JSON.parse(raw) : {}) as T
}

export const songHandlers: HttpHandler[] = [
  http.get('/api/music/models', () => {
    const stored = db.models.find((x) => x.engineId === ENGINE && x.modelId === MODEL)
    const model: MusicModel = { id: MODEL, engineId: ENGINE, state: stored?.state ?? 'Ready', licenseAccepted: stored?.licenseAccepted ?? true, languages: ['en', 'zh'], maxSeconds: 360 }
    return HttpResponse.json([model])
  }),
  http.get('/api/music/songs', ({ request }) => {
    const state = new URL(request.url).searchParams.get('state')?.toLowerCase()
    return HttpResponse.json([...songsMock().songs].reverse().map(refresh).filter((x) => !state || x.state.toLowerCase() === state))
  }),
  http.get('/api/music/songs/:id', ({ params }) => {
    const x = find(params['id'])
    return x ? HttpResponse.json(refresh(x)) : unknown('Song')
  }),
  http.post('/api/music/songs', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const b = await body<SongBody>(request)
    songsMock().calls.push({ route: 'song', body: b as unknown as Record<string, unknown> })
    const refused = check(b)
    if (refused) return bad(refused)
    if (b.model && b.model !== MODEL) return unknown('Model')
    return accepted(202, makeSong(b))
  }),
  http.delete('/api/music/songs/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const x = find(params['id'])
    if (!x) return unknown('Song')
    const used = musicMock().playlists.some((p) => p.tracks.some((tr) => tr.takes.includes(x.mediaId ?? '')))
    if (x.mediaId && used) return problem(409, 'A playlist uses the audio of this song: remove the track first.')
    const task = db.tasks.find((k) => k.id === x.taskId)
    if (task?.state === 'Running' || task?.state === 'Queued') task.state = 'Cancelled'
    songsMock().songs = songsMock().songs.filter((k) => k !== x)
    mediaMock().items = mediaMock().items.filter((k) => k.id !== x.mediaId)
    return noContent()
  }),
  http.post('/api/music/songs/:id/vary', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const src = find(params['id'])
    if (!src) return unknown('Song')
    const b = await body<VaryBody>(request)
    songsMock().calls.push({ route: 'vary', body: b as unknown as Record<string, unknown> })
    let seed = b.seed ?? seedOf()
    if (seed === src.seed) seed += 1
    const keep = b.keepScore !== false
    return accepted(
      202,
      makeSong(
        { lyrics: src.lyrics, style: src.style, model: src.modelId, chainOfThought: src.chainOfThought, steps: src.steps, ...(src.cfg !== null && { cfg: src.cfg }), seed, ...(keep && src.abcScore && { abcScore: src.abcScore }) },
        { parentSongId: src.id },
      ),
    )
  }),
  http.post('/api/music/scores', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const b = await body<ScoreBody>(request)
    songsMock().calls.push({ route: 'score', body: b as unknown as Record<string, unknown> })
    if (!b.style?.trim()) return bad('The style is required.')
    if (String(b.chainOfThought) === 'off') return bad('A score needs the model to plan: use full or melody.')
    const task = newTask('score', 'abc')
    songsMock().scores.set(task.id, b)
    return HttpResponse.json({ taskId: task.id, state: 'Running' }, { status: 202 })
  }),
  http.post('/api/music/playlists/:id/tracks/from-song', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = musicMock().playlists.find((x) => x.id === params['id'])
    if (!p) return unknown('Playlist')
    const b = await body<{ songId: string; title?: string }>(request)
    songsMock().calls.push({ route: 'from-song', body: b })
    const x = find(b.songId)
    if (!x) return unknown('Song')
    if (!x.mediaId) return problem(409, 'The song has no audio yet.')
    const first = x.lyrics.split('\n').find((l) => l.trim() && !l.trim().startsWith('['))?.trim() ?? 'Song'
    const track: Track = addTrack(p, b.title?.trim() || first.slice(0, 80), { notes: x.style })
    track.takes = [x.mediaId]
    track.retainedTakeMediaId = x.mediaId
    p.tracks.forEach((tr, i) => (tr.position = i))
    return HttpResponse.json(p.tracks)
  }),
]

/** Helper for tests: a finished song with its audio. */
export function seedSong(over: Partial<Song> & Pick<Song, 'lyrics' | 'style'>): Song {
  const song = makeSong({ lyrics: over.lyrics, style: over.style, seed: over.seed ?? 42 }, over)
  finishSongTask(song.taskId)
  return refresh(song)
}

/** Demo content for `npm run dev:mock`: the model is accepted, three songs in the library. */
export function seedSongsDemo(): void {
  seedSongModels({ accepted: true })
  seedSong({
    lyrics: '[Intro]\n\n[Verse]\nCity lights are fading in the rain\nI keep your number but I won\'t call again\n\n[Chorus]\nHold on, hold on, we are made of light\nRun with me through the neon night\n\n[Outro]',
    style: 'synthwave, pop, nostalgic, female vocal, bright synths, steady drums',
    steps: 30,
    chainOfThought: 'melody',
  })
  seedSong({
    lyrics: '[Verse]\n夜色温柔地落在窗前\n风轻轻翻过旧日的书页\n\n[Chorus]\n别走远，让星光陪着我\n别说再见，让梦继续飞',
    style: 'mandopop, ballad, dreamy, female vocal, piano, strings',
    steps: 60,
    chainOfThought: 'full',
    seed: 2024,
  })
  const failed = makeSong({ lyrics: '[Verse]\nSalt on my skin and the sun going down', style: 'ambient, folk, melancholic' })
  finishSongTask(failed.taskId, { state: 'Failed', error: 'torch.OutOfMemoryError: CUDA out of memory.' })
  refresh(failed)
}
