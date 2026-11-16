import { http, HttpResponse, type HttpHandler } from 'msw'
import type { TaskInfo } from '../../api/types'
import { db } from '../../mocks/db'
import { addMedia, guarded, mediaMock, nextId, noContent, nowIso, problem } from '../media/mocks'
import type { DraftPart, ImportResult, JobState, PatchBody, PlaylistDetail, Track } from './api'
import { chaptersOf, chaptersText, maxFade, MAX_FADE, MAX_TRACKS, totalSeconds } from './chapters'
import { isAudioFile, isDescriptionFile, parseName, titleKey } from './names'

export interface MusicMockState {
  playlists: PlaylistDetail[]
  /** Bodies received by the job routes, newest last. */
  calls: { kind: 'assemble' | 'video' | 'draft' | 'thumbnail'; playlistId: string; body: Record<string, unknown> }[]
  /** Parts asked of each drafting task. */
  drafts: Map<string, DraftPart[]>
  /** Tasks that end in failure when they finish (set by a test before it finishes them). */
  failures: Map<string, string>
}

const states = new WeakMap<object, MusicMockState>()

export function musicMock(): MusicMockState {
  let st = states.get(db)
  if (!st) {
    st = { playlists: [], calls: [], drafts: new Map(), failures: new Map() }
    states.set(db, st)
    // A file a playlist holds cannot be deleted (409), like the brain.
    mediaMock().usage.push((id) => {
      const p = musicMock().playlists
      return p.some(
        (x) =>
          x.assembly.mediaId === id ||
          x.publication.backgroundMediaId === id ||
          x.publication.videoMediaId === id ||
          x.publication.thumbnail.mediaId === id ||
          (x.tracks ?? []).some((t) => t.takes.includes(id)),
      )
    })
  }
  return st
}

const find = (id: unknown) => musicMock().playlists.find((p) => p.id === id)
const GUID = () => `${crypto.randomUUID()}`

function newTask(kind: string, stage: string): TaskInfo {
  const task: TaskInfo = {
    id: nextId('mt'),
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

/** Marks a mock task as done, ready for emitSse(). A failure is `{ state: 'Failed', error }`. */
export function completeMusicTask(taskId: string, patch: Partial<TaskInfo> = {}): TaskInfo {
  const task = db.tasks.find((x) => x.id === taskId)
  if (!task) throw new Error(`no task ${taskId}`)
  Object.assign(task, { state: 'Succeeded', progressDone: task.progressTotal, endedAt: nowIso() }, patch)
  return task
}

const ended = (t: TaskInfo | undefined): JobState | undefined =>
  t?.state === 'Succeeded' || t?.state === 'Failed' || t?.state === 'Cancelled' ? t.state : undefined

const lengthOf = (mediaId: string | null) => mediaMock().items.find((m) => m.id === mediaId)?.durationSeconds ?? 0

function keptDurations(p: PlaylistDetail) {
  return (p.tracks ?? []).filter((t) => t.retainedTakeMediaId).map((t) => ({ title: t.title, durationSeconds: lengthOf(t.retainedTakeMediaId) }))
}

/** A running job becomes final once its task is, with what the brain would have written. */
function refresh(p: PlaylistDetail): PlaylistDetail {
  const asm = p.assembly.job
  if (asm.state === 'Queued' || asm.state === 'Running') {
    const task = db.tasks.find((x) => x.id === asm.taskId)
    const end = ended(task)
    asm.state = end ?? (task?.state === 'Queued' ? 'Queued' : 'Running')
    if (end === 'Succeeded') {
      const items = keptDurations(p)
      const seconds = totalSeconds(items.map((i) => i.durationSeconds), p.assembly.fadeSeconds)
      p.assembly.mediaId = addMedia('audio', { originalName: `${p.name}.${p.assembly.format}`, durationSeconds: seconds, bytes: Math.round(seconds * 40_000) }).id
      p.chaptersText = chaptersText(chaptersOf(items, p.assembly.fadeSeconds))
    } else if (end) asm.error = task?.error ?? (end === 'Cancelled' ? null : 'failed')
  }
  const vid = p.publication.video
  if (vid.state === 'Queued' || vid.state === 'Running') {
    const task = db.tasks.find((x) => x.id === vid.taskId)
    const end = ended(task)
    vid.state = end ?? 'Running'
    if (end === 'Succeeded') {
      p.publication.videoMediaId = addMedia('video', { originalName: `${p.name}.mp4`, durationSeconds: lengthOf(p.assembly.mediaId), bytes: 90_000_000 }).id
    } else if (end) vid.error = task?.error ?? (end === 'Cancelled' ? null : 'failed')
  }
  const dr = p.publication.draft
  if (dr.state === 'Queued' || dr.state === 'Running') {
    const task = db.tasks.find((x) => x.id === dr.taskId)
    const end = ended(task)
    dr.state = end ?? (task?.state === 'Queued' ? 'Queued' : 'Running')
    if (end === 'Succeeded') {
      const parts = musicMock().drafts.get(dr.taskId ?? '') ?? []
      const title = p.publication.videoTitle.trim() || p.name
      if (parts.includes('trackTitles')) (p.tracks ?? []).forEach((t, i) => (t.titleProposals = [`Chrome Skyline ${String(i + 1)}`, `Velvet Neon ${String(i + 1)}`]))
      if (parts.includes('videoTitles')) p.publication.videoTitleProposals = [`${p.name} | 1 Hour Retro Synthwave Mix`, `${p.name} | Night Drive Mix`]
      if (parts.includes('scene')) {
        p.publication.scenePrompt = 'A neon road at night, rain on the asphalt, purple sky.'
        p.publication.motionPrompt = 'Slow forward drift, rain streaks, seamless loop.'
      }
      if (parts.includes('description')) {
        p.publication.description = [title, 'Turn the lights down and let the neon carry you.', p.chaptersText ? `\u{1F4FB} Playlist:\n${p.chaptersText}` : '', 'Perfect for: night drives, coding.'].filter(Boolean).join('\n\n')
      }
    } else if (end) dr.error = task?.error ?? (end === 'Cancelled' ? null : 'failed')
  }
  const running = [p.assembly.job, p.publication.video, p.publication.draft].some((j) => j.state === 'Queued' || j.state === 'Running')
  p.state = running ? 'running' : p.publication.videoMediaId ? 'rendered' : p.assembly.mediaId ? 'assembled' : 'draft'
  p.trackCount = p.tracks?.length ?? 0
  p.retainedCount = p.tracks?.filter((t) => t.retainedTakeMediaId).length ?? 0
  return p
}

const view = (p: PlaylistDetail): PlaylistDetail => refresh(p)
const listView = (p: PlaylistDetail) => ({ ...refresh(p), tracks: null })

const touch = (p: PlaylistDetail) => {
  p.updatedAt = nowIso()
  p.tracks.forEach((t, i) => (t.position = i))
  return p
}

function blankPlaylist(name: string, source = '', format: 'mp3' | 'wav' = 'mp3', fade = 0): PlaylistDetail {
  const now = nowIso()
  const job = () => ({ state: null, taskId: null, error: null })
  return {
    id: GUID(),
    name,
    source,
    state: 'draft',
    trackCount: 0,
    retainedCount: 0,
    assembly: { format, fadeSeconds: fade, mediaId: null, job: job() },
    chaptersText: '',
    publication: {
      videoTitle: '',
      videoTitleProposals: [],
      description: '',
      scenePrompt: '',
      motionPrompt: '',
      backgroundMediaId: null,
      loopMode: 'xfade',
      loopFadeSeconds: 1,
      thumbnail: { title: '', subtitle: '', color: '#ff3ec8', position: 'bottom', mediaId: null },
      videoMediaId: null,
      video: job(),
      draft: job(),
    },
    createdAt: now,
    updatedAt: now,
    tracks: [],
  }
}

export function addTrack(p: PlaylistDetail, title: string, over: Partial<Track> = {}): Track {
  const track: Track = {
    id: GUID(),
    playlistId: p.id,
    position: p.tracks.length,
    title,
    originalTitle: title,
    artist: '',
    notes: '',
    takes: [],
    retainedTakeMediaId: null,
    titleProposals: [],
    ...over,
  }
  p.tracks.push(track)
  return track
}

/** First take of a track is retained until another is chosen. */
function addTake(track: Track, mediaId: string) {
  if (!track.takes.includes(mediaId)) track.takes.push(mediaId)
  track.retainedTakeMediaId ??= mediaId
}

interface Part {
  name: string
  fileName: string | null
  text: string
}

/** Parts of a multipart body (bytes are not needed by a mock, only names and texts). */
async function readParts(request: Request): Promise<Part[]> {
  const boundary = /boundary=([^;]+)/.exec(request.headers.get('content-type') ?? '')?.[1]
  if (!boundary) return []
  const out: Part[] = []
  for (const raw of (await request.text()).split(`--${boundary}`)) {
    const head = /name="([^"]*)"(?:; filename="([^"]*)")?/.exec(raw)
    if (!head?.[1]) continue
    out.push({ name: head[1], fileName: head[2] ?? null, text: raw.split('\r\n\r\n').slice(1).join('\r\n\r\n').replace(/\r\n$/, '') })
  }
  return out
}

const hash = (s: string) => Array.from(s, (c) => c.charCodeAt(0)).reduce((a, c) => (a * 31 + c) % 1000, 7)

/** The rules of the brain: rank and title from the name, equal titles are takes of one track, others new tracks. */
function importFiles(p: PlaylistDetail, files: { name: string; text: string }[], trackId: string | null): ImportResult {
  const result: ImportResult = { imported: [], skipped: [], tracks: [] }
  const audio: { name: string; rank: number | null; title: string }[] = []
  for (const f of files) {
    if (isDescriptionFile(f.name)) {
      const [first = '', ...rest] = f.text.split('\n')
      if (!p.source.trim()) p.source = [first.trim(), ...rest].join('\n').trim()
    } else if (!isAudioFile({ name: f.name, type: '' })) result.skipped.push({ fileName: f.name, reason: 'Unsupported file type. Use one of: .aac, .flac, .mp3, .wav' })
    else audio.push({ name: f.name, ...parseName(f.name) })
  }
  audio.sort((a, b) => (a.rank ?? Number.MAX_SAFE_INTEGER) - (b.rank ?? Number.MAX_SAFE_INTEGER) || a.name.localeCompare(b.name))
  for (const f of audio) {
    const known = mediaMock().items.find((m) => m.kind === 'audio' && m.originalName === f.name)
    const media = known ?? addMedia('audio', { originalName: f.name, durationSeconds: 150 + hash(f.name) % 100 })
    if (p.tracks.some((t) => t.takes.includes(media.id))) {
      result.skipped.push({ fileName: f.name, reason: 'Already a take of this playlist.' })
      continue
    }
    const key = titleKey(f.title)
    let track = trackId ? p.tracks.find((t) => t.id === trackId) : p.tracks.find((t) => titleKey(t.title) === key || titleKey(t.originalTitle) === key)
    const isNew = !track
    track ??= addTrack(p, f.title)
    addTake(track, media.id)
    result.imported.push({ fileName: f.name, mediaId: media.id, trackId: track.id, newTrack: isNew })
  }
  result.tracks = touch(p).tracks
  return result
}

/** The JSON body of a request, `{}` when it has none (the job routes take an optional body). */
async function jsonBody(request: Request): Promise<Record<string, unknown>> {
  const raw = await request.text()
  return raw ? (JSON.parse(raw) as Record<string, unknown>) : {}
}

const bad = (title: string) => problem(400, title)
const unknown = (what: string) => problem(404, `${what} not found.`)

export const musicHandlers: HttpHandler[] = [
  http.get('/api/music/playlists', () => HttpResponse.json([...musicMock().playlists].reverse().map(listView))),
  http.post('/api/music/playlists', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const body = (await request.json()) as { name?: string; source?: string; format?: 'mp3' | 'wav'; fadeSeconds?: number }
    if (!body.name?.trim()) return bad('The playlist needs a name.')
    const p = blankPlaylist(body.name.trim(), body.source ?? '', body.format, body.fadeSeconds)
    musicMock().playlists.push(p)
    return HttpResponse.json(view(p), { status: 201 })
  }),
  http.get('/api/music/playlists/:id', ({ params }) => {
    const p = find(params['id'])
    return p ? HttpResponse.json(view(p)) : unknown('Playlist')
  }),
  http.patch('/api/music/playlists/:id', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const b = (await request.json()) as PatchBody
    if (b.name !== undefined && !b.name.trim()) return bad('The name cannot be blank.')
    if (b.name !== undefined) p.name = b.name.trim()
    if (b.source !== undefined) p.source = b.source
    if (b.format) p.assembly.format = b.format
    if (b.fadeSeconds !== undefined) p.assembly.fadeSeconds = b.fadeSeconds
    if (b.chaptersText !== undefined) p.chaptersText = b.chaptersText
    const pub = p.publication
    if (b.videoTitle !== undefined) pub.videoTitle = b.videoTitle
    if (b.description !== undefined) pub.description = b.description
    if (b.scenePrompt !== undefined) pub.scenePrompt = b.scenePrompt
    if (b.motionPrompt !== undefined) pub.motionPrompt = b.motionPrompt
    if (b.loopMode) pub.loopMode = b.loopMode
    if (b.loopFadeSeconds !== undefined) pub.loopFadeSeconds = b.loopFadeSeconds
    if (b.thumbnailTitle !== undefined) pub.thumbnail.title = b.thumbnailTitle
    if (b.thumbnailSubtitle !== undefined) pub.thumbnail.subtitle = b.thumbnailSubtitle
    if (b.thumbnailColor) pub.thumbnail.color = b.thumbnailColor
    if (b.thumbnailPosition) pub.thumbnail.position = b.thumbnailPosition
    return HttpResponse.json(view(touch(p)))
  }),
  http.delete('/api/music/playlists/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    for (const j of [p.assembly.job, p.publication.video, p.publication.draft]) {
      const task = db.tasks.find((x) => x.id === j.taskId)
      if (task?.state === 'Running' || task?.state === 'Queued') task.state = 'Cancelled'
    }
    musicMock().playlists = musicMock().playlists.filter((x) => x !== p)
    return noContent()
  }),
  http.put('/api/music/playlists/:id/background', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const { mediaId } = (await request.json()) as { mediaId: string | null }
    const media = mediaMock().items.find((m) => m.id === mediaId)
    if (mediaId && !media) return unknown('Media')
    if (media && media.kind === 'audio') return bad('The background is an image or a video.')
    p.publication.backgroundMediaId = mediaId
    return HttpResponse.json(view(touch(p)))
  }),

  // ---- tracks ----
  http.get('/api/music/playlists/:id/tracks', ({ params }) => {
    const p = find(params['id'])
    return p ? HttpResponse.json(p.tracks) : unknown('Playlist')
  }),
  http.post('/api/music/playlists/:id/tracks', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const b = (await request.json()) as { title?: string; originalTitle?: string; artist?: string; notes?: string }
    if (!b.title?.trim()) return bad('The track needs a title.')
    addTrack(p, b.title.trim(), { originalTitle: b.originalTitle ?? '', artist: b.artist ?? '', notes: b.notes ?? '' })
    return HttpResponse.json(touch(p).tracks)
  }),
  http.post('/api/music/playlists/:id/tracks/import', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const parts = await readParts(request)
    const files = parts.filter((x) => x.name === 'files' && x.fileName !== null).map((x) => ({ name: x.fileName ?? '', text: x.text }))
    if (files.length === 0) return bad('Send the audio files as multipart parts.')
    const trackId = parts.find((x) => x.name === 'trackId')?.text || null
    if (trackId && !p.tracks.some((tr) => tr.id === trackId)) return unknown('Track')
    return HttpResponse.json(importFiles(p, files, trackId))
  }),
  http.post('/api/music/playlists/:id/tracks/import-folder', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    if (db.session?.role !== 'Admin') return problem(403, 'Only an administrator can import a folder by its path on the server. Upload the files instead.')
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const { path } = (await request.json()) as { path?: string }
    if (!path?.startsWith('/')) return bad("'path' must be the absolute path of a folder.")
    if (path.includes('missing')) return unknown('Folder')
    const names = ['01 - Server Alpha.mp3', '02 - Server Beta.mp3', 'cover.pdf']
    return HttpResponse.json(importFiles(p, names.map((name) => ({ name, text: '' })), null))
  }),
  http.put('/api/music/playlists/:id/tracks/order', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const { trackIds } = (await request.json()) as { trackIds: string[] }
    const same = trackIds.length === p.tracks.length && p.tracks.every((t) => trackIds.includes(t.id))
    if (!same) return bad('trackIds must list every track once.')
    p.tracks = trackIds.map((id) => p.tracks.find((t) => t.id === id) as Track)
    return HttpResponse.json(touch(p).tracks)
  }),
  http.post('/api/music/playlists/:id/tracks/merge', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const { intoTrackId, trackIds } = (await request.json()) as { intoTrackId: string; trackIds: string[] }
    const into = p.tracks.find((t) => t.id === intoTrackId)
    if (!into) return unknown('Track')
    for (const id of trackIds) {
      const from = p.tracks.find((t) => t.id === id)
      if (from && from !== into) {
        from.takes.forEach((m) => { addTake(into, m) })
        p.tracks = p.tracks.filter((t) => t !== from)
      }
    }
    return HttpResponse.json(touch(p).tracks)
  }),
  http.post('/api/music/playlists/:id/takes/move', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const { mediaId, toTrackId } = (await request.json()) as { mediaId: string; toTrackId: string }
    const from = p.tracks.find((t) => t.takes.includes(mediaId))
    const to = p.tracks.find((t) => t.id === toTrackId)
    if (!from || !to) return unknown('Take or track')
    const wasRetained = from.retainedTakeMediaId === mediaId
    from.takes = from.takes.filter((m) => m !== mediaId)
    if (wasRetained) from.retainedTakeMediaId = null
    const hadNone = to.retainedTakeMediaId === null
    to.takes.push(mediaId)
    if (hadNone) to.retainedTakeMediaId = mediaId
    if (from.takes.length === 0) p.tracks = p.tracks.filter((t) => t !== from)
    return HttpResponse.json(touch(p).tracks)
  }),
  http.patch('/api/music/playlists/:id/tracks/:trackId', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    const tr = p?.tracks.find((t) => t.id === params['trackId'])
    if (!p || !tr) return unknown('Track')
    const b = (await request.json()) as { title?: string; originalTitle?: string; artist?: string; notes?: string }
    if (b.title !== undefined && !b.title.trim()) return bad('The title cannot be blank.')
    if (b.title !== undefined) tr.title = b.title.trim()
    if (b.notes !== undefined) tr.notes = b.notes
    return HttpResponse.json(touch(p).tracks)
  }),
  http.delete('/api/music/playlists/:id/tracks/:trackId', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p?.tracks.some((t) => t.id === params['trackId'])) return unknown('Track')
    p.tracks = p.tracks.filter((t) => t.id !== params['trackId'])
    return HttpResponse.json(touch(p).tracks)
  }),
  http.put('/api/music/playlists/:id/tracks/:trackId/retained', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    const tr = p?.tracks.find((t) => t.id === params['trackId'])
    if (!p || !tr) return unknown('Track')
    const { mediaId } = (await request.json()) as { mediaId: string | null }
    if (mediaId && !tr.takes.includes(mediaId)) return bad('That file is not a take of this track.')
    tr.retainedTakeMediaId = mediaId
    return HttpResponse.json(touch(p).tracks)
  }),
  http.post('/api/music/playlists/:id/tracks/:trackId/takes', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    const tr = p?.tracks.find((t) => t.id === params['trackId'])
    if (!p || !tr) return unknown('Track')
    const { mediaIds } = (await request.json()) as { mediaIds: string[] }
    for (const id of mediaIds) {
      const media = mediaMock().items.find((m) => m.id === id)
      if (!media) return unknown('Media')
      if (media.kind !== 'audio') return bad('A take is an audio file.')
      addTake(tr, id)
    }
    return HttpResponse.json(touch(p).tracks)
  }),
  http.delete('/api/music/playlists/:id/tracks/:trackId/takes/:mediaId', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    const tr = p?.tracks.find((t) => t.id === params['trackId'])
    if (!p || !tr) return unknown('Track')
    tr.takes = tr.takes.filter((m) => m !== params['mediaId'])
    if (tr.retainedTakeMediaId === params['mediaId']) tr.retainedTakeMediaId = null
    return HttpResponse.json(touch(p).tracks)
  }),

  // ---- jobs ----
  http.post('/api/music/playlists/:id/assemble', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const body = (await jsonBody(request)) as { format?: 'mp3' | 'wav'; fadeSeconds?: number }
    musicMock().calls.push({ kind: 'assemble', playlistId: p.id, body })
    if (refresh(p).assembly.job.state === 'Running') return problem(409, 'An assembly of this playlist is already running.')
    const kept = keptDurations(p)
    if (kept.length === 0) return problem(409, 'Retain a take for at least one track.')
    if (kept.length > MAX_TRACKS) return bad(`At most ${String(MAX_TRACKS)} tracks can be assembled.`)
    const fade = body.fadeSeconds ?? p.assembly.fadeSeconds
    if (fade < 0 || fade > MAX_FADE || fade > maxFade(kept.map((k) => k.durationSeconds)) + 0.05) return bad('The fade is longer than half of the shortest track.')
    if (body.format) p.assembly.format = body.format
    p.assembly.fadeSeconds = fade
    const task = newTask('assembly', `normalize 1/${String(kept.length)}`)
    p.assembly.job = { state: 'Running', taskId: task.id, error: null }
    return HttpResponse.json(view(touch(p)), { status: 202 })
  }),
  http.post('/api/music/playlists/:id/video', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const body = (await jsonBody(request)) as { loopMode?: 'xfade' | 'pingpong' | 'plain'; loopFadeSeconds?: number }
    musicMock().calls.push({ kind: 'video', playlistId: p.id, body })
    if (!p.assembly.mediaId) return problem(409, 'Assemble first.')
    if (!p.publication.backgroundMediaId) return problem(409, 'Choose a background first.')
    if (body.loopMode) p.publication.loopMode = body.loopMode
    if (body.loopFadeSeconds !== undefined) p.publication.loopFadeSeconds = body.loopFadeSeconds
    const task = newTask('video', 'loop')
    p.publication.video = { state: 'Running', taskId: task.id, error: null }
    return HttpResponse.json(view(touch(p)), { status: 202 })
  }),
  http.post('/api/music/playlists/:id/draft', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const body = (await jsonBody(request)) as { parts?: DraftPart[] }
    musicMock().calls.push({ kind: 'draft', playlistId: p.id, body })
    const parts = body.parts?.length ? body.parts : (['trackTitles', 'videoTitles', 'scene', 'description'] as DraftPart[])
    if (p.tracks.length === 0 && parts.some((x) => x !== 'description')) return problem(409, 'Add tracks first.')
    const task = newTask('draft', 'track titles 1/1')
    task.progressDone = 0
    musicMock().drafts.set(task.id, parts)
    p.publication.draft = { state: 'Running', taskId: task.id, error: null }
    return HttpResponse.json(view(touch(p)), { status: 202 })
  }),
  http.post('/api/music/playlists/:id/thumbnail', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = find(params['id'])
    if (!p) return unknown('Playlist')
    const body = (await jsonBody(request)) as { title?: string; subtitle?: string; color?: string; position?: 'top' | 'center' | 'bottom' }
    musicMock().calls.push({ kind: 'thumbnail', playlistId: p.id, body })
    if (!p.publication.backgroundMediaId) return problem(409, 'Choose a background first.')
    const th = p.publication.thumbnail
    if (body.title !== undefined) th.title = body.title
    if (body.subtitle !== undefined) th.subtitle = body.subtitle
    if (body.color) th.color = body.color
    if (body.position) th.position = body.position
    th.mediaId = addMedia('image', { originalName: `${p.name}.jpg`, mimeType: 'image/jpeg', width: 1280, height: 720 }).id
    return HttpResponse.json(view(touch(p)))
  }),
]

/** A library file and a playlist with it, for tests. */
export function seedPlaylist(name: string, titles: string[], opts: { retained?: number; source?: string } = {}): PlaylistDetail {
  const p = blankPlaylist(name, opts.source ?? '')
  titles.forEach((title, i) => {
    const media = addMedia('audio', { originalName: `${title} (1).mp3`, durationSeconds: 180 + i * 10 })
    const second = addMedia('audio', { originalName: `${title} (2).mp3`, durationSeconds: 190 + i * 10 })
    const track = addTrack(p, title, { originalTitle: `Original ${title}` })
    addTake(track, media.id)
    addTake(track, second.id)
    if (i >= (opts.retained ?? titles.length)) track.retainedTakeMediaId = null
  })
  musicMock().playlists.push(p)
  return p
}

/** Demo content for `npm run dev:mock`: a finished playlist, one in preparation, and an empty one. */
export function seedMusicDemo(): void {
  const done = seedPlaylist('Neon Highway Nights', ['Midnight Chrome', 'Neon Highway', 'Laser Sunset', 'Retro Pulse', 'Digital Rain', 'Night Drive'], {
    source: 'https://youtu.be/xV3kQ9aN2Lw\nNeon Highway Nights | 1 Hour Retro Synthwave Mix',
  })
  const asm = newTask('assembly', 'done')
  completeMusicTask(asm.id)
  done.assembly = { format: 'mp3', fadeSeconds: 3, mediaId: null, job: { state: 'Running', taskId: asm.id, error: null } }
  const bg = addMedia('image', { id: 'bg-route', originalName: 'route-neon-nuit.png', width: 1920, height: 1080 })
  addMedia('video', { id: 'bg-clip', originalName: 'route-neon-boucle.mp4', durationSeconds: 8 })
  addMedia('video', { id: 'bg-long', originalName: 'montage-long-45s.mp4', durationSeconds: 45 })
  done.publication.backgroundMediaId = bg.id
  done.publication.thumbnail.title = 'Neon Highway Nights'
  done.publication.thumbnail.subtitle = 'Retro Synthwave Mix'
  seedPlaylist('Lofi Rain Café', ['Rainy Window', 'Warm Cup', 'Paper Planes', 'Slow Morning'], { retained: 2, source: 'Rainy Day Café | Lofi Beats to Study and Relax' })
  const empty = blankPlaylist('Brouillon sans morceau')
  musicMock().playlists.push(empty)
}
