import { delay, http, HttpResponse, sse, type HttpHandler } from 'msw'
import type { Account, CreateKeyRequest, Credentials, ProblemDetails, SchedulerSettings } from '../api/types'
import { llmHandlers } from '../modules/llm/mocks'
import { model3dHandlers, model3dTaskTick } from '../modules/3d/mocks'
import { audioHandlers } from '../modules/audio/mocks'
import { imageHandlers } from '../modules/image/mocks'
import { mediaHandlers } from '../modules/media/mocks'
import { musicHandlers } from '../modules/music/mocks'
import { musicTaskTick, songHandlers } from '../modules/music/songs-mocks'
import { searchHandlers, searchTaskTick } from '../modules/search/mocks'
import { videoHandlers } from '../modules/video/mocks'
import { db } from './db'

const CSRF = 'mock-csrf-token'

const problem = (status: number, title: string, detail?: string) =>
  HttpResponse.json({ status, title, ...(detail ? { detail } : {}) } satisfies ProblemDetails, {
    status,
    headers: { 'Content-Type': 'application/problem+json' },
  })

/** Unsafe methods need the signed-in cookie and the X-CSRF header, like the brain. */
function guarded(request: Request): Response | null {
  if (!db.session) return problem(401, 'Unauthorized')
  if (request.headers.get('x-csrf') !== CSRF) return problem(400, 'Bad CSRF token')
  return null
}
const publicAccount = ({ password: _p, ...a }: Account & { password: string }): Account => a

const find = (engineId: string, modelId: string) =>
  db.models.find((m) => m.engineId === engineId && m.modelId === modelId)

export const handlers: HttpHandler[] = [
  http.get('/api/:module/drafts/:key', ({ params }) => HttpResponse.json(
    db.drafts[`${db.session?.id}.${String(params.module)}.${String(params.key)}`] ?? { revision: 0, content: null },
  )),
  http.put('/api/:module/drafts/:key', async ({ request, params }) => {
    const body = await request.json() as { accountId: string; revision: number; content: Record<string, unknown> }
    if (!db.session || db.session.id !== body.accountId) return problem(403, 'Forbidden')
    const key = `${db.session.id}.${String(params.module)}.${String(params.key)}`
    if ((db.drafts[key]?.revision ?? 0) !== body.revision) return problem(409, 'Conflict')
    db.drafts[key] = { revision: body.revision + 1, content: body.content }
    return HttpResponse.json({ revision: body.revision + 1 })
  }),
  ...audioHandlers,
  ...mediaHandlers,
  ...videoHandlers,
  ...imageHandlers,
  ...model3dHandlers,
  ...musicHandlers,
  ...songHandlers,
  ...searchHandlers,
  // ---- setup & auth ----
  http.get('/api/setup/state', () => HttpResponse.json({ needsAdmin: db.accounts.length === 0 })),
  http.get('/api/auth/csrf', () => HttpResponse.json({ token: CSRF })),
  http.post('/api/setup/admin', async ({ request }) => {
    if (db.accounts.length > 0) return problem(409, 'Conflict', 'An administrator already exists.')
    if (request.headers.get('x-csrf') !== CSRF) return problem(400, 'Bad CSRF token')
    const c = (await request.json()) as Credentials
    db.accounts.push({ id: 'a1', userName: c.userName, password: c.password, role: 'Admin', createdAt: new Date().toISOString() })
    return new HttpResponse(null, { status: 204 })
  }),
  http.post('/api/auth/login', async ({ request }) => {
    const c = (await request.json()) as Credentials
    const a = db.accounts.find((x) => x.userName === c.userName && x.password === c.password)
    if (!a) return problem(401, 'Unauthorized', 'Bad credentials.')
    db.session = publicAccount(a)
    return HttpResponse.json(db.session)
  }),
  http.post('/api/auth/logout', () => {
    db.session = null
    return new HttpResponse(null, { status: 204 })
  }),
  http.get('/api/auth/me', () => (db.session ? HttpResponse.json(db.session) : problem(401, 'Unauthorized'))),

  // ---- host, engines, modules ----
  http.get('/api/host', () => HttpResponse.json(db.host)),
  http.get('/api/engines', () => HttpResponse.json(db.engines)),
  http.get('/api/modules', () => HttpResponse.json(db.modules)),
  http.put('/api/modules', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const { enabled } = (await request.json()) as { enabled: string[] }
    db.modules = db.modules.map((m) => ({ ...m, enabled: enabled.includes(m.id) }))
    return HttpResponse.json(db.modules)
  }),
  http.post('/api/modules/:id/selftest', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    await delay(150)
    const id = String(params['id'])
    return db.failingSelftests.has(id)
      ? HttpResponse.json({ ok: false, detail: 'engine did not answer' })
      : HttpResponse.json({ ok: true, detail: id === 'llm' ? '12 tokens in 0.8 s' : '1.2 s of audio' })
  }),

  // ---- scheduler ----
  http.get('/api/scheduler', () => HttpResponse.json(db.scheduler)),
  http.get('/api/scheduler/settings', () => HttpResponse.json(db.schedulerSettings)),
  http.put('/api/scheduler/settings', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    db.schedulerSettings = (await request.json()) as SchedulerSettings
    return HttpResponse.json(db.schedulerSettings)
  }),
  http.post('/api/scheduler/instances/:id/stop', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const instance = db.scheduler.instances.find((i) => i.id === params['id'])
    if (!instance) return problem(404, 'Not Found')
    if (instance.activeLeases > 0) return problem(409, 'Conflict', 'The engine is in use.')
    instance.state = 'Stopping'
    instance.stopReason = 'Manual'
    return new HttpResponse(null, { status: 202 })
  }),

  // ---- profiles ----
  http.get('/api/profiles', () => HttpResponse.json(db.profiles)),
  http.post('/api/profiles', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const p = (await request.json()) as { name: string; engineArgsProfile: string }
    if (db.profiles.some((x) => x.name === p.name)) return problem(409, 'Conflict', 'This profile already exists.')
    const profile = { name: p.name, allowedEngines: { any: ['*'] }, engineArgsProfile: p.engineArgsProfile, active: false }
    db.profiles.push(profile)
    return HttpResponse.json(profile, { status: 201 })
  }),
  http.post('/api/profiles/:name/activate', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    db.profiles = db.profiles.map((p) => ({ ...p, active: p.name === params['name'] }))
    return HttpResponse.json({ active: params['name'] })
  }),
  http.delete('/api/profiles/:name', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    db.profiles = db.profiles.filter((p) => p.name !== params['name'])
    return new HttpResponse(null, { status: 204 })
  }),

  // ---- accounts ----
  http.get('/api/accounts', () =>
    db.session ? HttpResponse.json(db.accounts.map(publicAccount)) : problem(401, 'Unauthorized'),
  ),
  http.post('/api/accounts', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const a = (await request.json()) as Credentials & { role: Account['role'] }
    const acc = { id: `a${String(db.accounts.length + 1)}`, userName: a.userName, password: a.password, role: a.role, createdAt: new Date().toISOString() }
    db.accounts.push(acc)
    return HttpResponse.json(publicAccount(acc), { status: 201 })
  }),
  http.put('/api/accounts/:id', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const acc = db.accounts.find((a) => a.id === params['id'])
    if (!acc) return problem(404, 'Not Found')
    const { disabled } = (await request.json()) as { disabled?: boolean }
    if (disabled !== undefined) acc.disabledAt = disabled ? new Date().toISOString() : null
    return HttpResponse.json(publicAccount(acc))
  }),

  // ---- keys ----
  http.get('/api/keys', () => (db.session ? HttpResponse.json(db.keys) : problem(401, 'Unauthorized'))),
  http.post('/api/keys', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const k = (await request.json()) as CreateKeyRequest
    const n = ++db.secretCounter
    const secret = `sia_mockSecretBase62Value${String(n).padStart(6, '0')}`
    const key = { id: `k${String(n + 1)}`, name: k.name, prefix: secret.slice(0, 8), scopes: k.scopes, createdAt: new Date().toISOString() }
    db.keys.push(key)
    return HttpResponse.json({ key, secret }, { status: 201 })
  }),
  http.delete('/api/keys/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const k = db.keys.find((x) => x.id === params['id'])
    if (k) k.revokedAt = new Date().toISOString()
    return new HttpResponse(null, { status: 204 })
  }),

  // ---- models ----
  http.get('/api/models', () =>
    HttpResponse.json({
      items: db.models,
      disk: {
        modelsDir: '/srv/serveur-ia/models',
        usedBytes: db.models.filter((m) => m.state === 'Ready').reduce((n, m) => n + m.bytes, 0),
        freeBytes: 412 * 1024 ** 3,
        totalBytes: 1024 ** 4,
      },
    }),
  ),
  http.post('/api/models/:engine/:model/accept-license', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const m = find(String(params['engine']), String(params['model']))
    if (m) m.licenseAccepted = true
    return new HttpResponse(null, { status: 204 })
  }),
  http.post('/api/models/:engine/:model/download', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const m = find(String(params['engine']), String(params['model']))
    if (!m) return problem(404, 'Not Found')
    if (!m.licenseAccepted) return problem(409, 'Conflict', 'Accept the license first.')
    m.state = 'Downloading'
    m.downloadedBytes = 0
    return new HttpResponse(null, { status: 202 })
  }),

  // ---- tasks ----
  http.get('/api/tasks', () => HttpResponse.json(db.tasks)),
  http.get('/api/tasks/:id', ({ params }) => {
    const t = db.tasks.find((x) => x.id === params['id'])
    return t ? HttpResponse.json(t) : problem(404, 'Not Found')
  }),
  http.post('/api/tasks/:id/cancel', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const t = db.tasks.find((x) => x.id === params['id'])
    if (t) t.state = 'Cancelled'
    return new HttpResponse(null, { status: 204 })
  }),

  // ---- LLM module ----
  ...llmHandlers,
]

/**
 * Streams, for `npm run dev:mock` only. Built lazily because sse() needs a real
 * EventSource; tests drive streams with FakeEventSource instead.
 */
export function createSseHandlers(): HttpHandler[] {
  return [
  sse('/api/scheduler/events', ({ client }) => {
    client.send({ data: JSON.stringify(db.scheduler) })
  }),
  sse('/api/models/:engine/:model/events', async ({ client, params }) => {
    const m = find(String(params['engine']), String(params['model']))
    if (!m) return client.close()
    // Dev only: simulate a download in ten steps, then a short verification.
    while (m.state === 'Downloading' && m.downloadedBytes < m.bytes) {
      m.downloadedBytes = Math.min(m.bytes, m.downloadedBytes + m.bytes / 10)
      client.send({ data: JSON.stringify(m) })
      await delay(500)
    }
    if (m.state === 'Downloading') {
      m.state = 'Verifying'
      client.send({ data: JSON.stringify(m) })
      await delay(800)
      m.state = 'Ready'
      client.send({ data: JSON.stringify(m) })
    }
  }),
  sse('/api/tasks/:id/events', async ({ client, params }) => {
    const t = db.tasks.find((x) => x.id === params['id'])
    if (!t) return client.close()
    while (t.state === 'Running' && t.progressDone < t.progressTotal) {
      await delay(700)
      t.progressDone += 8
      musicTaskTick(t)
      searchTaskTick(t)
      if (t.progressDone >= t.progressTotal) {
        t.progressDone = t.progressTotal
        t.state = 'Succeeded'
        t.endedAt = new Date().toISOString()
        musicTaskTick(t)
        searchTaskTick(t)
        model3dTaskTick(t)
      }
      client.send({ data: JSON.stringify(t) })
    }
  }),
  ]
}
