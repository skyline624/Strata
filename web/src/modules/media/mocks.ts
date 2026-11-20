import { http, HttpResponse, type HttpHandler } from 'msw'
import type { ProblemDetails } from '../../api/types'
import { db } from '../../mocks/db'
import type { Lora, MediaItem, MediaKind } from './api'
import { hueOf } from './util'

// Same contract as mocks/handlers.ts (kept local so that file needs no change).
const CSRF = 'mock-csrf-token'

export const problem = (status: number, title: string, extra: Record<string, unknown> = {}) =>
  HttpResponse.json({ status, title, ...extra } satisfies ProblemDetails, {
    status,
    headers: { 'Content-Type': 'application/problem+json' },
  })

/** Unsafe methods need the signed-in cookie and the X-CSRF header, like the brain. */
export function guarded(request: Request): Response | null {
  if (!db.session) return problem(401, 'Unauthorized')
  if (request.headers.get('x-csrf') !== CSRF) return problem(400, 'Bad CSRF token')
  return null
}

export const noContent = () => new HttpResponse(null, { status: 204 })
export const nowIso = () => new Date().toISOString()

export interface MediaMockState {
  items: MediaItem[]
  loras: Lora[]
  /** Modules say here when a file is in use (the brain answers 409 then). */
  usage: ((mediaId: string) => boolean)[]
  counter: number
}

// State hangs off the current db object, so resetDb() resets it too.
const states = new WeakMap<object, MediaMockState>()

export function mediaMock(): MediaMockState {
  let st = states.get(db)
  if (!st) {
    st = { items: [], loras: [], usage: [], counter: 0 }
    states.set(db, st)
  }
  return st
}

export const nextId = (prefix: string) => `${prefix}${String(++mediaMock().counter)}`

const MIME: Record<MediaKind, string> = { video: 'video/mp4', image: 'image/png', audio: 'audio/mpeg', model: 'model/gltf-binary' }

export function addMedia(kind: MediaKind, over: Partial<MediaItem> = {}): MediaItem {
  const id = over.id ?? nextId('m')
  const item: MediaItem = {
    id,
    kind,
    mimeType: MIME[kind],
    bytes: 4_200_000,
    sha256: id.padEnd(64, '0'),
    width: kind === 'audio' ? null : kind === 'image' ? 1024 : 768,
    height: kind === 'audio' ? null : kind === 'image' ? 1024 : 432,
    durationSeconds: kind === 'image' ? null : 6,
    originalName: `${id}.${kind === 'video' ? 'mp4' : kind === 'image' ? 'png' : 'mp3'}`,
    createdAt: nowIso(),
    url: `/api/media/${id}`,
    thumbnailUrl: `/api/media/${id}/thumbnail`,
    sheetUrl: `/api/media/${id}/sheet`,
    ...over,
  }
  mediaMock().items.push(item)
  return item
}

/** File name and size of the first file part of a multipart body (bytes are not needed by a mock). */
async function readFile(request: Request): Promise<{ name: string; type: string } | null> {
  const boundary = /boundary=([^;]+)/.exec(request.headers.get('content-type') ?? '')?.[1]
  if (!boundary) return null
  for (const part of (await request.text()).split(`--${boundary}`)) {
    const m = /name="file"; filename="([^"]*)"\r\nContent-Type: ([^\r\n]*)/i.exec(part)
    if (m?.[1] !== undefined) return { name: m[1], type: m[2] ?? '' }
  }
  return null
}

/** A gradient "scene" in SVG, tinted from the id: stands for a thumbnail without any binary asset. */
export function sceneSvg(seed: string, w = 640, h = 360): string {
  const hue = hueOf(seed)
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${String(w)} ${String(h)}" width="${String(w)}" height="${String(h)}">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="oklch(.46 .14 ${String(hue)})"/><stop offset="1" stop-color="oklch(.22 .09 ${String(hue + 50)})"/></linearGradient>
<radialGradient id="s"><stop offset="0" stop-color="oklch(.92 .12 ${String(hue + 25)})"/><stop offset="1" stop-color="oklch(.92 .12 ${String(hue + 25)})" stop-opacity="0"/></radialGradient></defs>
<rect width="${String(w)}" height="${String(h)}" fill="url(#g)"/>
<circle cx="${String(w * 0.78)}" cy="${String(h * 0.28)}" r="${String(h * 0.26)}" fill="url(#s)"/>
<polygon points="0,${String(h * 0.8)} ${String(w * 0.14)},${String(h * 0.62)} ${String(w * 0.3)},${String(h * 0.76)} ${String(w * 0.52)},${String(h * 0.55)} ${String(w * 0.7)},${String(h * 0.72)} ${String(w * 0.86)},${String(h * 0.6)} ${String(w)},${String(h * 0.76)} ${String(w)},${String(h)} 0,${String(h)}" fill="oklch(.16 .05 ${String(hue)})"/>
</svg>`
}

const svg = (body: string) => new HttpResponse(body, { headers: { 'Content-Type': 'image/svg+xml' } })

export const mediaHandlers: HttpHandler[] = [
  http.get('/api/media', ({ request }) => {
    const url = new URL(request.url)
    const kind = url.searchParams.get('kind')
    const q = url.searchParams.get('q')?.toLowerCase()
    return HttpResponse.json(
      [...mediaMock().items]
        .reverse()
        .filter((m) => (!kind || m.kind === kind) && (!q || (m.originalName ?? '').toLowerCase().includes(q))),
    )
  }),
  http.post('/api/media', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const file = await readFile(request)
    if (!file) return problem(400, 'Bad Request', { detail: 'file is required' })
    const kind = file.type.split('/')[0]
    if (kind !== 'video' && kind !== 'image' && kind !== 'audio' && kind !== 'model') return problem(415, 'Unsupported Media Type')
    const known = mediaMock().items.find((m) => m.originalName === file.name && m.kind === kind)
    if (known) return HttpResponse.json(known, { status: 200 })
    return HttpResponse.json(addMedia(kind, { originalName: file.name, mimeType: file.type }), { status: 201 })
  }),
  http.get('/api/media/:id/info', ({ params }) => {
    const m = mediaMock().items.find((x) => x.id === params['id'])
    return m ? HttpResponse.json(m) : problem(404, 'Not Found')
  }),
  http.get('/api/media/:id/thumbnail', ({ params }) => {
    const m = mediaMock().items.find((x) => x.id === params['id'])
    if (!m || m.kind === 'audio') return problem(404, 'Not Found')
    return svg(sceneSvg(m.id))
  }),
  http.get('/api/media/:id/sheet', ({ params }) => {
    const m = mediaMock().items.find((x) => x.id === params['id'])
    if (m?.kind !== 'video') return problem(404, 'Not Found')
    const cells = Array.from({ length: 12 }, (_, i) => {
      const x = (i % 4) * 160
      const y = Math.floor(i / 4) * 90
      return `<g transform="translate(${String(x)} ${String(y)})"><svg width="160" height="90" viewBox="0 0 640 360">${sceneSvg(`${m.id}${String(i)}`).replace(/<\/?svg[^>]*>/g, '')}</svg><text x="6" y="84" fill="white" font-size="10" font-family="monospace">${String(i * 12).padStart(3, '0')}</text></g>`
    })
    return svg(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 270">${cells.join('')}</svg>`)
  }),
  http.get('/api/media/:id', ({ params }) => {
    const m = mediaMock().items.find((x) => x.id === params['id'])
    if (!m) return problem(404, 'Not Found')
    return m.kind === 'image' ? svg(sceneSvg(m.id, 1024, 1024)) : new HttpResponse(new Uint8Array([0, 0, 0, 0]), { headers: { 'Content-Type': m.mimeType } })
  }),
  http.delete('/api/media/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = mediaMock()
    const id = String(params['id'])
    if (!st.items.some((m) => m.id === id)) return problem(404, 'Not Found')
    if (st.usage.some((used) => used(id))) return problem(409, 'This file is used by a module.')
    st.items = st.items.filter((m) => m.id !== id)
    return noContent()
  }),
  http.get('/api/loras', () => HttpResponse.json(mediaMock().loras)),
]

/** Demo content for `npm run dev:mock` (tests start from an empty library). */
export function seedMediaDemo(): void {
  addMedia('video', { id: 'imp-video', originalName: 'maquette_habitacle.mp4', durationSeconds: 6 })
  addMedia('image', { id: 'imp-style', originalName: 'ref_style_neon.png', width: 1536, height: 1024 })
  addMedia('image', { id: 'imp-hero', originalName: 'personnage_esprit.png' })
  addMedia('model', { id: 'mdl-1', originalName: 'robot_porteur.glb', bytes: 8_400_000, createdAt: new Date(Date.now() - 86_400_000).toISOString() })
  addMedia('model', { id: 'mdl-2', originalName: 'lanterne_cyberpunk.glb', bytes: 3_100_000 })
  addMedia('audio', { id: 'trk-1', originalName: 'Nocturne synthwave.mp3', durationSeconds: 96 })
  addMedia('audio', { id: 'trk-2', originalName: 'Pluie douce (piano).mp3', durationSeconds: 140 })
  mediaMock().loras.push(
    { id: 'lora-1000', name: 'zq7vex', baseModel: 'minimax-h3', bytes: 310_000_000, sha256: 'a'.repeat(64), card: { step: '1000', recommendedWeight: 1, note: 'Identité légère, mouvement libre' }, source: 'imported', createdAt: nowIso() },
    { id: 'lora-2000', name: 'zq7vex', baseModel: 'minimax-h3', bytes: 310_000_000, sha256: 'b'.repeat(64), card: { step: '2000', recommendedWeight: 1.3, note: 'Équilibre recommandé' }, source: 'imported', createdAt: nowIso() },
    { id: 'lora-3000', name: 'zq7vex', baseModel: 'minimax-h3', bytes: 310_000_000, sha256: 'c'.repeat(64), card: { step: '3000', recommendedWeight: 1, note: 'Identité forte, mouvement plus rigide' }, source: 'imported', createdAt: nowIso() },
  )
}
