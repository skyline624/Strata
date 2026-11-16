import type { ProblemDetails } from './types'

export class ApiError extends Error {
  readonly status: number
  readonly problem: ProblemDetails

  constructor(status: number, problem: ProblemDetails) {
    super(problem.detail ?? problem.title ?? `HTTP ${String(status)}`)
    this.name = 'ApiError'
    this.status = status
    this.problem = problem
  }
}

const SAFE_METHODS = new Set(['GET', 'HEAD', 'OPTIONS'])

let csrfToken: Promise<string> | null = null

/** The CSRF token is bound to the session cookie: forget it on login/logout. */
export function resetCsrf(): void {
  csrfToken = null
}

async function readProblem(res: Response): Promise<ProblemDetails> {
  try {
    const body: unknown = await res.json()
    if (body && typeof body === 'object') return body
  } catch {
    /* empty or non-JSON body */
  }
  return { status: res.status, title: res.statusText }
}

function fetchCsrf(): Promise<string> {
  csrfToken ??= fetch('/api/auth/csrf', { credentials: 'same-origin' })
    .then(async (res) => {
      if (!res.ok) throw new ApiError(res.status, await readProblem(res))
      const body = (await res.json()) as { token: string }
      return body.token
    })
    .catch((e: unknown) => {
      csrfToken = null
      throw e
    })
  return csrfToken
}

export interface RequestOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE'
  body?: unknown
  signal?: AbortSignal
}

export async function api<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const method = options.method ?? 'GET'
  const headers: Record<string, string> = { Accept: 'application/json' }
  if (options.body !== undefined) headers['Content-Type'] = 'application/json'
  if (!SAFE_METHODS.has(method)) headers['X-CSRF'] = await fetchCsrf()

  const init: RequestInit = { method, headers, credentials: 'same-origin' }
  if (options.body !== undefined) init.body = JSON.stringify(options.body)
  if (options.signal) init.signal = options.signal
  const res = await fetch(path, init)

  if (!res.ok) throw new ApiError(res.status, await readProblem(res))
  if (res.status === 204) return undefined as T
  const text = await res.text()
  return (text ? JSON.parse(text) : undefined) as T
}

async function sendRaw(
  path: string,
  method: 'POST' | 'PUT',
  init: { headers: Record<string, string>; body: BodyInit },
): Promise<Response> {
  const headers = { ...init.headers, 'X-CSRF': await fetchCsrf() }
  return fetch(path, { method, headers, body: init.body, credentials: 'same-origin' })
}

/** Multipart upload (the browser sets the boundary). Same CSRF and error handling as api(). */
export async function apiForm<T>(path: string, form: FormData, method: 'POST' | 'PUT' = 'POST'): Promise<T> {
  const res = await sendRaw(path, method, { headers: { Accept: 'application/json' }, body: form })
  if (!res.ok) throw new ApiError(res.status, await readProblem(res))
  const text = await res.text()
  return (text ? JSON.parse(text) : undefined) as T
}

/**
 * Multipart upload with progress (fetch has no upload events): `onProgress` gets 0..1 while the bytes leave.
 * Same CSRF and error handling as apiForm().
 */
export async function apiUpload<T>(path: string, form: FormData, onProgress?: (fraction: number) => void): Promise<T> {
  const csrf = await fetchCsrf()
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', path)
    xhr.withCredentials = true
    xhr.setRequestHeader('Accept', 'application/json')
    xhr.setRequestHeader('X-CSRF', csrf)
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress?.(e.loaded / e.total)
    }
    xhr.onerror = () => {
      reject(new ApiError(0, { status: 0, title: 'Network error' }))
    }
    xhr.onload = () => {
      let body: unknown
      try {
        body = xhr.responseText ? JSON.parse(xhr.responseText) : undefined
      } catch {
        body = undefined
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as T)
      else reject(new ApiError(xhr.status, body && typeof body === 'object' ? body : { status: xhr.status, title: xhr.statusText }))
    }
    xhr.send(form)
  })
}

/** POST a JSON body and get bytes back (audio). Understands the OpenAI error envelope of /v1. */
export async function apiBlob(path: string, body: unknown): Promise<Blob> {
  const res = await sendRaw(path, 'POST', {
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const problem = await readProblem(res)
    const message = (problem as { error?: { message?: string } }).error?.message
    throw new ApiError(res.status, message ? { ...problem, status: res.status, detail: message } : problem)
  }
  return res.blob()
}

/** Human message for any thrown value. */
export function errorMessage(e: unknown, fallback: string): string {
  if (e instanceof ApiError) {
    const first = e.problem.errors ? Object.values(e.problem.errors).flat()[0] : undefined
    return first ?? e.message
  }
  return fallback
}
