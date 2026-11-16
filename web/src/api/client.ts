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

/** Human message for any thrown value. */
export function errorMessage(e: unknown, fallback: string): string {
  if (e instanceof ApiError) {
    const first = e.problem.errors ? Object.values(e.problem.errors).flat()[0] : undefined
    return first ?? e.message
  }
  return fallback
}
