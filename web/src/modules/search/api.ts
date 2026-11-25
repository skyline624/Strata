/**
 * Search module: types and hooks of `/api/search/*`. The types mirror the C# DTOs of
 * modules/search/ServeurIa.Modules.Search (Dtos.cs, SearchSettings.cs; spec: docs/modules/search.md).
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api, ApiError } from '../../api/client'
import { keys as coreKeys } from '../../api/queries'
import type { TaskState } from '../../api/types'
import type { Conversation } from '../llm/types'

export type SearchMode = 'speed' | 'balanced' | 'quality'
export const MODES: readonly SearchMode[] = ['speed', 'balanced', 'quality']

/** `sources` of a research and `categories` of a raw search. */
export type SourceKind = 'web' | 'academic' | 'discussions' | 'onion'
export const SOURCE_KINDS: readonly SourceKind[] = ['web', 'academic', 'discussions', 'onion']

/** The form's choice; `auto` sends no language, the brain detects the question's own. */
export type SearchLanguage = 'auto' | 'fr' | 'en' | 'es' | 'de'
export const LANGUAGES: readonly SearchLanguage[] = ['auto', 'fr', 'en', 'es', 'de']

/** `JobState` of the brain, as for the tasks. */
export type ResearchState = TaskState

export const isActive = (state: ResearchState | undefined) => state === 'Queued' || state === 'Running'

/** A page the answer was written from; `index` is the `n` of its `[n]` citations. */
export interface ResearchSource {
  index: number
  title: string
  url: string
  snippet: string
  /** Some `[n]` of the answer points to it. */
  cited: boolean
  /** The page needed the JavaScript browser. */
  rendered: boolean
  kind: 'html' | 'pdf' | 'text'
  contentType: string
}

/** Why a page was or was not read (`TracePage.status`). */
export type PageStatus = 'read' | 'skipped_robots' | 'blocked' | 'too_big' | 'timeout' | 'error' | 'unsupported'

/** One search sent to the engines (`TraceQuery`). */
export interface TraceQuery {
  text: string
  /** Engines that answered, comma separated. */
  engine?: string | null
  resultCount: number
  at: string
}

/** What happened to one page of the research (`TracePage`); a page shows up once it has been dealt with. */
export interface TracePage {
  /** The `n` of its citations, given once the passages are chosen (before the writing). */
  index?: number | null
  url: string
  title?: string | null
  domain: string
  status: PageStatus
  rendered: boolean
  bytes?: number | null
  ms?: number | null
  at: string
}

/** The queries and the pages of a research as they happen; filled while it runs. */
export interface ResearchTrace {
  queries: TraceQuery[]
  pages: TracePage[]
}

/** `ResearchDto`: `GET /api/search/research/{id}`, and the 202 of `POST /api/search/research`. */
export interface Research {
  id: string
  sessionRootId?: string | null
  question: string
  mode: SearchMode
  sources: SourceKind[]
  instructions?: string | null
  /** ISO 639-1 code of the question's language. */
  language?: string | null
  state: ResearchState
  taskId: string
  /** Markdown with `[n]` or `[n, m]` citations, already checked by the brain. Set at the end. */
  answer?: string | null
  references: ResearchSource[]
  /** What the citation check and the pipeline found, in English ("Paragraph 2 has no source."). */
  warnings: string[]
  /** Milliseconds of each stage: plan, search, read, rank, write, total. */
  timings: Record<string, number>
  trace: ResearchTrace
  /** The answer being written (refreshed about once a second during `write`); null at the end. */
  partialAnswer?: string | null
  createdAt: string
  endedAt?: string | null
  error?: string | null
}

/** `ResearchBody`. */
export interface ResearchRequest {
  question: string
  mode: SearchMode
  sources: SourceKind[]
  instructions?: string
  language?: string
}

const WARN_UNSOURCED = /^Paragraph \d+ has no source\.?$/
const WARN_REMOVED = /^Citations of unknown sources were removed: (.+?)\.?$/
const WARN_NO_CITE = 'The answer cites no source.'

export const unsourcedCount = (r: Pick<Research, 'warnings'>) => r.warnings.filter((w) => WARN_UNSOURCED.test(w)).length
export const removedCount = (r: Pick<Research, 'warnings'>) =>
  r.warnings.reduce((n, w) => n + (WARN_REMOVED.exec(w)?.[1]?.split(',').length ?? 0), 0)
export const citesNothing = (r: Pick<Research, 'warnings'>) => r.warnings.includes(WARN_NO_CITE)
/** The remarks that the badges do not already say. */
export const otherWarnings = (r: Pick<Research, 'warnings'>) =>
  r.warnings.filter((w) => !WARN_UNSOURCED.test(w) && !WARN_REMOVED.test(w) && w !== WARN_NO_CITE)

/** What the answer may cite: its references, or, while it is written, the pages already numbered. */
export function sourcesOf(r: Pick<Research, 'references' | 'trace'>): ResearchSource[] {
  if (r.references.length > 0) return r.references
  return r.trace.pages.flatMap((p): ResearchSource[] =>
    typeof p.index === 'number'
      ? [{ index: p.index, title: p.title ?? p.url, url: p.url, snippet: '', cited: false, rendered: p.rendered, kind: /\.pdf($|[?#])/i.test(p.url) ? 'pdf' : 'html', contentType: '' }]
      : [],
  )
}

/** Seconds the research took: the brain's own total, else the time between its start and end. */
export function durationSeconds(r: Pick<Research, 'timings' | 'createdAt' | 'endedAt'>): number | null {
  const total = r.timings['total']
  if (total !== undefined) return total / 1000
  return r.endedAt ? (new Date(r.endedAt).getTime() - new Date(r.createdAt).getTime()) / 1000 : null
}

// ---- Raw search and page reading ----

/** `QueryBody`. */
export interface RawQueryRequest {
  query: string
  categories: SourceKind[]
  maxResults: number
}

export interface RawResult {
  title: string
  url: string
  snippet: string
  engine?: string | null
  publishedDate?: string | null
}

/** The structured feedback SearXNG reports alongside the results (`QueryMetaDto`). Every field may be absent. */
export interface RawSearchMeta {
  numberOfResults?: number | null
  queryDurationMs?: number | null
  corrections?: string | null
  suggestions?: string[] | null
}

/** `QueryResponseDto` and the time the call took (measured here). */
export interface RawSearch {
  results: RawResult[]
  /** "engine: reason" of the engines that did not answer. */
  unresponsiveEngines: string[]
  /** The structured feedback of the engines, when SearXNG reports it. */
  meta?: RawSearchMeta | null
  elapsedMs: number
}

/** What the form asks (the body adds `maxChars`, and `render: true` only when forced). */
export interface FetchRequest {
  url: string
  render: boolean
}

/** `PageContent` and the time the call took (measured here). */
export interface FetchedPage {
  url: string
  finalUrl: string
  title: string
  author?: string | null
  language?: string | null
  published?: string | null
  contentType: string
  rendered: boolean
  /** The text was cut at `maxChars`. */
  truncated: boolean
  markdown: string
  bytes: number
  /** PDF only. */
  pages?: number | null
  /** `ignored` when the administrator turned robots.txt off (a page it forbids is a 403). */
  robots: 'allowed' | 'ignored'
  elapsedMs: number
}

const PAGE_MAX_CHARS = 60_000

export type FetchFailure = 'robots' | 'tooBig' | 'timeout' | 'rateLimited' | 'refused' | 'other'

/** The brain answers a refused page with a problem whose status says why (403 robots, 413 size, 504 time, 429 rate, 400 address or type). */
export function fetchFailure(e: unknown): FetchFailure {
  if (!(e instanceof ApiError)) return 'other'
  return e.status === 403 ? 'robots' : e.status === 413 ? 'tooBig' : e.status === 504 ? 'timeout' : e.status === 429 ? 'rateLimited' : e.status === 400 ? 'refused' : 'other'
}

// ---- Health and settings ----

/** `SearchHealth`. */
export interface SearchHealth {
  status: 'ok' | 'degraded' | 'disabled'
  searxng: { configured: boolean; reachable: boolean; error?: string | null; engines: string[] }
  browser: { configured: boolean; reachable: boolean; state: 'Ready' | 'Unreachable' | 'NotConfigured' }
  /** "engine: reason" seen in the last searches. */
  recentUnresponsiveEngines: string[]
  /** The language model the research writes with (any LLM engine the scheduler picks). */
  llm: { model?: string | null; state: 'Ready' | 'Starting' | 'NotLoaded' | 'Unavailable' }
  /** The Tor proxy the engines go through; null when none is configured. */
  tor?: { configured: boolean; reachable: boolean; error?: string | null } | null
}

export type SearxState = 'ok' | 'degraded' | 'down'
export type BrowserState = 'ok' | 'down' | 'absent'
export type LlmState = 'ready' | 'loading' | 'idle' | 'down'

export const searxState = (h: SearchHealth): SearxState =>
  !h.searxng.configured || !h.searxng.reachable ? 'down' : h.recentUnresponsiveEngines.length > 0 ? 'degraded' : 'ok'
export const browserState = (h: SearchHealth): BrowserState => (h.browser.state === 'Ready' ? 'ok' : h.browser.state === 'Unreachable' ? 'down' : 'absent')
export const llmState = (h: SearchHealth): LlmState => ({ Ready: 'ready', Starting: 'loading', NotLoaded: 'idle', Unavailable: 'down' } as const)[h.llm.state]
/** 'ok', 'down' or 'absent' (no proxy configured). */
export const torState = (h: SearchHealth): 'ok' | 'down' | 'absent' => (!h.tor?.configured ? 'absent' : h.tor.reachable ? 'ok' : 'down')
/** Names of the engines that failed lately ("bing: timeout" -> "bing"). */
export const failedEngines = (h: SearchHealth): string[] => [...new Set(h.recentUnresponsiveEngines.map((e) => e.split(':')[0]?.trim() ?? e))]

/** `SearchSettings`. */
export interface SearchSettings {
  respectRobots: boolean
  /** Page and search requests per minute and per key. */
  requestsPerMinute: number
  /** Pause between two requests to one site. */
  hostIntervalMs: number
  /** 0 keeps the researches until they are deleted. */
  retentionDays: number
  browserEnabled: boolean
}

/** `GET /api/search/settings`. */
export interface SearchSettingsView {
  settings: SearchSettings
  /** Engines SearXNG has enabled (fixed by its settings.yml). */
  engines: string[]
}

export const searchKeys = {
  all: ['search'] as const,
  health: ['search', 'health'] as const,
  settings: ['search', 'settings'] as const,
  list: ['search', 'research'] as const,
  one: (id: string) => ['search', 'research', id] as const,
  session: (id: string) => ['search', 'research-session', id] as const,
  raw: (r: RawQueryRequest) => ['search', 'raw', r] as const,
  page: (r: FetchRequest) => ['search', 'page', r] as const,
}

export const useSearchHealth = () =>
  useQuery({
    queryKey: searchKeys.health,
    queryFn: () => api<SearchHealth>('/api/search/health'),
    staleTime: 0,
    refetchInterval: 20_000,
  })

export const useResearches = () =>
  useQuery({
    queryKey: searchKeys.list,
    queryFn: () => api<Research[]>('/api/search/research?limit=200'),
    refetchInterval: (q) => (q.state.data?.some((r) => isActive(r.state)) ? 3000 : false),
  })

export const useResearch = (id: string) =>
  useQuery({
    queryKey: searchKeys.one(id),
    queryFn: () => api<Research>(`/api/search/research/${encodeURIComponent(id)}`),
    // The task stream is the fast path; polling keeps the page right when it is cut.
    refetchInterval: (q) => (q.state.data && isActive(q.state.data.state) ? 1500 : false),
  })

export function useCreateResearch() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (body: ResearchRequest) => api<Research>('/api/search/research', { method: 'POST', body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: searchKeys.list }),
  })
}

export const useResearchSession = (id: string) =>
  useQuery({
    queryKey: searchKeys.session(id),
    queryFn: () => api<Research[]>(`/api/search/research/${encodeURIComponent(id)}/session`),
    enabled: Boolean(id),
    refetchInterval: (q) => (q.state.data?.some((r) => isActive(r.state)) ? 3000 : false),
  })

export function useFollowUpResearch(root: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (body: { question: string; mode?: SearchMode }) =>
      api<Research>(`/api/search/research/${encodeURIComponent(root)}/follow-ups`, { method: 'POST', body }),
    onSuccess: (turn) => {
      qc.setQueryData(searchKeys.one(turn.id), turn)
      qc.setQueryData<Research[]>(searchKeys.session(root), (turns) =>
        turns && !turns.some((old) => old.id === turn.id) ? [...turns, turn] : turns,
      )
      void qc.invalidateQueries({ queryKey: searchKeys.session(root) })
    },
  })
}

/** Stops the task; the research stays in the history, without an answer. */
export function useCancelResearch() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (taskId: string) => api<void>(`/api/tasks/${encodeURIComponent(taskId)}/cancel`, { method: 'POST' }),
    onSuccess: async () => {
      await Promise.all([qc.invalidateQueries({ queryKey: searchKeys.all }), qc.invalidateQueries({ queryKey: coreKeys.tasks })])
    },
  })
}

export function useDeleteResearch() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(`/api/search/research/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    onSuccess: (_d, id) => {
      qc.removeQueries({ queryKey: searchKeys.one(id) })
      return qc.invalidateQueries({ queryKey: searchKeys.all })
    },
  })
}

/** Results of a raw search; a given search is fetched once, so coming back to the tab keeps them. */
export const useRawSearch = (request: RawQueryRequest | null) =>
  useQuery({
    queryKey: searchKeys.raw(request ?? { query: '', categories: [], maxResults: 0 }),
    queryFn: async (): Promise<RawSearch> => {
      const started = performance.now()
      const res = await api<{ results: RawResult[]; unresponsiveEngines: string[]; meta?: RawSearchMeta | null }>('/api/search/query', { method: 'POST', body: request })
      return { ...res, elapsedMs: performance.now() - started }
    },
    enabled: request !== null,
    staleTime: Infinity,
    retry: false,
  })

export const useFetchedPage = (request: FetchRequest | null) =>
  useQuery({
    queryKey: searchKeys.page(request ?? { url: '', render: false }),
    queryFn: async (): Promise<FetchedPage> => {
      const started = performance.now()
      const page = await api<Omit<FetchedPage, 'elapsedMs'>>('/api/search/fetch', {
        method: 'POST',
        body: { url: request?.url, maxChars: PAGE_MAX_CHARS, ...(request?.render && { render: true }) },
      })
      return { ...page, elapsedMs: performance.now() - started }
    },
    enabled: request !== null,
    staleTime: Infinity,
    retry: false,
  })

export const useSearchSettings = (enabled: boolean) =>
  useQuery({ queryKey: searchKeys.settings, queryFn: () => api<SearchSettingsView>('/api/search/settings'), enabled, staleTime: 0 })

export function useSaveSearchSettings() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (settings: SearchSettings) => api<SearchSettings>('/api/search/settings', { method: 'PUT', body: settings }),
    onSuccess: async () => {
      await Promise.all([qc.invalidateQueries({ queryKey: searchKeys.settings }), qc.invalidateQueries({ queryKey: searchKeys.health })])
    },
  })
}

/** "Test" button: asks the brain for its health now (it keeps the last answer for 20 seconds). */
export const useTestHealth = () => useMutation({ mutationFn: () => api<SearchHealth>('/api/search/health') })

/**
 * "Continue in the chat": a conversation of the LLM module made of the question and of the answer
 * with its sources (the chat page has no entry point for a prepared message). Resolves to its id.
 */
export function useContinueInChat() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async ({ question, answer }: { question: string; answer: string }) => {
      const conversation = await api<Conversation>('/api/llm/conversations', { method: 'POST', body: {} })
      const messages = `/api/llm/conversations/${conversation.id}/messages`
      await api(messages, { method: 'POST', body: { role: 'user', content: question } })
      await api(messages, { method: 'POST', body: { role: 'assistant', content: answer } })
      return conversation.id
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ['llm', 'conversations'] }),
  })
}
