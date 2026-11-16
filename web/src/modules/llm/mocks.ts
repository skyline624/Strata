import { delay, http, HttpResponse, type HttpHandler } from 'msw'
import { db } from '../../mocks/db'
import type { ChatMessage, Conversation, LlmModel, NewMessage } from './types'

const CSRF = 'mock-csrf-token'

interface StoredConversation extends Conversation {
  messages: ChatMessage[]
}

/** The mocked LLM module: its models, the signed-in account's conversations, and the knobs tests turn. */
export interface LlmMock {
  models: LlmModel[]
  conversations: StoredConversation[]
  /** Bodies received by `POST /v1/chat/completions`. */
  requests: Record<string, unknown>[]
  /** Pause between streamed tokens. */
  tokenDelayMs: number
  /** When set, `POST /v1/chat/completions` fails with this status. */
  chatFailure: number | null
  /** When set, `GET /v1/models` fails with this status. */
  modelsFailure: number | null
  nextId: number
}

export function createLlmMock(): LlmMock {
  return {
    models: [
      { id: 'fake-llm', owned_by: 'fake-engine', context_length: 4096, vision: true, tools: true, reasoning: true },
      { id: 'mini', owned_by: 'fake-engine', context_length: 2048, vision: false, tools: false, reasoning: false },
    ],
    conversations: [],
    requests: [],
    tokenDelayMs: 0,
    chatFailure: null,
    modelsFailure: null,
    nextId: 1,
  }
}

export let llmMock = createLlmMock()

export function resetLlmMock(): void {
  llmMock = createLlmMock()
}

const problem = (status: number, title: string) =>
  HttpResponse.json({ status, title }, { status, headers: { 'Content-Type': 'application/problem+json' } })

const openAiError = (status: number, message: string) =>
  HttpResponse.json({ error: { message, type: 'server_error', param: null, code: null } }, { status })

/** Same rules as the brain: signed in, and unsafe methods carry the CSRF header. */
function denied(request: Request): Response | null {
  if (!db.session) return problem(401, 'Unauthorized')
  if (request.method !== 'GET' && request.headers.get('x-csrf') !== CSRF) return problem(400, 'Bad CSRF token')
  return null
}

const view = ({ messages: _messages, ...c }: StoredConversation): Conversation => c

const sseFrame = (data: unknown) => `data: ${typeof data === 'string' ? data : JSON.stringify(data)}\n\n`

const chunk = (delta: Record<string, unknown>, finish: string | null = null) => ({
  id: 'chatcmpl-mock',
  object: 'chat.completion.chunk',
  created: 0,
  model: 'fake-llm',
  choices: [{ index: 0, delta, finish_reason: finish }],
})

function echoOf(messages: { role: string; content: unknown }[]): string {
  const last = messages.filter((m) => m.role === 'user').at(-1)
  const content = last?.content
  const text = Array.isArray(content)
    ? (content as { type: string; text?: string }[]).filter((p) => p.type === 'text').map((p) => p.text ?? '').join(' ')
    : typeof content === 'string'
      ? content
      : ''
  return `echo: ${text}`
}

export const llmHandlers: HttpHandler[] = [
  http.get('/v1/models', () => {
    if (!db.session) return openAiError(401, 'Missing or invalid API key.')
    if (llmMock.modelsFailure) return openAiError(llmMock.modelsFailure, 'The LLM module is disabled.')
    return HttpResponse.json({ object: 'list', data: llmMock.models })
  }),

  http.post('/v1/chat/completions', async ({ request }) => {
    const refused = denied(request)
    if (refused) return refused
    const body = (await request.json()) as { messages: { role: string; content: unknown }[]; reasoning_effort?: string } & Record<string, unknown>
    llmMock.requests.push(body)
    if (llmMock.chatFailure) return openAiError(llmMock.chatFailure, 'The engine failed to start.')

    const words = echoOf(body.messages).split(' ')
    const frames = [
      chunk({ role: 'assistant', content: '' }),
      ...(body.reasoning_effort ? [chunk({ reasoning_content: `thinking (${body.reasoning_effort})` })] : []),
      ...words.map((w, i) => chunk({ content: i === 0 ? w : ` ${w}` })),
      chunk({}, 'stop'),
    ]
    const encoder = new TextEncoder()
    let cancelled = false
    const stream = new ReadableStream<Uint8Array>({
      async start(controller) {
        for (const frame of frames) {
          if (cancelled) return
          controller.enqueue(encoder.encode(sseFrame(frame)))
          if (llmMock.tokenDelayMs > 0) await delay(llmMock.tokenDelayMs)
        }
        if (!cancelled) {
          controller.enqueue(encoder.encode(sseFrame('[DONE]')))
          controller.close()
        }
      },
      cancel() {
        cancelled = true
      },
    })
    return new HttpResponse(stream, { headers: { 'Content-Type': 'text/event-stream' } })
  }),

  http.get('/api/llm/conversations', () =>
    db.session
      ? HttpResponse.json([...llmMock.conversations].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)).map(view))
      : problem(401, 'Unauthorized'),
  ),

  http.post('/api/llm/conversations', async ({ request }) => {
    const refused = denied(request)
    if (refused) return refused
    const body = (await request.json()) as { title?: string; model?: string }
    const now = new Date().toISOString()
    const c: StoredConversation = {
      id: `c${String(llmMock.nextId++)}`,
      title: body.title ?? '',
      model: body.model ?? null,
      createdAt: now,
      updatedAt: now,
      messages: [],
    }
    llmMock.conversations.push(c)
    return HttpResponse.json(view(c), { status: 201 })
  }),

  http.get('/api/llm/conversations/:id', ({ params }) => {
    const c = llmMock.conversations.find((x) => x.id === params['id'])
    return c ? HttpResponse.json(c) : problem(404, 'Not Found')
  }),

  http.patch('/api/llm/conversations/:id', async ({ request, params }) => {
    const refused = denied(request)
    if (refused) return refused
    const c = llmMock.conversations.find((x) => x.id === params['id'])
    if (!c) return problem(404, 'Not Found')
    const body = (await request.json()) as { title?: string; model?: string }
    c.title = body.title ?? c.title
    c.model = body.model ?? c.model
    return HttpResponse.json(view(c))
  }),

  http.delete('/api/llm/conversations/:id', ({ request, params }) => {
    const refused = denied(request)
    if (refused) return refused
    const before = llmMock.conversations.length
    llmMock.conversations = llmMock.conversations.filter((x) => x.id !== params['id'])
    return llmMock.conversations.length < before ? new HttpResponse(null, { status: 204 }) : problem(404, 'Not Found')
  }),

  http.post('/api/llm/conversations/:id/messages', async ({ request, params }) => {
    const refused = denied(request)
    if (refused) return refused
    const c = llmMock.conversations.find((x) => x.id === params['id'])
    if (!c) return problem(404, 'Not Found')
    const body = (await request.json()) as NewMessage
    const now = new Date().toISOString()
    const message: ChatMessage = {
      id: `m${String(llmMock.nextId++)}`,
      role: body.role,
      content: body.content,
      reasoning: body.reasoning ?? null,
      images: body.images ?? [],
      createdAt: now,
    }
    c.messages.push(message)
    c.updatedAt = now
    if (c.title === '' && body.role === 'user') c.title = body.content.split('\n')[0]?.slice(0, 60) || 'Image'
    return HttpResponse.json(message, { status: 201 })
  }),
]
