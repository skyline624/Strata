import type { ChatMessage, ReasoningEffort } from './types'

export interface StreamHandlers {
  onText: (delta: string) => void
  onReasoning: (delta: string) => void
}

export interface StreamRequest {
  model: string
  history: Pick<ChatMessage, 'role' | 'content' | 'images'>[]
  effort: ReasoningEffort
  signal: AbortSignal
}

/** The OpenAI error envelope, or a plain HTTP status. */
export class ChatError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ChatError'
    this.status = status
  }
}

const toOpenAiMessage = (m: StreamRequest['history'][number]) => ({
  role: m.role,
  content:
    m.images.length === 0
      ? m.content
      : [
          ...(m.content ? [{ type: 'text', text: m.content }] : []),
          ...m.images.map((url) => ({ type: 'image_url', image_url: { url } })),
        ],
})

async function csrfToken(signal: AbortSignal): Promise<string> {
  const res = await fetch('/api/auth/csrf', { credentials: 'same-origin', signal })
  if (!res.ok) throw new ChatError(res.status, res.statusText)
  return ((await res.json()) as { token: string }).token
}

async function errorOf(res: Response): Promise<ChatError> {
  try {
    const body = (await res.json()) as { error?: { message?: string }; detail?: string; title?: string }
    return new ChatError(res.status, body.error?.message ?? body.detail ?? body.title ?? res.statusText)
  } catch {
    return new ChatError(res.status, res.statusText)
  }
}

/**
 * Streams one answer from the brain's OpenAI route with the console cookie. Resolves when the stream ends;
 * rejects with ChatError for an HTTP error or an error frame, and with an AbortError when `signal` fires.
 */
export async function streamChat(req: StreamRequest, handlers: StreamHandlers): Promise<void> {
  const res = await fetch('/v1/chat/completions', {
    method: 'POST',
    credentials: 'same-origin',
    signal: req.signal,
    headers: { 'Content-Type': 'application/json', 'X-CSRF': await csrfToken(req.signal) },
    body: JSON.stringify({
      model: req.model,
      stream: true,
      messages: req.history.map(toOpenAiMessage),
      ...(req.effort === 'off' ? {} : { reasoning_effort: req.effort }),
    }),
  })
  if (!res.ok) throw await errorOf(res)
  if (!res.body) throw new ChatError(res.status, 'empty response')

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) return
    buffer += value
    let end: number
    while ((end = buffer.indexOf('\n\n')) >= 0) {
      const frame = buffer.slice(0, end)
      buffer = buffer.slice(end + 2)
      if (readFrame(frame, handlers)) return
    }
  }
}

/** True on `[DONE]`. */
function readFrame(frame: string, handlers: StreamHandlers): boolean {
  const data = frame
    .split('\n')
    .filter((line) => line.startsWith('data:'))
    .map((line) => line.slice(5).trimStart())
    .join('\n')
  if (data === '') return false
  if (data === '[DONE]') return true
  const chunk = JSON.parse(data) as {
    error?: { message?: string }
    choices?: { delta?: { content?: string | null; reasoning_content?: string | null } }[]
  }
  if (chunk.error) throw new ChatError(500, chunk.error.message ?? 'generation failed')
  const delta = chunk.choices?.[0]?.delta
  if (delta?.reasoning_content) handlers.onReasoning(delta.reasoning_content)
  if (delta?.content) handlers.onText(delta.content)
  return false
}
