/** Views of `/api/llm/conversations` and of `GET /v1/models` (src: modules/llm/ServeurIa.Modules.Llm). */

export interface Conversation {
  id: string
  title: string
  model?: string | null
  createdAt: string
  updatedAt: string
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant' | 'system'
  content: string
  reasoning?: string | null
  /** `data:image/...` URIs attached to a user message. */
  images: string[]
  createdAt: string
}

export interface ConversationDetail extends Conversation {
  messages: ChatMessage[]
}

export interface NewMessage {
  role: 'user' | 'assistant'
  content: string
  reasoning?: string
  images?: string[]
}

export interface LlmModel {
  id: string
  owned_by: string
  context_length?: number
  vision?: boolean
  tools?: boolean
  reasoning?: boolean
}

export interface ModelList {
  object: 'list'
  data: LlmModel[]
}

export type ReasoningEffort = 'off' | 'low' | 'medium' | 'high'
