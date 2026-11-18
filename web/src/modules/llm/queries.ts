import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../../api/client'
import type { ChatMessage, Conversation, ConversationDetail, ModelList, NewMessage } from './types'

export const llmKeys = {
  models: ['llm', 'models'] as const,
  conversations: ['llm', 'conversations'] as const,
  conversation: (id: string) => ['llm', 'conversations', id] as const,
}

export const useLlmModels = () =>
  useQuery({ queryKey: llmKeys.models, queryFn: () => api<ModelList>('/v1/models'), staleTime: 0 })

export const useConversations = () =>
  useQuery({ queryKey: llmKeys.conversations, queryFn: () => api<Conversation[]>('/api/llm/conversations') })

export const useConversation = (id: string | null) =>
  useQuery({
    queryKey: llmKeys.conversation(id ?? ''),
    queryFn: () => api<ConversationDetail>(`/api/llm/conversations/${id ?? ''}`),
    enabled: id !== null,
  })

export function useCreateConversation() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (body: { model?: string; guidePrompt?: boolean; title?: string }) =>
      api<Conversation>('/api/llm/conversations', { method: 'POST', body }),
    onSuccess: (created, input) => {
      // Open it empty at once: the page must not wait for a fetch to show the first message.
      if (!input.guidePrompt) qc.setQueryData<ConversationDetail>(llmKeys.conversation(created.id), { ...created, messages: [] })
      return qc.invalidateQueries({ queryKey: llmKeys.conversations, exact: true })
    },
  })
}

export function useSetConversationModel() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ id, model }: { id: string; model: string }) =>
      api<Conversation>(`/api/llm/conversations/${id}`, { method: 'PATCH', body: { model } }),
    onSuccess: () => qc.invalidateQueries({ queryKey: llmKeys.conversations }),
  })
}

export function useDeleteConversation() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(`/api/llm/conversations/${id}`, { method: 'DELETE' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: llmKeys.conversations }),
  })
}

/** Saves a message, shows it at once in the open conversation, and refreshes the list (title, order). */
export function useSaveMessage() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ id, message }: { id: string; message: NewMessage; onCached?: () => void }) =>
      api<ChatMessage>(`/api/llm/conversations/${id}/messages`, { method: 'POST', body: message }),
    onSuccess: async (saved, { id, onCached }) => {
      qc.setQueryData<ConversationDetail>(llmKeys.conversation(id), (detail) =>
        detail ? { ...detail, messages: [...detail.messages, saved] } : detail,
      )
      onCached?.()
      await qc.invalidateQueries({ queryKey: llmKeys.conversations })
    },
  })
}
