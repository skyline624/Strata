import { useMutation, useQuery, useQueryClient, type QueryKey } from '@tanstack/react-query'
import { api, apiBlob, apiForm } from '../../api/client'
import type {
  AssignSpeakerRequest,
  BuiltinVoice,
  Person,
  ReferenceVoice,
  SpeechModel,
  SpeechRequest,
  Summary,
  SummaryLanguage,
  SummaryStyle,
  Transcription,
  TranscriptionSummary,
} from './types'

const BASE = '/api/audio'

export const audioKeys = {
  transcriptions: ['audio', 'transcriptions'] as const,
  transcription: (id: string) => ['audio', 'transcriptions', id] as const,
  summaries: (id: string) => ['audio', 'summaries', id] as const,
  persons: ['audio', 'persons'] as const,
  voices: ['audio', 'voices'] as const,
  builtin: ['audio', 'builtin-voices'] as const,
  models: ['audio', 'speech-models'] as const,
}

export const exportUrl = (id: string, format: string) =>
  `${BASE}/transcriptions/${encodeURIComponent(id)}/export?format=${format}`

function useAudioMutation<TArg, TRes>(fn: (arg: TArg) => Promise<TRes>, ...invalidate: QueryKey[]) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: fn,
    onSuccess: async () => {
      await Promise.all(invalidate.map((queryKey) => qc.invalidateQueries({ queryKey })))
    },
  })
}

// ---- Transcriptions ----

export const useTranscriptions = () =>
  useQuery({
    queryKey: audioKeys.transcriptions,
    queryFn: () => api<TranscriptionSummary[]>(`${BASE}/transcriptions`),
  })

export const useTranscription = (id: string) =>
  useQuery({
    queryKey: audioKeys.transcription(id),
    queryFn: () => api<Transcription>(`${BASE}/transcriptions/${encodeURIComponent(id)}`),
  })

export interface UploadRequest {
  file: Blob
  fileName: string
  language: string
  splitChannels?: boolean
  diarize: boolean
  numSpeakers: string
  minSpeakers: string
  maxSpeakers: string
}

export const useUploadTranscription = () =>
  useAudioMutation(
    (r: UploadRequest) => {
      const form = new FormData()
      form.append('file', r.file, r.fileName)
      if (r.language) form.append('language', r.language)
      if (r.splitChannels) form.append('channelMode', 'split')
      form.append('diarize', String(r.diarize))
      if (r.diarize && r.numSpeakers) form.append('numSpeakers', r.numSpeakers)
      if (r.diarize && !r.numSpeakers && r.minSpeakers) form.append('minSpeakers', r.minSpeakers)
      if (r.diarize && !r.numSpeakers && r.maxSpeakers) form.append('maxSpeakers', r.maxSpeakers)
      return apiForm<{ transcriptionId: string; taskId: string }>(`${BASE}/transcriptions`, form)
    },
    audioKeys.transcriptions,
  )

export const useDeleteTranscription = () =>
  useAudioMutation(
    (id: string) => api<void>(`${BASE}/transcriptions/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    audioKeys.transcriptions,
  )

export function useAssignSpeaker(transcriptionId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ label, body }: { label: string; body: AssignSpeakerRequest }) =>
      api<Transcription>(
        `${BASE}/transcriptions/${encodeURIComponent(transcriptionId)}/speakers/${encodeURIComponent(label)}`,
        { method: 'PUT', body },
      ),
    onSuccess: async (data) => {
      qc.setQueryData(audioKeys.transcription(transcriptionId), data)
      await qc.invalidateQueries({ queryKey: audioKeys.persons })
    },
  })
}

// ---- Summaries ----

export const useSummaries = (transcriptionId: string) =>
  useQuery({
    queryKey: audioKeys.summaries(transcriptionId),
    queryFn: () => api<Summary[]>(`${BASE}/transcriptions/${encodeURIComponent(transcriptionId)}/summaries`),
  })

export const useCreateSummary = () =>
  useMutation({
    mutationFn: (r: { transcriptionId: string; style: SummaryStyle; language: SummaryLanguage }) =>
      api<{ taskId: string }>(`${BASE}/summaries`, { method: 'POST', body: r }),
  })

export const useDeleteSummary = (transcriptionId: string) =>
  useAudioMutation(
    (id: string) => api<void>(`${BASE}/summaries/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    audioKeys.summaries(transcriptionId),
  )

// ---- Persons ----

const personPath = (id: string) => `${BASE}/persons/${encodeURIComponent(id)}`

export const usePersons = () =>
  useQuery({ queryKey: audioKeys.persons, queryFn: () => api<Person[]>(`${BASE}/persons`) })

export const useCreatePerson = () =>
  useAudioMutation(
    (p: { name: string; aliases: string[] }) => api<Person>(`${BASE}/persons`, { method: 'POST', body: p }),
    audioKeys.persons,
  )

export const useUpdatePerson = () =>
  useAudioMutation(
    (p: { id: string; name: string; aliases: string[] }) =>
      api<Person>(personPath(p.id), { method: 'PUT', body: { name: p.name, aliases: p.aliases } }),
    audioKeys.persons,
  )

export const useMergePerson = () =>
  useAudioMutation(
    (p: { id: string; intoId: string }) =>
      api<Person>(`${personPath(p.id)}/merge`, { method: 'POST', body: { intoId: p.intoId } }),
    audioKeys.persons,
    audioKeys.transcriptions,
  )

export const useDeletePerson = () =>
  useAudioMutation(
    (id: string) => api<void>(personPath(id), { method: 'DELETE' }),
    audioKeys.persons,
    audioKeys.transcriptions,
  )

export const useDeletePrint = () =>
  useAudioMutation(
    (p: { personId: string; printId?: string }) =>
      api<void>(`${personPath(p.personId)}/prints${p.printId ? `/${encodeURIComponent(p.printId)}` : ''}`, {
        method: 'DELETE',
      }),
    audioKeys.persons,
    audioKeys.transcriptions,
  )

// ---- Voices & speech ----

export const useVoices = () =>
  useQuery({ queryKey: audioKeys.voices, queryFn: () => api<ReferenceVoice[]>(`${BASE}/voices`) })

/** Asking for the built-in voices starts the voice engine: only do it when the chosen model has some. */
export const useBuiltinVoices = (enabled = true) =>
  useQuery({ queryKey: audioKeys.builtin, queryFn: () => api<BuiltinVoice[]>(`${BASE}/voices/builtin`), enabled })

export const useSpeechModels = () =>
  useQuery({ queryKey: audioKeys.models, queryFn: () => api<SpeechModel[]>(`${BASE}/models`) })

export interface CreateVoiceRequest {
  name: string
  text: string
  language: string
  file: Blob
  fileName: string
}

export const useCreateVoice = () =>
  useAudioMutation((r: CreateVoiceRequest) => {
    const form = new FormData()
    form.append('name', r.name)
    form.append('text', r.text)
    form.append('language', r.language)
    form.append('consent', 'true')
    form.append('file', r.file, r.fileName)
    return apiForm<ReferenceVoice>(`${BASE}/voices`, form)
  }, audioKeys.voices)

export const useDeleteVoice = () =>
  useAudioMutation(
    (id: string) => api<void>(`${BASE}/voices/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    audioKeys.voices,
  )

export const voiceAudioUrl = (id: string) => `${BASE}/voices/${encodeURIComponent(id)}/audio`

export const useSpeech = () =>
  useMutation({ mutationFn: (r: SpeechRequest) => apiBlob('/v1/audio/speech', r) })
