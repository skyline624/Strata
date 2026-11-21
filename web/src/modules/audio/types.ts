/** Shapes of the audio endpoints (camelCase JSON, enums as strings). */

export type TranscriptionStatus = 'Queued' | 'Running' | 'Succeeded' | 'Failed' | 'Cancelled'

export interface TranscriptionSummary {
  id: string
  title: string
  status: TranscriptionStatus
  taskId: string
  language: string | null
  durationSeconds: number | null
  speakerCount: number
  createdAt: string
  error: string | null
}

export interface Turn {
  /** Diarization label such as SPEAKER_00, null when unknown. */
  speaker: string | null
  start: number
  end: number
  text: string
}

export interface Speaker {
  label: string
  personId: string | null
  /** Person name when recognised or assigned. */
  name: string | null
  /** Cosine score when recognised automatically. */
  score: number | null
  speechSeconds: number
  /** Has an embedding with enough speech to be learned. */
  canLearn: boolean
}

export interface Transcription extends TranscriptionSummary {
  speakers: Speaker[]
  turns: Turn[]
  mediaUrl: string
}

export interface Print {
  id: string
  modelId: string
  speechSeconds: number
  source: string
  consentAt: string
  createdAt: string
}

export interface Person {
  id: string
  name: string
  aliases: string[]
  prints: Print[]
  createdAt: string
}

export type SummaryStyle = 'structured' | 'narrative'
export type SummaryLanguage = 'fr' | 'en'

export interface Summary {
  id: string
  transcriptionId: string
  style: SummaryStyle
  model: string | null
  language: SummaryLanguage
  text: string
  createdAt: string
}

export interface ReferenceVoice {
  id: string
  name: string
  text: string
  language: string
  durationSeconds: number
  consentAt: string
  createdAt: string
}

export interface BuiltinVoice {
  id: string
  language: string
  model: string
  /** The voice's model can clone reference voices. */
  cloning: boolean
}

/** A speech model of GET /api/audio/models, with what it can do. */
export interface SpeechModel {
  id: string
  engineId: string
  sampleRate: number
  /** Clones a reference voice (an audio clip and its transcript). */
  cloning: boolean
  /** Has built-in voices (listed by /voices/builtin). Without them, only reference voices and the default voice. */
  builtinVoices: boolean
  /** Takes a voice description (VoiceDesign). */
  instructions: boolean
  /** Honors a speaking speed. */
  speed: boolean
}

export const EXPORT_FORMATS = ['json', 'text', 'srt', 'vtt', 'dialogue'] as const
export type ExportFormat = (typeof EXPORT_FORMATS)[number]

export interface AssignSpeakerRequest {
  personId?: string
  name?: string
  addPrint: boolean
  consent: boolean
}

export interface SpeechRequest {
  instructions?: string
  model: string
  input: string
  voice: string
  response_format: 'wav' | 'pcm'
  speed?: number
  language?: string
}
