import type { Tone } from '../../ui/Badge'
import type { Speaker, TranscriptionStatus } from './types'

export const STATUS_TONES: Record<TranscriptionStatus, Tone> = {
  Queued: 'neutral',
  Running: 'accent',
  Succeeded: 'ok',
  Failed: 'danger',
  Cancelled: 'warn',
}

/** Name shown for a diarization label: the person when known. */
export const speakerName = (speakers: Speaker[], label: string): string =>
  speakers.find((x) => x.label === label)?.name ?? label

/** 75.4 -> "1:15" */
export function formatClock(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds))
  return `${String(Math.floor(total / 60))}:${String(total % 60).padStart(2, '0')}`
}

export const isActive = (status: TranscriptionStatus): boolean => status === 'Queued' || status === 'Running'

/** Hues spread over the wheel; speakers are also told apart by their label. */
const HUES = [275, 25, 155, 70, 205, 330, 110, 0]
export const speakerHue = (index: number): number => HUES[index % HUES.length] ?? 275

/** Largest absolute sample of each of `buckets` equal slices, normalised to 0..1. */
export function computePeaks(data: Float32Array, buckets: number): number[] {
  const size = Math.max(1, Math.floor(data.length / buckets))
  const peaks: number[] = []
  for (let b = 0; b < buckets; b++) {
    let max = 0
    const end = Math.min(data.length, (b + 1) * size)
    for (let i = b * size; i < end; i++) max = Math.max(max, Math.abs(data[i] ?? 0))
    peaks.push(max)
  }
  const top = Math.max(...peaks, 0)
  return top > 0 ? peaks.map((p) => p / top) : peaks
}
