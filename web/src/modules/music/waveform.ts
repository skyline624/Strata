import { useEffect, useRef, useState } from 'react'
import { mediaUrl } from '../media/api'

/** Bars of the drawn wave. */
export const BARS = 76
/** Past this length decoding costs too much memory (1 h of stereo is over 1 GB of samples): the bar stays a plain progress line. */
const MAX_DECODE_SECONDS = 900

const cache = new Map<string, number[]>()
const failed = new Set<string>()

// Decoding a whole file is heavy: two at a time, the others wait their turn.
let running = 0
const waiting: (() => void)[] = []
const turn = () =>
  new Promise<void>((resolve) => {
    const go = () => {
      running++
      resolve()
    }
    if (running < 2) go()
    else waiting.push(go)
  })
const release = () => {
  running--
  waiting.shift()?.()
}

/** Peak of each of `bars` slices of the first channel, 0..1. */
export function peaksOf(data: Float32Array, bars: number): number[] {
  const size = Math.max(1, Math.floor(data.length / bars))
  const out: number[] = []
  for (let b = 0; b < bars; b++) {
    let max = 0
    const end = Math.min(data.length, (b + 1) * size)
    for (let i = b * size; i < end; i += 4) max = Math.max(max, Math.abs(data[i] ?? 0))
    out.push(max)
  }
  const top = Math.max(...out, 1e-6)
  return out.map((p) => p / top)
}

async function decode(mediaId: string, signal: AbortSignal): Promise<number[]> {
  const res = await fetch(mediaUrl(mediaId), { credentials: 'same-origin', signal })
  if (!res.ok) throw new Error(String(res.status))
  const ctx = new AudioContext()
  try {
    const audio = await ctx.decodeAudioData(await res.arrayBuffer())
    return peaksOf(audio.getChannelData(0), BARS)
  } finally {
    void ctx.close()
  }
}

/**
 * The wave of a library file, decoded with Web Audio once the player is on screen (`enabled`).
 * Null while it is not known (no Web Audio, file too long, decoding failed): the player then draws a plain line.
 */
export function useWaveform(mediaId: string, enabled: boolean, seconds: number | null): number[] | null {
  const [fetched, setFetched] = useState<{ id: string; peaks: number[] } | null>(null)
  const peaks = cache.get(mediaId) ?? (fetched?.id === mediaId ? fetched.peaks : null)
  const supported = typeof AudioContext !== 'undefined' && (seconds === null || seconds <= MAX_DECODE_SECONDS)
  const wanted = enabled && supported && !failed.has(mediaId) && !cache.has(mediaId)

  useEffect(() => {
    if (!wanted) return
    const abort = new AbortController()
    void (async () => {
      await turn()
      try {
        if (abort.signal.aborted) return
        const p = await decode(mediaId, abort.signal)
        cache.set(mediaId, p)
        if (!abort.signal.aborted) setFetched({ id: mediaId, peaks: p })
      } catch {
        if (!abort.signal.aborted) failed.add(mediaId)
      } finally {
        release()
      }
    })()
    return () => {
      abort.abort()
    }
  }, [mediaId, wanted])

  return peaks
}

/** True once the element has been on screen (or at once where IntersectionObserver is missing). */
export function useSeen<T extends Element>() {
  const ref = useRef<T>(null)
  const [seen, setSeen] = useState(typeof IntersectionObserver === 'undefined')
  useEffect(() => {
    const el = ref.current
    if (seen || !el) return
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        setSeen(true)
        io.disconnect()
      }
    })
    io.observe(el)
    return () => {
      io.disconnect()
    }
  }, [seen])
  return [ref, seen] as const
}
