import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { useTranslation } from 'react-i18next'
import type { Speaker, Turn } from './types'
import { computePeaks, formatClock, speakerHue, speakerName } from './util'
import s from './Audio.module.css'

interface Props {
  mediaUrl: string
  duration: number
  turns: Turn[]
  speakers: Speaker[]
  currentTime: number
  onSeek: (seconds: number) => void
}

const BUCKETS = 800
const HEIGHT = 64

/**
 * Waveform drawn from the decoded media, with one clickable band per turn under it.
 * The bands carry the speaker name as text, so colour is never the only signal. Without Web Audio
 * (old browsers, jsdom) the bands still work and a note replaces the waveform.
 */
export function Waveform({ mediaUrl, duration, turns, speakers, currentTime, onSeek }: Props) {
  const { t } = useTranslation()
  const canvas = useRef<HTMLCanvasElement>(null)
  const supported = typeof AudioContext !== 'undefined'
  const [peaks, setPeaks] = useState<number[] | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!supported) return
    const abort = new AbortController()
    void (async () => {
      try {
        const res = await fetch(mediaUrl, { credentials: 'same-origin', signal: abort.signal })
        if (!res.ok) throw new Error(String(res.status))
        const ctx = new AudioContext()
        try {
          const audio = await ctx.decodeAudioData(await res.arrayBuffer())
          setPeaks(computePeaks(audio.getChannelData(0), BUCKETS))
        } finally {
          void ctx.close()
        }
      } catch {
        if (!abort.signal.aborted) setFailed(true)
      }
    })()
    return () => {
      abort.abort()
    }
  }, [mediaUrl, supported])

  useEffect(() => {
    const el = canvas.current
    const g = el?.getContext('2d')
    if (!el || !g || !peaks) return
    g.clearRect(0, 0, BUCKETS, HEIGHT)
    g.fillStyle = getComputedStyle(el).color
    peaks.forEach((p, i) => {
      const h = Math.max(1, p * HEIGHT)
      g.fillRect(i, (HEIGHT - h) / 2, 1, h)
    })
  }, [peaks])

  const pct = (seconds: number) => `${String(duration > 0 ? Math.min(100, (seconds / duration) * 100) : 0)}%`

  return (
    <div className={s.timeline}>
      {peaks ? (
        <canvas ref={canvas} className={s.canvas} width={BUCKETS} height={HEIGHT} aria-hidden="true" />
      ) : (
        <p className={`${s.wavePlaceholder} ${s.muted}`}>
          {failed ? t('audio.waveform.failed') : supported ? t('common.loading') : t('audio.waveform.unavailable')}
        </p>
      )}
      <div className={s.bands} role="group" aria-label={t('audio.waveform.label')}>
        {turns.map((turn, i) => {
          const label = turn.speaker === null ? null : turn.speaker
          const name = label === null ? t('audio.waveform.unknownSpeaker') : speakerName(speakers, label)
          const index = speakers.findIndex((x) => x.label === label)
          const style = {
            left: pct(turn.start),
            width: `${String(duration > 0 ? Math.max(0.2, ((turn.end - turn.start) / duration) * 100) : 0)}%`,
            '--hue': index < 0 ? undefined : speakerHue(index),
          } as CSSProperties
          return (
            <button
              key={i}
              type="button"
              className={`${s.band} ${index < 0 ? s.bandUnknown : ''}`}
              style={style}
              title={`${name} ${formatClock(turn.start)}`}
              aria-label={t('audio.waveform.bandAria', {
                name,
                start: formatClock(turn.start),
                end: formatClock(turn.end),
              })}
              onClick={() => {
                onSeek(turn.start)
              }}
            >
              {name}
            </button>
          )
        })}
      </div>
      <div className={s.playhead} style={{ left: pct(currentTime) }} aria-hidden="true" />
    </div>
  )
}
