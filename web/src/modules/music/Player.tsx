import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Icon } from '../../ui/Icon'
import { mediaUrl } from '../media/api'
import { clock } from '../media/util'
import m from './Music.module.css'
import { BARS, useSeen, useWaveform } from './waveform'

/** Only one player at a time: starting one stops the one that played. */
let playing: HTMLAudioElement | null = null

export interface Mark {
  seconds: number
  title: string
}

interface Props {
  mediaId: string
  /** Name read by assistive tech ("Midnight Chrome, take 2"). */
  label: string
  /** Length from the library, known before the file is read. */
  seconds: number | null
  big?: boolean
  /** Second look for the reference player (the original). */
  alt?: boolean
  /** Chapter marks drawn on the wave. */
  marks?: Mark[]
}

function Wave({ peaks }: { peaks: number[] | null }) {
  const w = 200 / BARS
  return (
    <svg viewBox="0 0 200 24" preserveAspectRatio="none" aria-hidden="true">
      {Array.from({ length: BARS }, (_, i) => {
        // Without a decoded wave the bars are a flat line: a progress bar, not an invented waveform.
        const h = peaks ? 3 + (peaks[i] ?? 0) * 19 : 4
        return <rect key={i} x={i * w + 0.25} y={12 - h / 2} width={w * 0.6} height={h} rx={0.9} />
      })}
    </svg>
  )
}

/** Compact audio player: play button, wave you can seek in (also with the arrow keys), time. */
export function Player({ mediaId, label, seconds, big = false, alt = false, marks }: Props) {
  const { t } = useTranslation()
  const audio = useRef<HTMLAudioElement>(null)
  const [on, setOn] = useState(false)
  const [time, setTime] = useState(0)
  const [length, setLength] = useState(seconds ?? 0)
  const [box, seen] = useSeen<HTMLDivElement>()
  const peaks = useWaveform(mediaId, seen, seconds)
  const dur = length || seconds || 0

  useEffect(() => {
    const el = audio.current
    return () => {
      el?.pause()
      if (playing === el) playing = null
    }
  }, [])

  const toggle = () => {
    const el = audio.current
    if (!el) return
    if (on) el.pause()
    else void el.play()?.catch(() => {
      setOn(false)
    })
  }
  const seek = (to: number) => {
    const el = audio.current
    const next = Math.max(0, Math.min(dur, to))
    if (el) el.currentTime = next
    setTime(next)
  }
  const onPointer = (e: PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    if (r.width > 0) seek(((e.clientX - r.left) / r.width) * dur)
  }
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const to: Record<string, number> = {
      ArrowRight: time + 5,
      ArrowUp: time + 5,
      ArrowLeft: time - 5,
      ArrowDown: time - 5,
      PageUp: time + 30,
      PageDown: time - 30,
      Home: 0,
      End: dur,
    }
    const next = to[e.key]
    if (next === undefined) return
    e.preventDefault()
    seek(next)
  }

  const pct = dur > 0 ? Math.min(1, time / dur) : 0
  return (
    <div ref={box} className={`${m.pl} ${big ? m.plBig : ''} ${time > 0 ? m.started : ''}`}>
      {/* oxlint-disable-next-line jsx-a11y/media-has-caption -- music files have no spoken text to caption */}
      <audio
        ref={audio}
        src={mediaUrl(mediaId)}
        preload="none"
        onPlay={() => {
          if (playing && playing !== audio.current) playing.pause()
          playing = audio.current
          setOn(true)
        }}
        onPause={() => {
          if (playing === audio.current) playing = null
          setOn(false)
        }}
        onEnded={() => {
          setOn(false)
        }}
        onTimeUpdate={(e) => {
          setTime(e.currentTarget.currentTime)
        }}
        onLoadedMetadata={(e) => {
          if (Number.isFinite(e.currentTarget.duration)) setLength(e.currentTarget.duration)
        }}
      />
      <button
        type="button"
        className={`${m.plbtn} ${alt ? m.plAlt : ''}`}
        aria-pressed={on}
        aria-label={t('music.player.play', { label })}
        onClick={toggle}
      >
        <Icon name={on ? 'pause' : 'play'} size={big ? 18 : 15} />
      </button>
      <div
        className={m.wv}
        role="slider"
        tabIndex={0}
        aria-label={t('music.player.position', { label })}
        aria-valuemin={0}
        aria-valuemax={Math.round(dur)}
        aria-valuenow={Math.round(time)}
        aria-valuetext={t('music.player.valueText', { time: clock(time), total: clock(dur) })}
        style={{ '--p': pct } as CSSProperties}
        onPointerDown={onPointer}
        onKeyDown={onKey}
      >
        <span className={m.wbg}>
          <Wave peaks={peaks} />
        </span>
        <span className={m.wfg}>
          <Wave peaks={peaks} />
        </span>
        {marks?.slice(1).map((mark) => (
          <i key={mark.seconds} className={m.tick} style={{ left: `${String(dur > 0 ? (mark.seconds / dur) * 100 : 0)}%` }} title={`${clock(mark.seconds)} ${mark.title}`} />
        ))}
      </div>
      <span className={m.tm}>
        {clock(time)}
        <span className={m.tot}> / {clock(dur)}</span>
      </span>
    </div>
  )
}
