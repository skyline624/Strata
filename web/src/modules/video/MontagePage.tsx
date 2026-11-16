import { Fragment, useEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { errorMessage } from '../../api/client'
import { useCancelTask } from '../../api/queries'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { TextField } from '../../ui/Fields'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { SkeletonRows } from '../../ui/Skeleton'
import { mediaUrl, mediaName } from '../media/api'
import { OptionCards } from '../media/kit'
import { MediaPicker } from '../media/MediaPicker'
import { MediaThumb } from '../media/MediaThumb'
import { useTaskRun } from '../media/run'
import { clock, eta, seconds } from '../media/util'
import shared from '../media/Studio.module.css'
import type { MontageBody, MontageItemBody, MontageProfile } from './api'
import { useStartMontage } from './api'
import { useVideoContext, type MontageClip } from './studio'
import { useVideoLibrary } from './useLibrary'
import s from './Montage.module.css'

/** Overlap of a fade, in seconds. */
const FADE = 0.5
/** Narrowest a clip is drawn, whatever its duration. */
const MIN_CLIP_PX = 64
/** Width of a joint switch between two clips (3.4rem). */
const JOINT_PX = 54
const STAGES = ['cut', 'encode', 'mix'] as const

/** A video that can go on the timeline: a finished sequence or an imported video. */
interface Plan {
  mediaId: string
  sequenceId?: string
  title: string
  duration: number
  origin: string
}

const BARS = Array.from({ length: 90 }, (_, k) => 18 + Math.abs(Math.sin(k * 0.7) * Math.cos(k * 0.23)) * 70)

type Drag = { kind: 'clip'; index: number } | { kind: 'plan'; plan: Plan }

/** Starts playback; `onFail` runs when the browser refuses (autoplay rules, unsupported media, jsdom). */
function play(el: HTMLVideoElement, onFail: () => void) {
  try {
    void Promise.resolve(el.play()).catch(onFail)
  } catch {
    onFail()
  }
}

const setTime = (el: HTMLVideoElement, time: number) => {
  try {
    el.currentTime = time
  } catch {
    /* not seekable yet */
  }
}

export function MontagePage() {
  const { t, i18n } = useTranslation()
  const lang = i18n.language
  const { montage, setMontage, renderRun, setRenderRun } = useVideoContext()
  const library = useVideoLibrary()
  const root = useRef<HTMLDivElement>(null)
  const laneRef = useRef<HTMLOListElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const drag = useRef<Drag | null>(null)
  const seekTo = useRef(0)
  const focusNext = useRef<string | null>(null)

  const [note, setNote] = useState('')
  const [pickMusic, setPickMusic] = useState(false)
  const [drop, setDrop] = useState<{ k: number; x: number } | null>(null)
  const [dragIndex, setDragIndex] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  /** Where the monitor is: a clip and a time in it (so the position survives reorders). */
  const [head, setHead] = useState<{ id: string; offset: number }>({ id: '', offset: 0 })
  const [broken, setBroken] = useState<string[]>([])

  const { clips, selected, pps } = montage

  const plans = useMemo(() => {
    const out: Plan[] = []
    for (const item of library.items) {
      if (item.type === 'sequence' && item.sequence.state === 'Succeeded' && item.media) {
        out.push({
          mediaId: item.media.id,
          sequenceId: item.sequence.id,
          title: item.sequence.params.prompt?.trim().slice(0, 60) || mediaName(item.media),
          duration: item.media.durationSeconds ?? 0,
          origin: item.sequence.modelId,
        })
      } else if (item.type === 'import' && item.media.kind === 'video') {
        out.push({ mediaId: item.media.id, title: mediaName(item.media), duration: item.media.durationSeconds ?? 0, origin: t('montage.bin.import') })
      }
    }
    return out
  }, [library.items, t])
  const byMedia = useMemo(() => new Map(plans.map((p) => [p.mediaId, p])), [plans])
  const unknown = library.isPending || library.error !== null
  const planOf = (c: MontageClip) => byMedia.get(c.mediaId)
  const durationOf = (c: MontageClip) => planOf(c)?.duration ?? 0

  // Start of each clip: a fade pulls the clip in under the end of the previous one.
  const lay = useMemo(() => {
    const out: { clip: MontageClip; start: number; end: number }[] = []
    for (const [k, c] of clips.entries()) {
      const prev = out[k - 1]?.end ?? 0
      const start = Math.max(0, k > 0 && c.transition === 'fade' ? prev - FADE : prev)
      out.push({ clip: c, start, end: start + (byMedia.get(c.mediaId)?.duration ?? 0) })
    }
    return out
  }, [clips, byMedia])
  const total = lay.at(-1)?.end ?? 0
  const fades = clips.filter((c, k) => k > 0 && c.transition === 'fade').length
  const missing = !unknown && clips.some((c) => !byMedia.has(c.mediaId))
  const laneWidth = clips.reduce((a, c) => a + Math.max(MIN_CLIP_PX, durationOf(c) * pps), 0) + Math.max(0, clips.length - 1) * JOINT_PX
  const selIndex = clips.findIndex((c) => c.mediaId === selected)

  const say = (text: string) => {
    setNote(text)
  }
  useEffect(() => {
    if (!note) return
    const id = setTimeout(() => {
      setNote('')
    }, 8000)
    return () => {
      clearTimeout(id)
    }
  }, [note])
  // Moves the focus once the new DOM is there (keyboard users keep their place).
  useEffect(() => {
    const key = focusNext.current
    if (!key) return
    focusNext.current = null
    root.current?.querySelector<HTMLElement>(`[data-fk="${key}"]`)?.focus()
  })

  // ---- monitor ----
  const headIndex = Math.max(0, clips.findIndex((c) => c.mediaId === head.id))
  const headClip = clips[headIndex]
  const headPlan = headClip && planOf(headClip)
  const headOffset = headClip?.mediaId === head.id ? head.offset : 0
  const pos = Math.min(total, (lay[headIndex]?.start ?? 0) + headOffset)
  const headId = headClip?.mediaId ?? ''
  const playable = !!headPlan && !broken.includes(headId)

  const jump = (k: number, offset: number) => {
    const target = clips[k]
    if (!target) return
    seekTo.current = offset
    setHead({ id: target.mediaId, offset })
    if (k === headIndex && videoRef.current) setTime(videoRef.current, offset)
    if (!byMedia.has(target.mediaId)) setPlaying(false)
  }
  useEffect(() => {
    const el = videoRef.current
    if (!el) return
    if (playing) play(el, () => {
      setPlaying(false)
    })
    else if (!el.paused) el.pause()
  }, [playing, headId])
  const scrub = (value: number) => {
    const k = lay.findIndex((x, i) => value < x.end || i === lay.length - 1)
    if (k >= 0) jump(k, Math.max(0, value - (lay[k]?.start ?? 0)))
  }
  const ended = () => {
    if (headIndex + 1 < clips.length) jump(headIndex + 1, 0)
    else {
      setPlaying(false)
      setHead({ id: headId, offset: durationOf(headClip ?? { mediaId: '', transition: 'cut' }) })
    }
  }

  // ---- editing ----
  const edit = (change: (clips: MontageClip[]) => MontageClip[], selectId?: string) => {
    setMontage((m) => ({ ...m, clips: change(m.clips), selected: selectId ?? m.selected }))
  }
  const add = (plan: Plan, at?: number) => {
    if (clips.some((c) => c.mediaId === plan.mediaId)) {
      say(t('montage.say.duplicate'))
      return
    }
    const index = at ?? clips.length
    const clip: MontageClip = { mediaId: plan.mediaId, transition: 'cut', ...(plan.sequenceId ? { sequenceId: plan.sequenceId } : {}) }
    edit((cs) => cs.toSpliced(index, 0, clip), plan.mediaId)
    say(at === undefined ? t('montage.say.added', { title: plan.title }) : t('montage.say.addedAt', { n: index + 1 }))
  }
  const addAll = () => {
    const fresh = plans.filter((p) => !clips.some((c) => c.mediaId === p.mediaId))
    if (fresh.length === 0) return
    edit(
      (cs) => [...cs, ...fresh.map((p): MontageClip => ({ mediaId: p.mediaId, transition: 'cut', ...(p.sequenceId ? { sequenceId: p.sequenceId } : {}) }))],
      fresh[0]?.mediaId,
    )
  }
  const move = (from: number, to: number) => {
    const moved = clips[from]
    if (!moved || to < 0 || to >= clips.length || to === from) return
    edit((cs) => cs.toSpliced(from, 1).toSpliced(to, 0, moved), moved.mediaId)
    say(t('montage.say.moved', { n: to + 1 }))
  }
  const nudge = (dir: -1 | 1) => {
    const to = selIndex + dir
    move(selIndex, to)
    focusNext.current = to === 0 || to === clips.length - 1 ? `clip-${String(to)}` : `cb-${dir < 0 ? 'back' : 'forward'}`
  }
  const remove = () => {
    if (selIndex < 0) return
    const next = clips.filter((_, k) => k !== selIndex)
    const keep = next[Math.min(selIndex, next.length - 1)]
    setMontage((m) => ({ ...m, clips: next, selected: keep?.mediaId }))
    focusNext.current = keep ? `clip-${String(Math.min(selIndex, next.length - 1))}` : null
    say(t('montage.say.removed'))
  }
  const clear = () => {
    setMontage((m) => ({ ...m, clips: [], selected: undefined }))
    setHead({ id: '', offset: 0 })
    setPlaying(false)
    say(t('montage.say.cleared'))
  }
  const toggle = (k: number) => {
    const clip = clips[k]
    if (!clip) return
    const next = clip.transition === 'fade' ? 'cut' : 'fade'
    edit((cs) => cs.map((c, i) => (i === k ? { ...c, transition: next } : c)))
    say(t('montage.say.transition', { from: k, to: k + 1, state: t(`montage.joint.${next}Lower`) }))
  }

  // ---- drag and drop ----
  const dropAt = (e: DragEvent): { k: number; x: number } => {
    const nodes = [...(laneRef.current?.querySelectorAll<HTMLElement>('[data-clip]') ?? [])]
    let k = nodes.findIndex((n) => {
      const r = n.getBoundingClientRect()
      return e.clientX < r.left + r.width / 2
    })
    if (k < 0) k = nodes.length
    const ref = nodes[Math.min(k, nodes.length - 1)]
    const lane = laneRef.current?.getBoundingClientRect()
    if (!ref || !lane) return { k, x: 0 }
    const r = ref.getBoundingClientRect()
    const x = k < nodes.length ? r.left - lane.left - (k > 0 ? JOINT_PX / 2 : 0) : r.right - lane.left + JOINT_PX / 2
    return { k, x: Math.max(2, x) }
  }
  const endDrag = () => {
    drag.current = null
    setDrop(null)
    setDragIndex(null)
  }

  // ---- render ----
  const profile = montage.profile
  const p1080 = profile === '1080p'
  const estimate = Math.round(total * (p1080 ? 1.6 : 0.9) + 4)
  const run = useTaskRun(renderRun?.taskId ?? null, STAGES, estimate)
  const start = useStartMontage()
  const cancel = useCancelTask()
  const busy = start.isPending || (renderRun !== null && run.active)

  const launch = () => {
    const items: MontageItemBody[] = clips.map((c, k) => {
      const fade = k > 0 && c.transition === 'fade'
      return {
        ...(c.sequenceId ? { sequenceId: c.sequenceId } : { mediaId: c.mediaId }),
        transition: fade ? 'fade' : 'cut',
        transitionSeconds: fade ? FADE : 0,
      }
    })
    const body: MontageBody = {
      name: montage.name.trim() || t('montage.untitled'),
      items,
      profile,
      ...(montage.music ? { musicMediaId: montage.music.mediaId } : {}),
    }
    start.mutate(body, {
      onSuccess: (m) => {
        setRenderRun({ id: m.id, taskId: m.taskId })
        say(t('montage.say.started'))
      },
    })
  }

  const hint = clips.length === 0
    ? t('montage.render.hintEmpty')
    : unknown
      ? t('montage.render.hintLoading')
      : missing
        ? t('montage.render.hintMissing')
        : busy
          ? t('montage.render.hintRunning')
          : montage.music
            ? t('montage.render.hintMusic', { name: montage.music.name })
            : t('montage.render.hintNoMusic')
  const mb = Math.round(total * (p1080 ? 3.6 : 1.7))

  return (
    <div ref={root}>
      <div className={s.bar}>
        <div>
          <TextField
            label={t('montage.nameLabel')}
            value={montage.name}
            maxLength={120}
            onChange={(e) => {
              const name = e.target.value
              setMontage((m) => ({ ...m, name }))
            }}
          />
        </div>
        <div className={s.tot}>
          <b>{seconds(total, lang)}</b>
          <span>{clips.length ? t('montage.summary.text', { count: clips.length, fades, saved: seconds(fades * FADE, lang) }) : t('montage.summary.none')}</span>
        </div>
      </div>

      <div className={s.top}>
        <section className={`${shared.card} ${s.monitor}`} aria-label={t('montage.monitor.label')}>
          <div className={s.scr}>
            {!headClip ? (
              <div className={s.emptyMon}>{t('montage.monitor.empty')}</div>
            ) : !headPlan ? (
              <div className={s.emptyMon}>{t('montage.monitor.missing')}</div>
            ) : (
              <>
                {/* oxlint-disable-next-line jsx-a11y/media-has-caption -- clips have no text track; this is an editing preview */}
                <video
                  key={headId}
                  ref={videoRef}
                  src={mediaUrl(headId)}
                  poster={`${mediaUrl(headId)}/thumbnail`}
                  preload="metadata"
                  playsInline
                  onLoadedMetadata={(e) => {
                    if (seekTo.current > 0) setTime(e.currentTarget, seekTo.current)
                  }}
                  onTimeUpdate={(e) => {
                    if (playing) setHead({ id: headId, offset: e.currentTarget.currentTime })
                  }}
                  onEnded={ended}
                  onError={() => {
                    setBroken((b) => [...b, headId])
                    setPlaying(false)
                  }}
                />
                {!playable && (
                  <div className={s.fallback}>
                    <MediaThumb mediaId={headId} seed={headId} />
                  </div>
                )}
                <span className={`${shared.pill} ${s.tc}`}>{t('montage.monitor.tc', { n: headIndex + 1, title: headPlan.title })}</span>
              </>
            )}
          </div>
          <div className={s.ctl}>
            <button
              type="button"
              disabled={!playable}
              aria-label={playing ? t('montage.monitor.pause') : t('montage.monitor.play')}
              onClick={() => {
                if (!playing && headIndex === clips.length - 1 && pos >= total - 0.05) jump(0, 0)
                setPlaying(!playing)
              }}
            >
              <Icon name={playing ? 'pause' : 'play'} size={18} />
            </button>
            <label className="sr-only" htmlFor="montage-scrub">
              {t('montage.monitor.position')}
            </label>
            <input
              id="montage-scrub"
              type="range"
              min={0}
              max={Math.max(0.1, total)}
              step={0.1}
              value={pos}
              disabled={total === 0}
              onChange={(e) => {
                scrub(Number(e.target.value))
              }}
            />
            <span className={s.time}>
              {clock(pos)} / {clock(total)}
            </span>
          </div>
          <p className={`${shared.hint} ${s.monHint}`}>{!playable && headPlan ? t('montage.monitor.unavailable') : t('montage.monitor.fadeHint')}</p>
        </section>

        <section className={`${shared.card} ${s.bin}`} aria-labelledby="montage-bin">
          <div className={s.binHead}>
            <h2 id="montage-bin">{t('montage.bin.title')}</h2>
            <p className={shared.hint}>{t('montage.bin.hint')}</p>
          </div>
          {library.isPending ? (
            <div className={s.binPad}>
              <SkeletonRows count={3} label={t('montage.bin.loading')} />
            </div>
          ) : library.error ? (
            <div className={s.binPad}>
              <Notice tone="danger" alert>
                {errorMessage(library.error, t('common.brainUnreachableHelp'))}
              </Notice>
            </div>
          ) : plans.length === 0 ? (
            <EmptyState
              icon="film"
              title={t('montage.bin.empty')}
              action={
                <Link to="/video/create">
                  {t('montage.bin.create')}
                </Link>
              }
            >
              {t('montage.bin.emptyHelp')}
            </EmptyState>
          ) : (
            <ul className={s.binList}>
              {plans.map((p) => {
                const used = clips.some((c) => c.mediaId === p.mediaId)
                return (
                  // oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- drag source; the Add button is the keyboard path
                  <li
                    key={p.mediaId}
                    className={`${s.binItem} ${used ? s.used : ''}`}
                    draggable
                    onDragStart={(e) => {
                      drag.current = { kind: 'plan', plan: p }
                      e.dataTransfer.effectAllowed = 'copy'
                      e.dataTransfer.setData('text/plain', p.mediaId)
                    }}
                    onDragEnd={endDrag}
                  >
                    <span className={s.mini}>
                      <MediaThumb mediaId={p.mediaId} seed={p.mediaId} />
                    </span>
                    <span>
                      <b>{p.title}</b>
                      <small>
                        {seconds(p.duration, lang)} · {p.origin}
                        {used ? ` · ${t('montage.bin.used')}` : ''}
                      </small>
                    </span>
                    <Button
                      size="sm"
                      icon="plus"
                      aria-label={t('montage.bin.addAria', { title: p.title.slice(0, 40) })}
                      onClick={() => {
                        add(p)
                      }}
                    >
                      {t('montage.bin.add')}
                    </Button>
                  </li>
                )
              })}
            </ul>
          )}
        </section>
      </div>

      <section className={`${shared.card} ${s.timeline}`} aria-labelledby="montage-tl">
        <div className={s.tlHead}>
          <h2 id="montage-tl">{t('montage.timeline.title')}</h2>
          <span className={shared.hint}>{t('montage.timeline.hint')}</span>
          <label className={s.zoom}>
            {t('montage.timeline.zoom')}
            <input
              type="range"
              min={12}
              max={56}
              step={2}
              value={pps}
              onChange={(e) => {
                const value = Number(e.target.value)
                setMontage((m) => ({ ...m, pps: value }))
              }}
            />
          </label>
          <Button variant="ghost" size="sm" icon="trash" disabled={clips.length === 0} onClick={clear}>
            {t('montage.timeline.clear')}
          </Button>
        </div>
        <p className={`${shared.hint} ${s.status}`} role="status">
          {note}
        </p>
        <div className={s.scroll}>
          <div className={s.laneTitle}>
            <Icon name="film" size={14} />
            {t('montage.timeline.video')}
          </div>
          {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- drop target; the clip bar is the keyboard path */}
          <ol
            ref={laneRef}
            className={`${s.lane} ${drop ? s.over : ''}`}
            aria-label={t('montage.timeline.lane')}
            onDragOver={(e) => {
              if (!drag.current) return
              e.preventDefault()
              e.dataTransfer.dropEffect = drag.current.kind === 'plan' ? 'copy' : 'move'
              setDrop(dropAt(e))
            }}
            onDragLeave={(e) => {
              if (!(e.relatedTarget instanceof Node) || !e.currentTarget.contains(e.relatedTarget)) setDrop(null)
            }}
            onDrop={(e) => {
              const d = drag.current
              if (!d) return
              e.preventDefault()
              let { k } = dropAt(e)
              if (d.kind === 'clip') {
                if (k > d.index) k--
                move(d.index, k)
              } else add(d.plan, k)
              endDrag()
            }}
          >
            {clips.length === 0 && (
              <li className={s.laneEmpty}>
                <span className={s.ico}>
                  <Icon name="film" />
                </span>
                <strong>{t('montage.timeline.emptyTitle')}</strong>
                <span>{t('montage.timeline.emptyHelp')}</span>
                <Button size="sm" icon="plus" disabled={plans.length === 0} onClick={addAll}>
                  {t('montage.timeline.addAll')}
                </Button>
              </li>
            )}
            {clips.map((c, k) => {
              const plan = planOf(c)
              const at = lay[k]?.start ?? 0
              const width = Math.max(MIN_CLIP_PX, (plan?.duration ?? 3) * pps)
              const fade = c.transition === 'fade'
              return (
                <Fragment key={c.mediaId}>
                  {k > 0 && (
                    <li className={s.joint} role="presentation">
                      <button
                        type="button"
                        role="switch"
                        aria-checked={fade}
                        data-fk={`joint-${String(k)}`}
                        aria-label={t('montage.joint.label', { from: k, to: k + 1, state: t(`montage.joint.${fade ? 'fade' : 'cut'}Lower`) })}
                        onClick={() => {
                          toggle(k)
                        }}
                      >
                        <Icon name={fade ? 'fade' : 'scissors'} size={16} />
                        <span>{fade ? t('montage.joint.fade') : t('montage.joint.cut')}</span>
                      </button>
                    </li>
                  )}
                  <li className={s.laneItem}>
                    {plan ? (
                      <button
                        type="button"
                        className={`${s.clip} ${selected === c.mediaId ? s.sel : ''} ${dragIndex === k ? s.dragging : ''} ${k === headIndex && (playing || headOffset > 0) ? s.live : ''}`}
                        style={{ width }}
                        draggable
                        data-clip={k}
                        data-fk={`clip-${String(k)}`}
                        aria-pressed={selected === c.mediaId}
                        aria-label={t('montage.timeline.clip', { n: k + 1, title: plan.title, duration: seconds(plan.duration, lang), start: clock(at) })}
                        onClick={() => {
                          setMontage((m) => ({ ...m, selected: c.mediaId }))
                          jump(k, 0)
                        }}
                        onDragStart={(e) => {
                          drag.current = { kind: 'clip', index: k }
                          e.dataTransfer.effectAllowed = 'move'
                          e.dataTransfer.setData('text/plain', c.mediaId)
                          setDragIndex(k)
                        }}
                        onDragEnd={endDrag}
                      >
                        <MediaThumb mediaId={c.mediaId} seed={c.mediaId} ratio="auto" />
                        <span className={s.grip}>
                          <Icon name="grip" size={14} />
                        </span>
                        <span className={s.cap}>
                          <b>{plan.title}</b>
                          <span>
                            {clock(at)} · {seconds(plan.duration, lang)}
                          </span>
                        </span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        className={`${s.clip} ${unknown ? '' : s.missing} ${selected === c.mediaId ? s.sel : ''}`}
                        style={{ width }}
                        data-clip={k}
                        data-fk={`clip-${String(k)}`}
                        aria-pressed={selected === c.mediaId}
                        aria-label={unknown ? t('montage.timeline.loadingAria', { n: k + 1 }) : t('montage.timeline.missingAria', { n: k + 1 })}
                        onClick={() => {
                          setMontage((m) => ({ ...m, selected: c.mediaId }))
                          jump(k, 0)
                        }}
                      >
                        <span className={s.cap}>
                          <b>{unknown ? '…' : t('montage.timeline.missingTitle')}</b>
                        </span>
                      </button>
                    )}
                  </li>
                </Fragment>
              )
            })}
            {drop && <li className={s.dropline} style={{ left: drop.x }} aria-hidden="true" />}
          </ol>

          <div className={s.laneTitle}>
            <Icon name="music" size={14} />
            {t('montage.timeline.music')}
          </div>
          {montage.music ? (
            <>
              <div className={s.music} style={{ width: Math.max(120, laneWidth * Math.min(1, montage.music.durationSeconds / (total || 1))) }}>
                <svg viewBox="0 0 900 100" preserveAspectRatio="none" aria-hidden="true">
                  {BARS.map((h, k) => (
                    <rect key={k} x={k * 10 + 2} y={50 - h / 2} width={6} height={h} rx={3} fill="currentColor" opacity={0.55} />
                  ))}
                </svg>
                <span className={s.lab}>
                  <Icon name="music" size={12} />
                  {montage.music.name} · {clock(montage.music.durationSeconds)}
                </span>
              </div>
              <div className={`${shared.row} ${s.musicRow}`}>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    setPickMusic(true)
                  }}
                >
                  {t('montage.music.change')}
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  icon="x"
                  onClick={() => {
                    setMontage((m) => ({ ...m, music: undefined }))
                    focusNext.current = 'music-add'
                    say(t('montage.say.musicRemoved'))
                  }}
                >
                  {t('montage.music.remove')}
                </Button>
                {montage.music.durationSeconds < total && <span className={shared.hint}>{t('montage.music.shorter')}</span>}
              </div>
            </>
          ) : (
            <button
              type="button"
              className={s.musicAdd}
              data-fk="music-add"
              onClick={() => {
                setPickMusic(true)
              }}
            >
              <Icon name="music" />
              {t('montage.music.add')}
            </button>
          )}
        </div>

        <div className={s.clipbar}>
          {clips.length === 0 ? (
            <span className={shared.muted}>{t('montage.clipbar.none')}</span>
          ) : selIndex < 0 || !clips[selIndex] || !planOf(clips[selIndex]) ? (
            <span className={shared.muted}>{t('montage.clipbar.select')}</span>
          ) : (
            <>
              <div className={s.who}>
                <span className={shared.hint}>{t('montage.clipbar.position', { n: selIndex + 1, total: clips.length })}</span>
                <b>{planOf(clips[selIndex])?.title}</b>
              </div>
              <Button size="sm" icon="left" data-fk="cb-back" disabled={selIndex === 0} onClick={() => { nudge(-1) }}>
                {t('montage.clipbar.back')}
              </Button>
              <Button size="sm" icon="right" data-fk="cb-forward" disabled={selIndex === clips.length - 1} onClick={() => { nudge(1) }}>
                {t('montage.clipbar.forward')}
              </Button>
              <Button variant="danger" size="sm" icon="trash" onClick={remove}>
                {t('montage.clipbar.remove')}
              </Button>
            </>
          )}
        </div>
      </section>

      <section className={`${shared.card} ${s.render}`} aria-labelledby="montage-render">
        <div className={s.renderMain}>
          <h2 id="montage-render">{t('montage.render.title')}</h2>
          <OptionCards<MontageProfile>
            name="montage-profile"
            label={t('montage.render.profile')}
            value={profile}
            options={[
              { value: '720p', title: '720p', description: t('montage.render.p720') },
              { value: '1080p', title: '1080p', description: t('montage.render.p1080') },
            ]}
            onChange={(p) => {
              setMontage((m) => ({ ...m, profile: p }))
            }}
          />
          <p className={shared.hint}>
            {clips.length
              ? `${t('montage.render.info', { duration: seconds(total, lang), mb, sec: estimate })}${montage.music ? ` ${t('montage.render.infoMusic')}` : ''}`
              : t('montage.render.infoEmpty')}
          </p>
          {start.isError && (
            <Notice tone="danger" alert>
              {errorMessage(start.error, t('montage.render.startFailed'))}
            </Notice>
          )}
          {renderRun && (
            <div>
              {run.state === 'Succeeded' ? (
                <Notice tone="ok" title={t('montage.render.done')}>
                  {t('montage.render.doneText')}
                  <div className={s.runLine}>
                    <Link to={`/video/library?sel=${encodeURIComponent(renderRun.id)}`}>
                      {t('montage.render.see')}
                    </Link>
                    <Button variant="ghost" size="sm" onClick={() => { setRenderRun(null) }}>
                      {t('montage.render.dismiss')}
                    </Button>
                  </div>
                </Notice>
              ) : run.state === 'Failed' ? (
                <Notice tone="danger" alert title={t('montage.render.failed')}>
                  {run.task?.error ?? t('montage.render.failedUnknown')}
                  <div className={s.runLine}>
                    <Button variant="ghost" size="sm" onClick={() => { setRenderRun(null) }}>
                      {t('montage.render.dismiss')}
                    </Button>
                  </div>
                </Notice>
              ) : run.state === 'Cancelled' ? (
                <Notice tone="info" title={t('montage.render.cancelled')}>
                  {t('montage.render.cancelledText')}
                  <div className={s.runLine}>
                    <Button variant="ghost" size="sm" onClick={() => { setRenderRun(null) }}>
                      {t('montage.render.dismiss')}
                    </Button>
                  </div>
                </Notice>
              ) : (
                <Notice tone="info" title={t(run.state === 'Queued' ? 'montage.render.queued' : 'montage.render.running', { profile })}>
                  {t(`montage.render.stage.${STAGES[run.stage] ?? 'cut'}`)}
                  <Progress value={run.pct} max={100} label={t('montage.render.progress')} valueText={`${String(Math.floor(run.pct))} %`} />
                  <div className={s.runLine}>
                    {run.pct > 0 && <span className={shared.hint}>{t('montage.render.eta', { eta: eta(run.etaSeconds) })}</span>}
                    <Button
                      variant="danger"
                      size="sm"
                      loading={cancel.isPending}
                      onClick={() => {
                        cancel.mutate(renderRun.taskId)
                      }}
                    >
                      {t('montage.render.cancel')}
                    </Button>
                  </div>
                </Notice>
              )}
            </div>
          )}
        </div>
        <div className={s.cta}>
          <Button variant="primary" size="lg" icon="film" disabled={clips.length === 0 || unknown || missing || busy} loading={start.isPending} onClick={launch}>
            {t('montage.render.go')}
          </Button>
          <p className={shared.hint}>{hint}</p>
        </div>
      </section>

      <MediaPicker
        open={pickMusic}
        kind="audio"
        title={t('montage.music.pickTitle')}
        description={t('montage.music.pickHelp')}
        onClose={() => {
          setPickMusic(false)
        }}
        onPick={(m) => {
          const name = mediaName(m)
          setMontage((mt) => ({ ...mt, music: { mediaId: m.id, name, durationSeconds: m.durationSeconds ?? 0 } }))
          setPickMusic(false)
          say(t('montage.say.musicAdded', { name }))
        }}
      />
    </div>
  )
}
