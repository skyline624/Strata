import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useCancelTask } from '../../api/queries'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Dialog } from '../../ui/Dialog'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { useToast } from '../../ui/Toast'
import { RunCard, RunSteps, type RunPhase } from '../media/RunCard'
import type { RunView } from '../media/run'
import { clock, eta } from '../media/util'
import s from '../media/Studio.module.css'
import { Cover } from './Cover'
import { LinkButton } from './LinkButton'
import { failureKind, presetOf, songTitle } from './lyrics'
import { Player } from './Player'
import { SongActions, type SongHandlers } from './SongActions'
import { SONG_STAGES, useSong, type ScoreBody, type ScoreResult, type SongBody } from './songs-api'
import { useCopy } from './useCopy'
import c from './Songs.module.css'
import m from './Music.module.css'

/** The generation the page follows: persisted so the card survives a reload. */
export interface RunRef {
  kind: 'song' | 'score'
  taskId: string
  songId: string | null
  /** What was sent, to run it again. */
  body: SongBody | ScoreBody
  /** Estimate made at launch, in seconds. */
  estimate: number
  /** The score was given: the first phase is already done. */
  abcGiven: boolean
}

interface Props {
  run: RunRef
  view: RunView
  handlers: SongHandlers
  retrying: boolean
  onClose: () => void
  onRetry: () => void
  onRetryDraft: () => void
  onFixLyrics: () => void
  /** The score alone is ready. */
  onScore: (abc: string) => void
}

const parseScore = (json: string | null | undefined): ScoreResult | null => {
  try {
    const r = JSON.parse(json ?? '') as Partial<ScoreResult>
    return typeof r.abcScore === 'string' ? { abcScore: r.abcScore, ...(r.seed !== undefined && { seed: r.seed }) } : null
  } catch {
    return null
  }
}

/** Progress of the song (four phases) or of the score, then its player and actions, or the failure. */
export function SongRun({ run, view, handlers, retrying, onClose, onRetry, onRetryDraft, onFixLyrics, onScore }: Props) {
  const { t } = useTranslation()
  const toast = useToast()
  const copy = useCopy()
  const cancel = useCancelTask()
  const [asking, setAsking] = useState(false)
  const heading = useRef<HTMLHeadingElement>(null)
  const isSong = run.kind === 'song'
  const songQuery = useSong(isSong ? run.songId : null)
  const song = songQuery.data
  const refetch = songQuery.refetch
  const task = view.task

  // A new run brings its card into view (the form is long).
  useEffect(() => {
    heading.current?.scrollIntoView?.({ behavior: 'smooth', block: 'center' })
  }, [run.taskId])

  // A task event may mean the song is done: read it again.
  useEffect(() => {
    if (isSong) void refetch()
  }, [isSong, refetch, task?.state, task?.stage])

  // The score alone ends in the form, not in a card.
  const scoreDone = useRef<string | null>(null)
  useEffect(() => {
    if (isSong || task?.state !== 'Succeeded' || scoreDone.current === run.taskId) return
    scoreDone.current = run.taskId
    const r = parseScore(task.resultJson)
    if (r) onScore(r.abcScore)
    else toast.show(t('music.song.run.scoreEmpty'), 'danger')
    onClose()
  })

  // The song was deleted elsewhere: nothing left to follow.
  const gone = songQuery.isError
  useEffect(() => {
    if (gone) onClose()
  }, [gone, onClose])

  const failedTask = view.state === 'Failed' || view.state === 'Cancelled'
  const phase: RunPhase = isSong
    ? song?.state === 'Succeeded' && song.mediaId
      ? 'done'
      : song?.state === 'Failed' || song?.state === 'Cancelled' || failedTask
        ? 'error'
        : view.state === 'Queued'
          ? 'queued'
          : 'running'
    : failedTask
      ? 'error'
      : view.state === 'Queued'
        ? 'queued'
        : 'running'
  if (!isSong && view.state === 'Succeeded') return null

  const style = run.body.style
  const names = isSong ? SONG_STAGES.map((k) => t(`music.song.run.stage.${k}`)) : [t('music.song.run.stage.abc')]
  if (isSong && run.abcGiven) names[0] = t('music.song.run.stage.given')
  const index = isSong ? Math.max(view.stage, run.abcGiven ? 1 : 0) : 0
  const key = isSong ? (SONG_STAGES[index] ?? 'tokens') : 'abc'
  const message = song?.error ?? task?.error ?? ''
  const kind = failureKind(message)
  const title = song ? songTitle(song, t('music.song.untitled')) : ''

  const stop = () => {
    setAsking(false)
    cancel.mutate(run.taskId, {
      onSuccess: () => {
        onClose()
        toast.show(t('music.song.run.cancelledToast'))
      },
    })
  }

  if (phase === 'done' && song?.mediaId) {
    const preset = presetOf({ steps: song.steps, cot: song.chainOfThought, cfgAuto: song.cfg === null || song.cfg === 1.01 || song.cfg === 1 })
    return (
      <section className={`${s.card} ${m.result}`} aria-labelledby="song-result-h">
        <div className={m.chead}>
          <div>
            <p className={s.eyebrow}>{t('music.song.result.eyebrow')}</p>
            <h2 id="song-result-h" ref={heading} tabIndex={-1} className={c.resTitle}>
              {title}
            </h2>
          </div>
          <div className={s.row}>
            <Badge tone="ok">{t('music.song.result.saved')}</Badge>
            <Badge tone="warn">
              <Icon name="lock" size={12} /> {t('music.song.licence')}
            </Badge>
          </div>
        </div>
        <Player mediaId={song.mediaId} label={title} seconds={song.durationSeconds} big />
        <dl className={c.rdet}>
          <div>
            <dt>{t('music.song.result.duration')}</dt>
            <dd>{song.durationSeconds ? clock(song.durationSeconds) : '–'}</dd>
          </div>
          <div>
            <dt>{t('music.song.result.format')}</dt>
            <dd>{t('music.song.result.formatValue')}</dd>
          </div>
          <div>
            <dt>{t('music.song.result.setting')}</dt>
            <dd>{preset ? t(`music.song.preset.${preset}.name`) : t('music.song.custom')}</dd>
          </div>
          <div>
            <dt>{t('music.song.result.seed')}</dt>
            <dd>{song.seed ?? '–'}</dd>
          </div>
          <div>
            <dt>{t('music.song.result.score')}</dt>
            <dd>{song.abcScore ? t('music.song.result.scoreYes') : t('music.song.result.scoreNo')}</dd>
          </div>
        </dl>
        {song.warnings.length > 0 && (
          <Notice tone="warn" title={t('music.song.result.warnings')}>
            <ul className={c.bul}>
              {song.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          </Notice>
        )}
        <div className={c.resultActs}>
          <SongActions song={song} title={title} h={handlers} variant="result" />
          <Button variant="ghost" className={c.endBtn} onClick={onClose}>
            {t('music.song.run.close')}
          </Button>
        </div>
        <p className="sr-only" role="status">
          {t('music.song.result.live', { title })}
        </p>
      </section>
    )
  }

  const preview =
    phase === 'error' ? (
      <span className={s.thFail} />
    ) : (
      <>
        <Cover seed={style} />
        <span className={s.shimmer} style={{ opacity: 0.35 }} />
      </>
    )

  return (
    <>
      <RunCard
        titleRef={heading}
        phase={phase}
        preview={preview}
        title={
          phase === 'error'
            ? t(`music.song.run.fail.${kind}.title`)
            : phase === 'queued'
              ? t('music.song.run.queued')
              : t(isSong ? 'music.song.run.titleSong' : 'music.song.run.titleScore')
        }
        subtitle={t('music.song.run.sub', { task: run.taskId })}
        action={
          phase === 'running' || phase === 'queued' ? (
            <Button size="sm" variant="danger" icon="x" loading={cancel.isPending} onClick={() => { setAsking(true) }}>
              {t('common.cancel')}
            </Button>
          ) : undefined
        }
      >
        {phase === 'queued' && (
          <Notice tone="warn" title={t('music.song.run.queuedTitle')}>
            {t('music.song.run.queuedHelp')}
          </Notice>
        )}
        {phase !== 'queued' && phase !== 'error' && (
          <>
            <RunSteps labels={names} current={index} phase={phase} label={t('music.song.run.steps')} />
            <Progress value={view.pct} max={100} label={t('music.song.run.progress')} />
            <div className={s.runLine}>
              <span>{t(`music.song.run.detail.${key}`)}</span>
              <b>{view.pct >= 96 ? t('music.song.run.almost') : t('music.song.run.left', { time: eta(view.etaSeconds) })}</b>
            </div>
            <p className={s.hint}>{t('music.song.run.leave')}</p>
          </>
        )}
        {phase === 'error' && (
          <>
            <p>{t(`music.song.run.fail.${kind}.text`)}</p>
            <Notice tone="info">{t(`music.song.run.fail.${kind}.hint`)}</Notice>
            <details className={s.plain}>
              <summary>{t('music.song.run.details')}</summary>
              <pre className={s.logbox} tabIndex={0}>
                {message || t('music.song.run.noLog')}
              </pre>
            </details>
            <div className={c.runActions}>
              <Button variant="primary" icon="refresh" loading={retrying} onClick={onRetry}>
                {t('music.song.run.retry')}
              </Button>
              {kind === 'context' && <Button onClick={onFixLyrics}>{t('music.song.run.fixLyrics')}</Button>}
              {kind === 'memory' && isSong && <Button onClick={onRetryDraft}>{t('music.song.run.retryDraft')}</Button>}
              {kind === 'weights' && (
                <LinkButton to="/admin/models" variant="secondary">
                  {t('studio.gate.weightsLink')}
                </LinkButton>
              )}
              {message && (
                <Button variant="ghost" icon="copy" onClick={() => { copy(message, t('music.song.run.logName')) }}>
                  {t('music.song.run.copyLog')}
                </Button>
              )}
              <Button variant="ghost" onClick={onClose}>
                {t('music.song.run.close')}
              </Button>
            </div>
          </>
        )}
      </RunCard>
      <Dialog
        open={asking}
        onClose={() => {
          setAsking(false)
        }}
        title={t('music.song.run.askTitle')}
        footer={
          <>
            <Button variant="ghost" onClick={() => { setAsking(false) }}>
              {t('music.song.run.keep')}
            </Button>
            <Button variant="danger" onClick={stop}>
              {t('music.song.run.askGo')}
            </Button>
          </>
        }
      >
        <p>{t('music.song.run.askBody')}</p>
      </Dialog>
    </>
  )
}
