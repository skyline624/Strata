import { useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { useQueryClient } from '@tanstack/react-query'
import { useCancelTask } from '../../api/queries'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { useToast } from '../../ui/Toast'
import { mediaUrl } from '../media/api'
import { RunCard, RunSteps, type RunPhase } from '../media/RunCard'
import { isEnded, useTaskRun } from '../media/run'
import { eta } from '../media/util'
import s from '../media/Studio.module.css'
import { ASSEMBLY_STAGES, musicKeys, VIDEO_STAGES, type Job, type PlaylistDetail } from './api'
import { useCopy } from './useCopy'
import { Cover } from './Cover'

export type JobKind = 'assembly' | 'video'

const STAGES: Record<JobKind, readonly string[]> = { assembly: ASSEMBLY_STAGES, video: VIDEO_STAGES }
/** Rough durations on the CPU, for the first estimate only. */
const ESTIMATE: Record<JobKind, number> = { assembly: 60, video: 180 }

interface Props {
  kind: JobKind
  playlist: PlaylistDetail
  job: Job
  /** The failed card was closed. */
  dismissed: boolean
  onDismiss: () => void
  onRetry: () => void
  retrying: boolean
}

/**
 * Progress card of the assembly or of the video: stages, bar, estimate, cancel; or the failure with the ffmpeg log and a retry.
 * A finished job shows nothing (the result card of the step takes over) and says so with a toast.
 */
export function JobCard({ kind, playlist, job, dismissed, onDismiss, onRetry, retrying }: Props) {
  const { t } = useTranslation()
  const toast = useToast()
  const qc = useQueryClient()
  const cancel = useCancelTask()
  const copy = useCopy()
  const stages = STAGES[kind]
  const run = useTaskRun(job.taskId, stages, ESTIMATE[kind])
  const heading = useRef<HTMLHeadingElement>(null)

  const active = job.state === 'Queued' || job.state === 'Running'
  const failed = job.state === 'Failed'

  // The task ending is the fast signal: read the playlist again at once instead of waiting for the next poll.
  useEffect(() => {
    if (isEnded(run.state)) void qc.invalidateQueries({ queryKey: musicKeys.playlist(playlist.id) })
  }, [run.state, qc, playlist.id])

  // Say when a job that was seen running ends well.
  const seen = useRef<string | null>(null)
  useEffect(() => {
    if (active && job.taskId) seen.current = job.taskId
    else if (job.state === 'Succeeded' && job.taskId && seen.current === job.taskId) {
      seen.current = null
      toast.show(t(`music.job.${kind}.doneToast`, { name: playlist.name }), 'ok')
    } else if (job.state === 'Cancelled' && job.taskId && seen.current === job.taskId) {
      seen.current = null
      toast.show(t('music.job.cancelledToast'))
    }
  }, [active, job.state, job.taskId, kind, playlist.name, t, toast])

  // A new run brings its card into view.
  useEffect(() => {
    if (active) heading.current?.scrollIntoView?.({ behavior: 'smooth', block: 'center' })
  }, [active, job.taskId])

  if (!active && !(failed && !dismissed)) return null

  const phase: RunPhase = failed ? 'error' : run.state === 'Running' ? 'running' : 'queued'
  const labels = stages.map((k) => t(`music.job.${kind}.stage.${k}`))
  const bg = playlist.publication.backgroundMediaId
  const stage = stages[run.stage] ?? stages[0] ?? ''
  const detail = run.step && stage === 'normalize' ? t('music.job.assembly.normalizing', { n: run.step.n, total: run.step.total }) : t(`music.job.${kind}.detail.${stage}`)
  const log = job.error ?? run.task?.error ?? ''

  const preview =
    phase === 'error' ? (
      <span className={s.thFail} />
    ) : kind === 'video' && bg ? (
      <>
        <img className={s.thImg} src={`${mediaUrl(bg)}/thumbnail`} alt="" />
        <span className={s.shimmer} style={{ opacity: 0.35 }} />
      </>
    ) : (
      <>
        <Cover seed={playlist.name} />
        <span className={s.shimmer} style={{ opacity: 0.35 }} />
      </>
    )

  return (
    <RunCard
      titleRef={heading}
      phase={phase}
      preview={preview}
      title={failed ? t('music.job.failed') : t(`music.job.${kind}.title`)}
      subtitle={t('music.job.sub', { task: job.taskId ?? '' })}
      action={
        active && job.taskId ? (
          <Button
            size="sm"
            variant="danger"
            icon="x"
            loading={cancel.isPending}
            onClick={() => {
              if (job.taskId) cancel.mutate(job.taskId)
            }}
          >
            {t('music.job.cancel')}
          </Button>
        ) : (
          <Badge tone="danger">ffmpeg</Badge>
        )
      }
    >
      {phase === 'queued' && (
        <Notice tone="warn" title={t('music.job.queuedTitle')}>
          {t('music.job.queuedHelp')}
        </Notice>
      )}
      <RunSteps labels={labels} current={run.stage} phase={phase} label={t('music.job.steps')} />
      {phase === 'running' && (
        <>
          <Progress value={run.pct} max={100} label={t('music.job.progress')} />
          <div className={s.runLine}>
            <span>{detail}</span>
            <b>{run.pct >= 94 ? t('music.job.almost') : eta(run.etaSeconds)}</b>
          </div>
          <p className={s.hint}>{t('music.job.leave')}</p>
        </>
      )}
      {failed && (
        <>
          <Notice tone="danger" alert title={t('music.job.failedTitle')}>
            {t('music.job.failedHelp')}
            <div className={s.actions} style={{ marginTop: 'var(--space-2)' }}>
              <Button size="sm" variant="primary" icon="refresh" loading={retrying} onClick={onRetry}>
                {t('music.job.retry')}
              </Button>
              <Button
                size="sm"
                variant="ghost"
                icon="copy"
                onClick={() => {
                  copy(log, t('music.job.logName'))
                }}
              >
                {t('music.job.copyLog')}
              </Button>
              <Button size="sm" variant="ghost" onClick={onDismiss}>
                {t('music.job.dismiss')}
              </Button>
            </div>
          </Notice>
          <details className={s.plain}>
            <summary>
              <Icon name="chevron" size={14} />
              {t('music.job.log')}
            </summary>
            <pre className={s.logbox} tabIndex={0}>
              {log || t('music.job.noLog')}
            </pre>
          </details>
        </>
      )}
    </RunCard>
  )
}
