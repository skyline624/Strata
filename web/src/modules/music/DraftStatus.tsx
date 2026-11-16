import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { useCancelTask } from '../../api/queries'
import { Button } from '../../ui/Button'
import { Notice } from '../../ui/Notice'
import { useToast } from '../../ui/Toast'
import { isEnded, useTaskRun } from '../media/run'
import s from '../media/Studio.module.css'
import { musicKeys, type Job, type PlaylistDetail } from './api'
import m from './Music.module.css'

const DRAFT_STAGES = ['track titles', 'video titles', 'scene', 'description'] as const

interface Props {
  playlist: PlaylistDetail
  job: Job
  dismissed: boolean
  onDismiss: () => void
}

/**
 * The local LLM at work: what it writes now, how far it is, and the wait when its engine has to start (the task is queued
 * or has not reported anything yet). A drafting that ends well says so; one that fails keeps what was already written.
 */
export function DraftStatus({ playlist, job, dismissed, onDismiss }: Props) {
  const { t } = useTranslation()
  const toast = useToast()
  const qc = useQueryClient()
  const cancel = useCancelTask()
  const run = useTaskRun(job.taskId, DRAFT_STAGES, 120)
  const active = job.state === 'Queued' || job.state === 'Running'

  useEffect(() => {
    if (isEnded(run.state)) void qc.invalidateQueries({ queryKey: musicKeys.playlist(playlist.id) })
  }, [run.state, qc, playlist.id])

  const seen = useRef<string | null>(null)
  useEffect(() => {
    if (active && job.taskId) seen.current = job.taskId
    else if (job.state === 'Succeeded' && job.taskId && seen.current === job.taskId) {
      seen.current = null
      toast.show(t('music.draft.doneToast'), 'ok')
    }
  }, [active, job.state, job.taskId, t, toast])

  if (active) {
    const stage = DRAFT_STAGES[run.stage] ?? DRAFT_STAGES[0]
    // Nothing reported yet: the engine is still loading (a first call can wait about two minutes).
    const starting = run.state !== 'Running' || run.pct === 0
    return (
      <div className={m.draftBox}>
        <Notice tone="info" title={starting ? t('music.draft.starting') : t('music.draft.running')}>
          <span role="status">
            {starting
              ? t('music.draft.startingHelp')
              : run.step
                ? t('music.draft.stageN', { stage: t(`music.draft.stages.${stage}`), n: run.step.n, total: run.step.total })
                : t(`music.draft.stages.${stage}`)}
          </span>
          <div className={m.indet} aria-hidden="true" />
          <div className={s.actions} style={{ marginTop: 'var(--space-2)' }}>
            <Button
              size="sm"
              variant="ghost"
              loading={cancel.isPending}
              onClick={() => {
                if (job.taskId) cancel.mutate(job.taskId)
              }}
            >
              {t('music.job.cancel')}
            </Button>
          </div>
        </Notice>
      </div>
    )
  }
  if (job.state === 'Failed' && !dismissed) {
    return (
      <div className={m.draftBox}>
        <Notice tone="danger" alert title={t('music.draft.failed')}>
          {job.error ?? ''} {t('music.draft.failedHelp')}
          <div className={s.actions} style={{ marginTop: 'var(--space-2)' }}>
            <Button size="sm" variant="ghost" onClick={onDismiss}>
              {t('music.job.dismiss')}
            </Button>
          </div>
        </Notice>
      </div>
    )
  }
  return null
}
