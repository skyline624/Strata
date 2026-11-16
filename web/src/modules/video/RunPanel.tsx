import { useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router'
import { errorMessage } from '../../api/client'
import { useCancelTask } from '../../api/queries'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { useToast } from '../../ui/Toast'
import { MediaThumb } from '../media/MediaThumb'
import { RunCard, RunSteps, type RunPhase } from '../media/RunCard'
import type { RunView } from '../media/run'
import { eta, seconds } from '../media/util'
import s from '../media/Studio.module.css'
import { useSequence, useStartSequence, type Sequence, type VideoModel } from './api'
import { useModelText } from './labels'
import { capabilities, STAGE_KEYS, type ActiveRun } from './studio'

interface Props {
  run: ActiveRun
  runView: RunView
  model: VideoModel | undefined
  setRun: (run: ActiveRun | null) => void
  onVariant: () => void
  onContinue: (sequence: Sequence) => void
  onDraftPreset: () => void
}

/** Progress card above the form: queued, running (stages, bar, ETA), failed (retry) or ready (next actions). */
export function RunPanel({ run, runView, model, setRun, onVariant, onContinue, onDraftPreset }: Props) {
  const { t, i18n } = useTranslation()
  const navigate = useNavigate()
  const toast = useToast()
  const modelText = useModelText()
  const seq = useSequence(run.id)
  const cancel = useCancelTask()
  const start = useStartSequence()
  const sequence = seq.data
  const heading = useRef<HTMLHeadingElement>(null)
  // A new run brings its card into view (the form is long).
  useEffect(() => {
    heading.current?.scrollIntoView?.({ behavior: 'smooth', block: 'center' })
  }, [run.id])
  const task = runView.task

  // A new task event may mean the sequence ended: read it again.
  const refetch = seq.refetch
  useEffect(() => {
    void refetch()
  }, [refetch, task?.progressDone, task?.stage, task?.state])
  const p = sequence?.params

  const phase: RunPhase =
    sequence?.state === 'Succeeded'
      ? 'done'
      : sequence?.state === 'Failed' || sequence?.state === 'Cancelled'
        ? 'error'
        : runView.state === 'Queued'
          ? 'queued'
          : 'running'
  const size = p?.width && p.height ? `${String(p.width)} × ${String(p.height)}` : ''
  const stageLabels = STAGE_KEYS.map((k) => t(`video.run.stage.${k}`))
  const name = modelText(sequence?.modelId ?? '').name
  const frames = p?.frames
  const fps = p?.fps ?? 24
  const canContinue = capabilities(model).modes.includes('continuation')

  const title =
    phase === 'done'
      ? t('video.run.done')
      : phase === 'error'
        ? sequence?.state === 'Cancelled'
          ? t('video.run.cancelledTitle')
          : t('video.run.failed')
        : phase === 'queued'
          ? t('video.run.queued')
          : t('video.run.running')

  const preview =
    phase === 'error' ? (
      <>
        <span className={s.thFail} />
        <span className={`${s.pill} ${s.pillTl} ${s.pillDanger}`}>
          <Icon name="warn" />
          {t('video.run.failedPill')}
        </span>
      </>
    ) : phase === 'done' ? (
      <MediaThumb mediaId={sequence?.mediaId} seed={run.id}>
        {frames && <span className={`${s.pill} ${s.pillBr}`}>{seconds(frames / fps, i18n.language)}</span>}
      </MediaThumb>
    ) : (
      <>
        <span className={s.shimmer} />
        {size && <span className={`${s.pill} ${s.pillTl}`}>{size}</span>}
      </>
    )

  const retry = () => {
    if (!p) return
    start.mutate(
      { body: p, ...(sequence?.parentSequenceId ? { continueFrom: sequence.parentSequenceId } : {}) },
      { onSuccess: (next) => { setRun({ id: next.id, taskId: next.taskId }) } },
    )
  }

  return (
    <RunCard
      titleRef={heading}
      phase={phase}
      preview={preview}
      title={
        phase === 'done' ? (
          <>
            <Icon name="check" /> {title}
          </>
        ) : (
          title
        )
      }
      subtitle={t('video.run.sub', { model: name, task: run.taskId })}
      action={
        phase === 'running' || phase === 'queued' ? (
          <Button
            size="sm"
            variant="danger"
            icon="x"
            loading={cancel.isPending}
            onClick={() => {
              cancel.mutate(run.taskId, {
                onSuccess: () => {
                  setRun(null)
                  toast.show(t('video.run.cancelledToast'))
                },
              })
            }}
          >
            {t('common.cancel')}
          </Button>
        ) : undefined
      }
    >
      {phase === 'queued' && (
        <Notice tone="warn" title={t('video.run.queuedTitle')}>
          {t('video.run.queuedHelp')}
        </Notice>
      )}
      {phase !== 'queued' && <RunSteps labels={stageLabels} current={runView.stage} phase={phase} label={t('video.run.steps')} />}
      {phase === 'running' && (
        <>
          <Progress value={runView.pct} max={100} label={t('video.run.progress')} />
          <div className={s.runLine}>
            <span>
              <b>{stageLabels[runView.stage] ?? ''}</b>
              {STAGE_KEYS[runView.stage] === 'denoise' && runView.step && ` · ${t('video.run.step', { n: runView.step.n, total: runView.step.total })}`}
            </span>
            <span>
              {t('video.run.left')} <b>{eta(runView.etaSeconds)}</b>
            </span>
          </div>
          <p className={s.hint}>{t('video.run.leave')}</p>
        </>
      )}
      {phase === 'error' && (
        <Notice tone="danger" alert title={sequence?.state === 'Cancelled' ? t('video.run.cancelledTitle') : t('video.run.failed')}>
          {sequence?.error ?? ''} {t('video.run.safe')}
          <div className={s.actions} style={{ marginTop: 'var(--space-2)' }}>
            <Button size="sm" variant="primary" icon="refresh" loading={start.isPending} onClick={retry}>
              {t('video.run.retry')}
            </Button>
            <Button size="sm" onClick={onDraftPreset}>
              {t('video.run.draftPreset')}
            </Button>
          </div>
        </Notice>
      )}
      {start.isError && (
        <Notice tone="danger" alert>
          {errorMessage(start.error, t('video.run.startFailed'))}
        </Notice>
      )}
      {phase === 'done' && (
        <div className={s.actions}>
          <Button
            variant="primary"
            icon="folder"
            onClick={() => {
              void navigate(`/video/library?sel=${encodeURIComponent(run.id)}`)
            }}
          >
            {t('video.run.see')}
          </Button>
          {canContinue && sequence && (
            <Button
              icon="arrow"
              onClick={() => {
                onContinue(sequence)
              }}
            >
              {t('video.run.continue')}
            </Button>
          )}
          <Button icon="refresh" onClick={onVariant}>
            {t('video.run.variant')}
          </Button>
        </div>
      )}
      <p className="sr-only" role="status">
        {phase === 'done' ? t('video.run.doneLive') : phase === 'error' ? t('video.run.failedLive') : ''}
      </p>
    </RunCard>
  )
}
