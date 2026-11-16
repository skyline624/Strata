import { useQueryClient } from '@tanstack/react-query'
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
import { mediaKeys, thumbnailUrl } from '../media/api'
import { RunCard, RunSteps, type RunPhase } from '../media/RunCard'
import type { RunView } from '../media/run'
import { eta } from '../media/util'
import s from '../media/Studio.module.css'
import { imageKeys, useGeneration, useStartGeneration } from './api'
import { useModelText } from './labels'
import { imageMinutes, STAGE_KEYS, type ActiveRun } from './studio'

interface Props {
  run: ActiveRun
  runView: RunView
  setRun: (run: ActiveRun | null) => void
  /** "Another variant": the form takes a new seed. */
  onVariant: () => void
}

/**
 * Progress card above the form: one slot per image, filled as the generation finishes them
 * (the generation is read again on every task event), then the result or the failure.
 */
export function RunPanel({ run, runView, setRun, onVariant }: Props) {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const qc = useQueryClient()
  const modelText = useModelText()
  const gen = useGeneration(run.generationId)
  const cancel = useCancelTask()
  const toast = useToast()
  const start = useStartGeneration()
  const g = gen.data
  const heading = useRef<HTMLHeadingElement>(null)
  // A new run brings its card into view (the form is long).
  useEffect(() => {
    heading.current?.scrollIntoView?.({ behavior: 'smooth', block: 'center' })
  }, [run.generationId])
  const task = runView.task

  // A new task event means an image may be finished: read the generation again.
  const refetch = gen.refetch
  useEffect(() => {
    void refetch()
  }, [refetch, task?.progressDone, task?.stage, task?.state])

  // The generation was deleted elsewhere: nothing left to follow.
  useEffect(() => {
    if (gen.isError) setRun(null)
  }, [gen.isError, setRun])

  const images = g?.mediaIds ?? []
  const count = g?.params.count || images.length || 1
  const phase: RunPhase =
    g?.state === 'Succeeded' ? 'done' : g?.state === 'Failed' || g?.state === 'Cancelled' ? 'error' : runView.state === 'Queued' ? 'queued' : 'running'
  const cancelled = g?.state === 'Cancelled'
  const w = g?.params.width ?? 0
  const h = g?.params.height ?? 0
  const size = w && h ? `${String(w)} × ${String(h)}` : ''
  const last = images.at(-1)
  const stageLabels = [t('image.run.stage.encode'), t('image.run.stage.denoise'), t('image.run.stage.decode')]

  const retry = () => {
    if (!g) return
    start.mutate(g.params, {
      onSuccess: (next) => {
        setRun({
          generationId: next.id,
          taskId: next.taskId,
          minutes: imageMinutes({ w: w || 1024, h: h || 1024, steps: g.params.steps || 20 }) * count,
        })
      },
    })
  }

  const seeLibrary = () => {
    void qc.invalidateQueries({ queryKey: imageKeys.generations })
    void qc.invalidateQueries({ queryKey: mediaKeys.all })
    void navigate(`/image/library?sel=${encodeURIComponent(images[0] ?? '')}`)
  }

  const title =
    phase === 'done'
      ? t('image.run.done', { count })
      : phase === 'error'
        ? cancelled
          ? t('image.run.cancelledTitle')
          : t('image.run.failed')
        : phase === 'queued'
          ? t('image.run.queued')
          : t('image.run.running')

  const preview =
    phase === 'error' ? (
      <>
        <span className={s.thFail} />
        <span className={`${s.pill} ${s.pillTl} ${s.pillDanger}`}>
          <Icon name="warn" />
          {t('image.run.failedPill')}
        </span>
      </>
    ) : (
      <>
        {last ? <img className={s.thImg} src={thumbnailUrl(last)} alt="" /> : <span className={s.shimmer} />}
        {size && <span className={`${s.pill} ${phase === 'done' ? s.pillBr : s.pillTl}`}>{size}</span>}
      </>
    )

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
      subtitle={t('image.run.sub', { model: modelText(g?.modelId ?? '').name, task: run.taskId })}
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
                  toast.show(t('image.run.cancelledToast'))
                },
              })
            }}
          >
            {t('common.cancel')}
          </Button>
        ) : undefined
      }
    >
      <div className={s.imgRow}>
        {Array.from({ length: count }, (_, i) => {
          const id = images[i]
          return (
            <div key={id ?? `pending-${String(i)}`} className={s.imgSlot}>
              {id ? (
                <img className={s.thImg} src={thumbnailUrl(id)} alt={t('image.run.imageAlt', { n: i + 1, total: count })} />
              ) : phase === 'error' ? null : (
                <span className={s.shimmer} />
              )}
            </div>
          )
        })}
      </div>
      {phase === 'queued' && (
        <Notice tone="warn" title={t('image.run.queuedTitle')}>
          {t('image.run.queuedHelp')}
        </Notice>
      )}
      {phase !== 'queued' && <RunSteps labels={stageLabels} current={runView.stage} phase={phase} label={t('image.run.steps')} />}
      {phase === 'running' && (
        <>
          <Progress value={runView.pct} max={100} label={t('image.run.progress')} />
          <div className={s.runLine}>
            <span>
              <b>{stageLabels[runView.stage] ?? ''}</b>
              {STAGE_KEYS[runView.stage] === 'denoise' && runView.step && ` · ${t('image.run.step', { n: runView.step.n, total: runView.step.total })}`}
              {` · ${t('image.run.imageOf', { n: Math.min(count, images.length + 1), total: count })}`}
            </span>
            <span>
              {t('image.run.left')} <b>{eta(runView.etaSeconds)}</b>
            </span>
          </div>
        </>
      )}
      {phase === 'error' && (
        <Notice tone="danger" alert title={cancelled ? t('image.run.cancelledTitle') : t('image.run.failed')}>
          {g?.error ?? ''} {t('image.run.safe')}
          <div className={s.actions} style={{ marginTop: 'var(--space-2)' }}>
            <Button size="sm" variant="primary" icon="refresh" loading={start.isPending} onClick={retry}>
              {t('image.run.retry')}
            </Button>
          </div>
        </Notice>
      )}
      {start.isError && (
        <Notice tone="danger" alert>
          {errorMessage(start.error, t('image.run.startFailed'))}
        </Notice>
      )}
      {phase === 'done' && (
        <div className={s.actions}>
          <Button variant="primary" icon="folder" onClick={seeLibrary}>
            {t('image.run.see')}
          </Button>
          <Button icon="refresh" onClick={onVariant}>
            {t('image.run.variant')}
          </Button>
        </div>
      )}
      <p className="sr-only" role="status">
        {phase === 'done' ? t('image.run.doneLive', { count }) : phase === 'error' ? t('image.run.failedLive') : ''}
      </p>
    </RunCard>
  )
}
