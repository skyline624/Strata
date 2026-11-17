import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import s from '../media/Studio.module.css'
import { durationSeconds, isActive, otherWarnings, type Research } from './api'
import { Spin } from './bits'
import { dur } from './format'
import r from './Search.module.css'

/** Where the task stands: `index` is -1 while it waits for the model, then 0 plan, 1 search, 2 read, 3 write. */
export interface RunProgress {
  index: number
  /** Pages read so far and pages to read ("read 3/8"). */
  n: number | null
  total: number | null
  pct: number
}

const TIMINGS = ['plan', 'search', 'read', 'rank', 'write'] as const

/** What each stage cost and what the brain noticed on the way. */
function Trace({ research }: { research: Research }) {
  const { t } = useTranslation()
  const remarks = otherWarnings(research)
  return (
    <>
      <div>
        <h3 className={r.th3}>{t('search.run.timings')}</h3>
        <ol className={r.qs}>
          {TIMINGS.filter((k) => research.timings[k] !== undefined).map((k) => (
            <li key={k}>
              <Icon name="check" />
              <span>{t(`search.run.timing.${k}`)}</span>
              <small>{dur((research.timings[k] ?? 0) / 1000)}</small>
            </li>
          ))}
        </ol>
      </div>
      {remarks.length > 0 && (
        <div>
          <h3 className={r.th3}>{t('search.run.remarks')}</h3>
          <ul className={r.bul}>
            {remarks.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}
    </>
  )
}

interface Props {
  research: Research
  progress: RunProgress
  elapsed: number
  onCancel: () => void
  cancelling: boolean
  onAgain: () => void
  onEdit: () => void
  againPending: boolean
}

/** Progress card while it runs; the cause and the way out when it stopped; a folded trace when it is done. */
export function RunPanel({ research, progress, elapsed, onCancel, cancelling, onAgain, onEdit, againPending }: Props) {
  const { t } = useTranslation()
  const running = isActive(research.state)
  const waiting = research.state === 'Queued'
  const failed = research.state === 'Failed'

  if (research.state === 'Succeeded') {
    const cited = research.references.filter((x) => x.cited).length
    return (
      <details className={`${s.card} ${r.trace}`}>
        <summary>
          <Icon name="chevron" />
          <b>{t('search.run.trace')}</b>
          <small>{t('search.run.traceSummary', { sources: t('search.run.sourcesCount', { count: research.references.length }), cited, time: dur(durationSeconds(research) ?? 0) })}</small>
        </summary>
        <div className={r.traceBody}>
          <Trace research={research} />
        </div>
      </details>
    )
  }

  const labels = [
    t('search.stage.plan'),
    t('search.stage.search'),
    progress.n !== null && progress.total !== null ? t('search.stage.readN', { n: progress.n, total: progress.total }) : t('search.stage.read'),
    t('search.stage.write'),
  ]
  const steps = labels.map((name, i) => {
    const state = i < progress.index ? 'done' : i === progress.index ? (running ? 'now' : failed ? 'bad' : 'stop') : 'todo'
    const cls = { done: r.stepDone, now: r.stepNow, bad: r.stepBad, stop: r.stepStop, todo: '' }[state]
    return (
      <li key={i} className={cls} aria-current={state === 'now' ? 'step' : undefined}>
        {name}
        <span className="sr-only"> ({t(`search.run.step.${state}`)})</span>
      </li>
    )
  })

  const title = waiting ? t('search.run.waiting') : running ? t('search.run.running') : failed ? t('search.run.failed') : t('search.run.cancelled')
  const actions = (
    <div className={r.noteActions}>
      <Button size="sm" icon="refresh" loading={againPending} onClick={onAgain}>
        {t('search.run.again')}
      </Button>
      <Button size="sm" variant="ghost" icon="pencil" onClick={onEdit}>
        {t('search.run.edit')}
      </Button>
    </div>
  )
  const doing = (['plan', 'search', 'read', 'write'] as const)[progress.index]

  return (
    <section className={`${s.card} ${r.run} ${failed ? r.runFail : !running ? r.runStopped : ''}`} aria-labelledby="search-run-title">
      <div className={r.runHead}>
        <h2 id="search-run-title" tabIndex={-1}>
          {title}
          {running && <span className={r.el}>{dur(elapsed)}</span>}
        </h2>
        {running && (
          <Button variant="danger" size="sm" icon="stop" loading={cancelling} onClick={onCancel}>
            {t('search.run.cancel')}
          </Button>
        )}
      </div>
      <ol className={r.steps} aria-label={t('search.run.steps')} style={{ '--n': 4 } as React.CSSProperties}>
        {steps}
      </ol>
      <div className={r.runBody}>
        {failed && (
          <Notice tone="danger" alert title={t('search.run.failedTitle')}>
            {research.error ?? t('search.run.failedText')}
            <ul className={r.bul}>
              <li>{t('search.run.failedTip')}</li>
            </ul>
            {actions}
          </Notice>
        )}
        {waiting && (
          <Notice tone="warn" title={t('search.run.llmStarting')}>
            {t('search.run.llmStartingText')}
          </Notice>
        )}
        {running && !waiting && doing && (
          <>
            <p className={r.waiting}>
              <Spin />
              {t(`search.run.doing.${doing}`, { n: progress.n ?? 0, total: progress.total ?? 0 })}
            </p>
            <Progress value={progress.pct} max={100} label={t('search.run.progress')} />
          </>
        )}
        {research.state === 'Cancelled' && (
          <Notice tone="info" title={t('search.run.cancelled')}>
            {t('search.run.cancelledText')}
            {actions}
          </Notice>
        )}
      </div>
    </section>
  )
}
