import { useId, type ReactNode, type Ref } from 'react'
import s from './Studio.module.css'

export type RunPhase = 'queued' | 'running' | 'error' | 'done'

/** Frame of the "generation in progress / failed / ready" card shown above the form. */
export function RunCard({
  phase,
  preview,
  title,
  titleRef,
  subtitle,
  action,
  children,
}: {
  phase: RunPhase
  preview: ReactNode
  title: ReactNode
  titleRef?: Ref<HTMLHeadingElement>
  subtitle: ReactNode
  /** Top-right button (cancel). */
  action?: ReactNode
  children: ReactNode
}) {
  const id = useId()
  const tone = phase === 'error' ? s.runErr : phase === 'done' ? s.runFin : ''
  return (
    <section className={`${s.card} ${s.run} ${tone}`} aria-labelledby={id}>
      <div className={s.runPv}>{preview}</div>
      <div className={s.runBody}>
        <div className={s.runHead}>
          <div>
            <h2 id={id} ref={titleRef} tabIndex={-1}>
              {title}
            </h2>
            <p className={s.hint}>{subtitle}</p>
          </div>
          {action}
        </div>
        {children}
      </div>
    </section>
  )
}

/** Stage list ("1. Encode, 2. Denoise..."): done in green, current in accent, failed in red. */
export function RunSteps({
  labels,
  current,
  phase,
  label,
}: {
  labels: string[]
  current: number
  phase: RunPhase
  label: string
}) {
  return (
    <ol className={s.steps} aria-label={label} style={{ '--n': labels.length } as React.CSSProperties}>
      {labels.map((name, i) => {
        const cls =
          phase === 'done'
            ? s.stepDone
            : i < current
              ? s.stepDone
              : i === current
                ? phase === 'error'
                  ? s.stepBad
                  : phase === 'running'
                    ? s.stepNow
                    : ''
                : ''
        return (
          <li key={name} className={cls} aria-current={i === current && phase === 'running' ? 'step' : undefined}>
            {i + 1}. {name}
          </li>
        )
      })}
    </ol>
  )
}
