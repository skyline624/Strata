import type { Tone } from './Badge'
import s from './Progress.module.css'

interface ProgressProps {
  value: number
  max: number
  label: string
  tone?: Tone
  /** Hide the visible value text (still announced). */
  compact?: boolean
  valueText?: string
}

export function Progress({ value, max, label, tone = 'accent', compact = false, valueText }: ProgressProps) {
  const pct = max > 0 ? Math.min(100, Math.max(0, (value / max) * 100)) : 0
  return (
    <div className={s.wrap}>
      <div
        className={s.track}
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={max}
        aria-valuenow={Math.round(value)}
        aria-valuetext={valueText}
      >
        <div className={`${s.fill} ${s[tone]}`} style={{ width: `${String(pct)}%` }} />
      </div>
      {!compact && <span className={s.text}>{valueText ?? `${String(Math.round(pct))} %`}</span>}
    </div>
  )
}
