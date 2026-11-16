import type { ReactNode } from 'react'
import s from './Badge.module.css'

export type Tone = 'neutral' | 'ok' | 'warn' | 'danger' | 'accent'

export function Badge({ tone = 'neutral', children }: { tone?: Tone; children: ReactNode }) {
  return (
    <span className={`${s.badge} ${s[tone]}`}>
      <span className={s.dot} aria-hidden="true" />
      {children}
    </span>
  )
}
