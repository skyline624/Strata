import type { ReactNode } from 'react'
import s from './Table.module.css'

/** Scrollable table region; keyboard focusable so wide tables stay reachable. */
export function Table({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className={s.scroll} role="group" aria-label={label} tabIndex={0}>
      <table className={s.table}>{children}</table>
    </div>
  )
}
