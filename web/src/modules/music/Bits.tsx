import type { ReactNode } from 'react'
import s from '../media/Studio.module.css'

/** Bottom bar of phones: a figure on the left, the main button on the right (hidden on wide screens by the CSS). */
export function MobileBar({ label, value, children }: { label: string; value: ReactNode; children: ReactNode }) {
  return (
    <>
      <div className={s.mbarSpacer} />
      <div className={s.mbar}>
        <div className={s.mbarText}>
          <span className={s.muted}>{label}</span>
          <b>{value}</b>
        </div>
        {children}
      </div>
    </>
  )
}
