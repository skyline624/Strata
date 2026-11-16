import type { ReactNode } from 'react'
import { Icon, type IconName } from './Icon'
import s from './Notice.module.css'

type NoticeTone = 'info' | 'ok' | 'warn' | 'danger'
const ICONS: Record<NoticeTone, IconName> = { info: 'info', ok: 'check', warn: 'warn', danger: 'x' }

interface NoticeProps {
  tone?: NoticeTone
  title?: string
  children?: ReactNode
  /** Announce immediately (errors). */
  alert?: boolean
}

/** Inline message. Tone is carried by icon and text as well as color. */
export function Notice({ tone = 'info', title, children, alert = false }: NoticeProps) {
  return (
    <div className={`${s.notice} ${s[tone]}`} role={alert ? 'alert' : undefined}>
      <Icon name={ICONS[tone]} size={18} />
      <div>
        {title && <strong>{title}</strong>}
        {children && <div className={s.text}>{children}</div>}
      </div>
    </div>
  )
}
