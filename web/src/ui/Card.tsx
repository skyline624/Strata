import { useId, type ReactNode } from 'react'
import s from './Card.module.css'

interface CardProps {
  title?: ReactNode
  actions?: ReactNode
  children: ReactNode
  /** Remove inner padding (for tables). */
  flush?: boolean
  className?: string
}

export function Card({ title, actions, children, flush = false, className }: CardProps) {
  const id = useId()
  return (
    <section className={[s.card, className].filter(Boolean).join(' ')} aria-labelledby={title ? id : undefined}>
      {(title || actions) && (
        <header className={s.head}>
          {title && <h2 id={id}>{title}</h2>}
          {actions && <div className={s.actions}>{actions}</div>}
        </header>
      )}
      <div className={flush ? s.flush : s.body}>{children}</div>
    </section>
  )
}
