import type { ReactNode } from 'react'
import { Icon, type IconName } from './Icon'
import s from './EmptyState.module.css'

interface EmptyStateProps {
  icon?: IconName
  title: string
  children?: ReactNode
  action?: ReactNode
}

export function EmptyState({ icon = 'layers', title, children, action }: EmptyStateProps) {
  return (
    <div className={s.empty}>
      <span className={s.icon}>
        <Icon name={icon} size={22} />
      </span>
      <h3>{title}</h3>
      {children && <p>{children}</p>}
      {action}
    </div>
  )
}
