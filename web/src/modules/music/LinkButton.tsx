import type { ReactNode } from 'react'
import { Link } from 'react-router'
import b from '../../ui/Button.module.css'
import { Icon, type IconName } from '../../ui/Icon'
import m from './Music.module.css'

interface Look {
  icon?: IconName
  variant?: 'primary' | 'secondary' | 'ghost'
  size?: 'sm' | 'md' | 'lg'
  children: ReactNode
}

const cls = (variant: string, size: string) => [b.btn, b[variant], b[size], m.linkBtn].filter(Boolean).join(' ')

/** A link that looks like a Button. */
export function LinkButton({ to, icon, variant = 'primary', size = 'md', children }: Look & { to: string }) {
  return (
    <Link className={cls(variant, size)} to={to}>
      {icon && <Icon name={icon} size={16} />}
      {children}
    </Link>
  )
}

/** A download link (the browser saves the file under `fileName`) that looks like a Button. */
export function DownloadLink({ href, fileName, icon = 'download', variant = 'secondary', size = 'md', children }: Look & { href: string; fileName: string }) {
  return (
    <a className={cls(variant, size)} href={href} download={fileName}>
      <Icon name={icon} size={16} />
      {children}
    </a>
  )
}
