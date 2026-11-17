import type { CSSProperties, ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import b from '../../ui/Button.module.css'
import { Icon, type IconName } from '../../ui/Icon'
import { hueOf } from '../media/util'
import r from './Search.module.css'

export type Tone = 'neutral' | 'ok' | 'warn' | 'danger' | 'accent'

/** Small label. A dot (state) or an icon, never both. */
export function Pill({
  tone = 'neutral',
  dot = false,
  spin = false,
  icon,
  title,
  children,
}: {
  tone?: Tone
  dot?: boolean
  spin?: boolean
  icon?: IconName
  title?: string
  children: ReactNode
}) {
  return (
    <span className={`${r.badge} ${tone === 'neutral' ? '' : r[tone]}`} title={title}>
      {spin ? <span className={r.spin} aria-hidden="true" /> : dot ? <i className={r.dot} aria-hidden="true" /> : icon && <Icon name={icon} size={14} />}
      {children}
    </span>
  )
}

export const Spin = () => <span className={r.spin} aria-hidden="true" />

/** Coloured initial instead of a favicon: no request leaves for a third party. */
export function Fav({ domain, large = false }: { domain: string; large?: boolean }) {
  return (
    <span className={`${r.fav} ${large ? r.favLg : ''}`} style={{ '--h': hueOf(domain) } as CSSProperties} aria-hidden="true">
      {domain.charAt(0)}
    </span>
  )
}

export interface Choice<T extends string> {
  value: T
  title: string
  icon: IconName
  description: string
  meta?: ReactNode
}

/** Big option cards: radios (one choice) or checkboxes (several), with a tick on the chosen ones. */
export function ChoiceCards<T extends string>({
  name,
  labelledBy,
  type,
  value,
  options,
  onChange,
}: {
  name: string
  labelledBy: string
  type: 'radio' | 'checkbox'
  value: readonly T[]
  options: Choice<T>[]
  onChange: (next: T[]) => void
}) {
  return (
    <div className={r.three} role={type === 'radio' ? 'radiogroup' : 'group'} aria-labelledby={labelledBy}>
      {options.map((o) => {
        const on = value.includes(o.value)
        return (
          <label key={o.value} className={r.choice}>
            <input
              type={type}
              name={name}
              value={o.value}
              checked={on}
              onChange={() => {
                onChange(type === 'radio' ? [o.value] : on ? value.filter((v) => v !== o.value) : [...value, o.value])
              }}
            />
            <span className={r.choiceBox}>
              <span className={r.choiceTitle}>
                <Icon name={o.icon} />
                {o.title}
                <Icon name="check" size={16} className={`${r.tick} ${on ? r.tickOn : ''}`} />
              </span>
              <span className={r.choiceDesc}>{o.description}</span>
              {o.meta && <span className={r.choiceMeta}>{o.meta}</span>}
            </span>
          </label>
        )
      })}
    </div>
  )
}

interface Look {
  icon?: IconName
  variant?: 'primary' | 'secondary' | 'ghost'
  size?: 'sm' | 'md'
  children: ReactNode
}

const look = ({ variant = 'secondary', size = 'sm' }: Look) => [b.btn, b[variant], b[size], r.linkBtn].join(' ')

/** A router link that looks like a Button. */
export function LinkButton({ to, icon, children, ...rest }: Look & { to: string }) {
  return (
    <Link className={look({ ...rest, children })} to={to}>
      {icon && <Icon name={icon} size={16} />}
      {children}
    </Link>
  )
}

/** A link out of the console, in a new tab, that looks like a Button. */
export function ExternalButton({ href, icon, children, ...rest }: Look & { href: string }) {
  const { t } = useTranslation()
  return (
    <a className={look({ ...rest, children })} href={href} target="_blank" rel="noopener noreferrer">
      {icon && <Icon name={icon} size={16} />}
      {children}
      <span className="sr-only"> {t('common.newTab')}</span>
    </a>
  )
}
