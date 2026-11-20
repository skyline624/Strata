import { useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { NavLink, Outlet, useLocation } from 'react-router'
import { Icon, type IconName } from '../../ui/Icon'
import s from './Studio.module.css'

export interface StudioTab {
  /** Route segment under the module, and key of the strings (`<module>.spaces.<key>`). */
  key: string
  icon: IconName
  count?: number
}

interface Props<C> {
  module: 'video' | 'image' | '3d'
  tabs: StudioTab[]
  /** Pill at the right of the tabs while something runs. */
  activity?: { text: string; to: string } | null
  /** Shared with the pages through useOutletContext(). */
  context: C
}

/** Header + tabs of a studio module; the active space renders in the outlet. */
export function StudioLayout<C>({ module, tabs, activity, context }: Props<C>) {
  const { t } = useTranslation()
  const { pathname } = useLocation()
  const active = tabs.find((x) => pathname.startsWith(`/${module}/${x.key}`))?.key ?? tabs[0]?.key ?? ''
  const heading = useRef<HTMLHeadingElement>(null)
  const previous = useRef(active)

  // Moving to another space puts the focus on its title, like a page change.
  useEffect(() => {
    if (previous.current !== active) {
      previous.current = active
      heading.current?.focus({ preventScroll: true })
    }
    document.title = `${t(`${module}.spaces.${active}.title`)} · ${t(`modules.${module}.name`)} · ${t('app.name')}`
  }, [active, module, t])

  return (
    <>
      <header className={s.pagehead}>
        <p className={s.eyebrow}>{t(`modules.${module}.name`)}</p>
        <h1 ref={heading} tabIndex={-1}>
          {t(`${module}.spaces.${active}.title`)}
        </h1>
        <p className={s.lead}>{t(`${module}.spaces.${active}.lead`)}</p>
      </header>
      <nav className={s.subnav} aria-label={t('studio.spaces', { name: t(`modules.${module}.name`) })}>
        {tabs.map((x) => (
          <NavLink key={x.key} to={`/${module}/${x.key}`} className={s.tab}>
            <Icon name={x.icon} />
            {t(`${module}.spaces.${x.key}.title`)}
            {x.count !== undefined && <span className={s.count}>{x.count}</span>}
          </NavLink>
        ))}
        {activity && (
          <NavLink to={activity.to} className={s.activity}>
            <span className={s.spinner} aria-hidden="true" />
            <span>{activity.text}</span>
          </NavLink>
        )}
      </nav>
      <Outlet context={context} />
    </>
  )
}
