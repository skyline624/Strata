import { useTranslation } from 'react-i18next'
import { NavLink, Outlet } from 'react-router'
import { PageHeader } from '../../ui/PageHeader'
import s from './Audio.module.css'

const TABS = ['transcriptions', 'persons', 'voices', 'speech'] as const

/** Layout of the Audio module: header + tabs, the active tab renders in the outlet. */
export function AudioPage() {
  const { t } = useTranslation()
  return (
    <>
      <PageHeader title={t('modules.audio.name')} description={t('modules.audio.desc')} />
      <nav aria-label={t('audio.sections')} className={s.tabs}>
        {TABS.map((tab) => (
          <NavLink key={tab} to={`/audio/${tab}`} className={s.tab}>
            {t(`audio.tabs.${tab}`)}
          </NavLink>
        ))}
      </nav>
      <div className={s.section}>
        <Outlet />
      </div>
    </>
  )
}
