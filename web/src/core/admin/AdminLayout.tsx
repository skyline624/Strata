import { useTranslation } from 'react-i18next'
import { NavLink, Outlet } from 'react-router'
import { PageHeader } from '../../ui/PageHeader'
import s from './Admin.module.css'

const TABS = ['accounts', 'keys', 'profiles', 'modules', 'models'] as const

export function AdminLayout() {
  const { t } = useTranslation()
  return (
    <>
      <PageHeader title={t('admin.title')} description={t('admin.subtitle')} />
      <nav aria-label={t('admin.sections')} className={s.tabs}>
        {TABS.map((tab) => (
          <NavLink key={tab} to={`/admin/${tab}`} className={s.tab}>
            {t(`admin.tabs.${tab}`)}
          </NavLink>
        ))}
      </nav>
      <div className={s.section}>
        <Outlet />
      </div>
    </>
  )
}
