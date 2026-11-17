import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router'
import { useLogout, useMe } from '../api/queries'
import { Icon, type IconName } from '../ui/Icon'
import { LangSwitch, ThemeSwitch } from './Switchers'
import s from './Shell.module.css'

interface NavItem {
  to: string
  label: string
  icon: IconName
  end?: boolean
  soon?: boolean
}

export function Shell() {
  const { t } = useTranslation()
  const me = useMe().data
  const logout = useLogout()
  const navigate = useNavigate()
  const location = useLocation()
  // The drawer is open for one page only: navigating closes it.
  const [openAt, setOpenAt] = useState<string | null>(null)
  const open = openAt === location.pathname

  const main: NavItem[] = [
    { to: '/', label: t('nav.dashboard'), icon: 'dashboard', end: true },
    { to: '/tasks', label: t('nav.tasks'), icon: 'tasks' },
    { to: '/integrations', label: t('nav.integrations'), icon: 'key' },
  ]
  const modules: NavItem[] = [
    { to: '/llm', label: t('nav.llm'), icon: 'chat' },
    { to: '/audio', label: t('nav.audio'), icon: 'audio' },
    { to: '/video', label: t('nav.video'), icon: 'film' },
    { to: '/image', label: t('nav.image'), icon: 'image' },
    { to: '/music', label: t('nav.music'), icon: 'music' },
    { to: '/search', label: t('nav.search'), icon: 'search' },
    ...(me?.role === 'Admin' ? [{ to: '/mockups/osint.html', label: t('nav.osintPreview'), icon: 'shield' as const }] : []),
  ]
  const admin: NavItem[] = me?.role === 'Admin' ? [{ to: '/admin', label: t('nav.admin'), icon: 'admin' }] : []

  const renderItems = (items: NavItem[]) =>
    items.map((i) => (
      <li key={i.to}>
        <NavLink to={i.to} reloadDocument={i.to.endsWith('.html')} end={i.end ?? false} className={s.link}>
          <Icon name={i.icon} />
          <span>{i.label}</span>
          {i.soon && <span className={s.soon}>{t('common.soon')}</span>}
        </NavLink>
      </li>
    ))

  return (
    <div className={s.shell}>
      <a className={s.skip} href="#main">
        {t('nav.skip')}
      </a>
      <header className={s.topbar}>
        <button
          type="button"
          className={s.menuBtn}
          aria-expanded={open}
          aria-controls="sidebar"
          aria-label={t('nav.menu')}
          onClick={() => {
            setOpenAt(open ? null : location.pathname)
          }}
        >
          <Icon name="menu" size={20} />
        </button>
        <span className={s.brand}>{t('app.name')}</span>
      </header>

      {open && (
        <div
          className={s.scrim}
          aria-hidden="true"
          onClick={() => {
            setOpenAt(null)
          }}
        />
      )}

      <aside id="sidebar" className={`${s.sidebar} ${open ? s.open : ''}`}>
        <div className={s.logo}>
          <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true">
            <rect width="32" height="32" rx="8" fill="var(--accent)" />
            <path d="M8 21V11m5 10V8m5 13v-7m5 7V12" stroke="var(--accent-fg)" strokeWidth="2.4" strokeLinecap="round" fill="none" />
          </svg>
          <span>{t('app.name')}</span>
        </div>
        <nav aria-label={t('nav.main')} className={s.nav}>
          <ul>{renderItems(main)}</ul>
          <p className={s.group}>{t('nav.modules')}</p>
          <ul>{renderItems(modules)}</ul>
          {admin.length > 0 && (
            <>
              <p className={s.group}>{t('nav.system')}</p>
              <ul>{renderItems(admin)}</ul>
            </>
          )}
        </nav>
        <div className={s.foot}>
          <div className={s.prefs}>
            <ThemeSwitch />
            <LangSwitch />
          </div>
          <div className={s.user}>
            <span className={s.userName} title={me?.userName}>
              {me?.userName}
            </span>
            <button
              type="button"
              className={s.logout}
              onClick={() => {
                logout.mutate(undefined, {
                  onSettled: () => {
                    void navigate('/login')
                  },
                })
              }}
            >
              <Icon name="logout" size={16} />
              {t('auth.logout')}
            </button>
          </div>
        </div>
      </aside>

      <main id="main" className={s.main} tabIndex={-1}>
        <div className={s.content}>
          <Outlet />
        </div>
      </main>
    </div>
  )
}
