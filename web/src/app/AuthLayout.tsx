import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { LangSwitch, ThemeSwitch } from './Switchers'
import s from './AuthLayout.module.css'

/** Frame for pages shown before the console proper: login and setup. */
export function AuthLayout({ children, wide = false }: { children: ReactNode; wide?: boolean }) {
  const { t } = useTranslation()
  return (
    <div className={s.page}>
      <header className={s.bar}>
        <span className={s.brand}>
          <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true">
            <rect width="32" height="32" rx="8" fill="var(--accent)" />
            <path d="M8 21V11m5 10V8m5 13v-7m5 7V12" stroke="var(--accent-fg)" strokeWidth="2.4" strokeLinecap="round" fill="none" />
          </svg>
          {t('app.name')}
        </span>
        <span className={s.prefs}>
          <ThemeSwitch />
          <LangSwitch />
        </span>
      </header>
      <main className={`${s.main} ${wide ? s.wide : ''}`}>{children}</main>
    </div>
  )
}
