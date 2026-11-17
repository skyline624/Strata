import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { useMe } from '../../api/queries'
import { Notice } from '../../ui/Notice'
import { browserState, failedEngines, isActive, llmState, searxState, useResearches, useSearchHealth } from './api'
import { LinkButton } from './bits'
import r from './Search.module.css'

/** What is wrong with the companions, for the page that needs them. */
export function ServiceNotices({ where }: { where: 'ask' | 'raw' | 'read' }) {
  const { t } = useTranslation()
  const admin = useMe().data?.role === 'Admin'
  const health = useSearchHealth().data
  const running = useResearches().data?.filter((x) => isActive(x.state)) ?? []
  if (!health) return null

  const services = admin && (
    <LinkButton to="/search/settings" size="sm">
      {t('search.notice.seeServices')}
    </LinkButton>
  )
  const sx = searxState(health)
  const notes: ReactNode[] = []
  if (where !== 'read') {
    if (sx === 'down')
      notes.push(
        <Notice key="sx-down" tone="danger" alert title={t('search.notice.sxDown.title')}>
          {t('search.notice.sxDown.text')} {admin ? t('search.notice.sxDown.admin') : t('search.notice.sxDown.user')} {t('search.notice.sxDown.readStill')}
          <div className={r.noteActions}>
            <LinkButton to="/search/read">{t('search.tabs.read')}</LinkButton>
            {services}
          </div>
        </Notice>,
      )
    else if (sx === 'degraded')
      notes.push(
        <Notice key="sx-deg" tone="warn" title={t('search.notice.sxDegraded.title')}>
          {t('search.notice.sxDegraded.text', { names: failedEngines(health).join(', ') })}
          {services && <div className={r.noteActions}>{services}</div>}
        </Notice>,
      )
  }
  const llm = llmState(health)
  if (where === 'ask' && llm === 'down')
    notes.push(
      <Notice key="llm-down" tone="danger" alert title={t('search.notice.llmDown.title')}>
        {t('search.notice.llmDown.text')}
      </Notice>,
    )
  else if (where === 'ask' && (llm === 'loading' || llm === 'idle'))
    notes.push(
      <Notice key="llm" tone="warn" title={t(`search.notice.llmLoading.title.${llm}`)}>
        {t('search.notice.llmLoading.text')}
      </Notice>,
    )
  if (where === 'ask' && running.length > 0)
    notes.push(
      <Notice key="busy" tone="info" title={t('search.notice.busy.title', { count: running.length })}>
        {t('search.notice.busy.text', { question: (running[0]?.question ?? '').slice(0, 70) })}
        <div className={r.noteActions}>
          <LinkButton to={`/search/ask/${running[0]?.id ?? ''}`}>{t('search.notice.busy.open')}</LinkButton>
        </div>
      </Notice>,
    )
  if (where !== 'raw' && browserState(health) !== 'ok')
    notes.push(
      <Notice key="br" tone="info" title={t(`search.notice.browser.${browserState(health)}.title`)}>
        {t('search.notice.browser.text')}
        {services && <div className={r.noteActions}>{services}</div>}
      </Notice>,
    )
  return notes.length > 0 ? <div className={r.notices}>{notes}</div> : null
}
