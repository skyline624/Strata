import { useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, NavLink, useParams } from 'react-router'
import { useMe, useTask, useTaskLive } from '../../api/queries'
import { Icon } from '../../ui/Icon'
import s from '../media/Studio.module.css'
import { browserState, isActive, llmState, searxState, torState, useResearches, useSearchHealth } from './api'
import { Pill, type Tone } from './bits'
import { parseStage } from './stage'
import r from './Search.module.css'

// The first page of a visit keeps the focus where the browser put it; later ones move it to their title.
let visited = false

/** "Recherche en cours · lecture 3/10". */
function ActivityPill({ id, taskId }: { id: string; taskId: string }) {
  const { t } = useTranslation()
  const { id: openId } = useParams()
  const task = useTask(taskId)
  useTaskLive(taskId, true)
  if (openId === id) return null
  const stage = parseStage(task.data?.stage)
  const label =
    task.data?.state === 'Queued'
      ? t('search.activity.waiting')
      : stage
        ? stage.key === 'read' && stage.n !== null && stage.total !== null
          ? t('search.stage.readN', { n: stage.n, total: stage.total })
          : t(`search.stage.${stage.key}`)
        : null
  return (
    <NavLink to={`/search/ask/${id}`} className={s.activity}>
      <span className={s.spinner} aria-hidden="true" />
      <span>{label ? t('search.activity.running', { stage: label }) : t('search.activity.runningPlain')}</span>
    </NavLink>
  )
}

interface Props {
  title: string
  lead?: string
  /** A result page: link back to the question, and "Recherche · Réponse" above the title. */
  answer?: boolean
}

/** Title, services state, tabs and the "a research is running" pill, shared by every page of Search. */
export function SearchHeader({ title, lead, answer = false }: Props) {
  const { t } = useTranslation()
  const heading = useRef<HTMLHeadingElement>(null)
  const admin = useMe().data?.role === 'Admin'
  const health = useSearchHealth().data
  const researches = useResearches().data
  const running = researches?.find((x) => isActive(x.state))

  useEffect(() => {
    if (visited) heading.current?.focus({ preventScroll: true })
    visited = true
  }, [])
  useEffect(() => {
    document.title = `${title} · ${t('modules.search.name')} · ${t('app.name')}`
  }, [title, t])

  const service = (key: string, state: string, tone: Tone) => {
    const text = `${t(`search.health.${key}`)} : ${t(`search.health.state.${state}`)}`
    return admin ? (
      <Link key={key} to="/search/settings" className={`${r.badge} ${tone === 'neutral' ? '' : r[tone]}`} title={t('search.health.see')}>
        <i className={r.dot} aria-hidden="true" />
        {text}
      </Link>
    ) : (
      <Pill key={key} tone={tone} dot>
        {text}
      </Pill>
    )
  }

  return (
    <>
      <header className={`${s.pagehead} ${r.headSplit}`}>
        <div className={r.headMain}>
          {answer && (
            <div className={r.crumb}>
              <Link to="/search/ask">
                <Icon name="back" size={16} />
                {t('search.answer.new')}
              </Link>
            </div>
          )}
          <h1 ref={heading} tabIndex={-1}>
            {title}
          </h1>
          {lead && <p className={s.lead}>{lead}</p>}
        </div>
        {health && (
          <div className={r.health} role="group" aria-label={t('search.health.group')}>
            {service('searxng', searxState(health), searxState(health) === 'ok' ? 'ok' : searxState(health) === 'degraded' ? 'warn' : 'danger')}
            {service('browser', browserState(health), browserState(health) === 'ok' ? 'ok' : 'warn')}
            {service('llm', llmState(health), llmState(health) === 'ready' ? 'ok' : llmState(health) === 'idle' ? 'neutral' : llmState(health) === 'loading' ? 'warn' : 'danger')}
            {health.tor?.configured && service('tor', torState(health), torState(health) === 'ok' ? 'ok' : 'warn')}
          </div>
        )}
      </header>
      <nav className={s.subnav} aria-label={t('studio.spaces', { name: t('modules.search.name') })}>
        <NavLink to="/search/ask" className={s.tab}>
          <Icon name="search" />
          {t('search.tabs.ask')}
        </NavLink>
        <NavLink to="/search/history" className={s.tab}>
          <Icon name="history" />
          {t('search.tabs.history')}
          {researches && <span className={s.count}>{researches.length}</span>}
        </NavLink>
        <NavLink to="/search/raw" className={s.tab}>
          <Icon name="list" />
          {t('search.tabs.raw')}
        </NavLink>
        <NavLink to="/search/read" className={s.tab}>
          <Icon name="file" />
          {t('search.tabs.read')}
        </NavLink>
        {admin && (
          <NavLink to="/search/settings" className={s.tab}>
            <Icon name="sliders" />
            {t('search.tabs.settings')}
            <span className={r.adminTag}>{t('search.tabs.admin')}</span>
          </NavLink>
        )}
        {running && <ActivityPill id={running.id} taskId={running.taskId} />}
      </nav>
    </>
  )
}
