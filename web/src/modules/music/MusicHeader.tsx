import { useEffect, useRef, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, NavLink } from 'react-router'
import { Icon } from '../../ui/Icon'
import s from '../media/Studio.module.css'
import { isActive, usePlaylists } from './api'
import { songActive, useSongs } from './songs-api'
import m from './Music.module.css'

// The first page of a visit keeps the focus where the browser put it; later ones move it to their title.
let visited = false

interface Props {
  title: string
  lead: string
  /** Crumb above the title: a link back and the actions of the page. */
  back?: { to: string; label: string }
  actions?: ReactNode
}

/** Title, tabs of the module and the "something runs" pill, shared by every page of Music. */
export function MusicHeader({ title, lead, back, actions }: Props) {
  const { t } = useTranslation()
  const heading = useRef<HTMLHeadingElement>(null)
  const playlists = usePlaylists()
  const songs = useSongs()
  const makingSong = songs.data?.some(songActive) ?? false
  const running = playlists.data?.find((p) => p.state === 'running')

  useEffect(() => {
    if (visited) heading.current?.focus({ preventScroll: true })
    visited = true
  }, [])
  useEffect(() => {
    document.title = `${title} · ${t('modules.music.name')} · ${t('app.name')}`
  }, [title, t])

  const what = running
    ? isActive(running.assembly.job)
      ? 'composing'
      : isActive(running.publication.video)
        ? 'rendering'
        : 'drafting'
    : null
  const to = running ? `/music/playlists/${running.id}?step=${what === 'composing' ? 'recomposer' : what === 'rendering' ? 'publication' : 'morceaux'}` : ''

  return (
    <>
      <header className={s.pagehead}>
        {back && (
          <div className={m.crumb}>
            <Link className={m.back} to={back.to}>
              <Icon name="back" size={16} />
              {back.label}
            </Link>
            {actions && <div className={m.acts}>{actions}</div>}
          </div>
        )}
        <p className={s.eyebrow}>{t('modules.music.name')}</p>
        <h1 ref={heading} tabIndex={-1}>
          {title}
        </h1>
        {lead && <p className={s.lead}>{lead}</p>}
      </header>
      <nav className={s.subnav} aria-label={t('studio.spaces', { name: t('modules.music.name') })}>
        <NavLink to="/music/playlists" className={s.tab}>
          <Icon name="list" />
          {t('music.spaces.playlists.title')}
          {playlists.data && <span className={s.count}>{playlists.data.length}</span>}
        </NavLink>
        <NavLink to="/music/create" className={s.tab}>
          <Icon name="sparkle" />
          {t('music.spaces.create.title')}
        </NavLink>
        <span className={`${s.tab} ${m.tabOff}`} aria-disabled="true" title={t('music.soonHelp')}>
          <Icon name="headphones" />
          {t('music.spaces.listen.title')}
          <span className={m.soonBadge}>{t('music.soonBadge')}</span>
        </span>
        {running && what && (
          <NavLink to={to} className={s.activity}>
            <span className={s.spinner} aria-hidden="true" />
            <span>{t(`music.activity.${what}`)}</span>
          </NavLink>
        )}
        {makingSong && !(running && what) && (
          <NavLink to="/music/create" className={s.activity}>
            <span className={s.spinner} aria-hidden="true" />
            <span>{t('music.activity.song')}</span>
          </NavLink>
        )}
      </nav>
    </>
  )
}
