import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import s from '../media/Studio.module.css'
import { when } from '../media/util'
import { Cover } from './Cover'
import { presetOf, songTitle } from './lyrics'
import { Player } from './Player'
import { SongActions, type SongHandlers } from './SongActions'
import { songActive, type Song } from './songs-api'
import c from './Songs.module.css'

type Filter = 'all' | 'done' | 'running' | 'failed'
const FILTERS: Filter[] = ['all', 'done', 'running', 'failed']
const kindOf = (x: Song): Exclude<Filter, 'all'> => (songActive(x) ? 'running' : x.state === 'Succeeded' ? 'done' : 'failed')

interface Props {
  songs: Song[] | undefined
  pending: boolean
  error: unknown
  handlers: SongHandlers
  /** The song that just finished (its row is highlighted). */
  fresh: string | null
}

/** "Vos chansons": search, state filters, one row per song with its player and actions. */
export function SongLibrary({ songs, pending, error, handlers, fresh }: Props) {
  const { t, i18n } = useTranslation()
  const [q, setQ] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const all = useMemo(() => (songs ?? []).map((x) => ({ song: x, title: songTitle(x, t('music.song.untitled')) })), [songs, t])
  const needle = q.trim().toLowerCase()
  const shown = all.filter(
    ({ song, title }) =>
      (!needle || `${title} ${song.style} ${song.lyrics}`.toLowerCase().includes(needle)) && (filter === 'all' || kindOf(song) === filter),
  )
  const counts = (f: Filter) => (f === 'all' ? all.length : all.filter((x) => kindOf(x.song) === f).length)

  return (
    <section className={c.libsec} aria-labelledby="song-lib-h">
      <div className={`${s.toolbar} ${c.libbar}`}>
        <h2 id="song-lib-h">
          {t('music.song.lib.title')} <span className={c.count}>{all.length}</span>
        </h2>
        <div className={s.search}>
          <Icon name="search" />
          <input
            className={s.input}
            type="search"
            aria-label={t('music.song.lib.search')}
            placeholder={t('music.song.lib.searchPlaceholder')}
            value={q}
            onChange={(e) => {
              setQ(e.target.value)
            }}
          />
        </div>
        <div className={s.chips} role="group" aria-label={t('music.song.lib.filter')}>
          {FILTERS.map((f) => (
            <button
              key={f}
              type="button"
              className={`${s.chip} ${c.chipS}`}
              aria-pressed={filter === f}
              onClick={() => {
                setFilter(f)
              }}
            >
              {t(`music.song.lib.filters.${f}`)} <small>{counts(f)}</small>
            </button>
          ))}
        </div>
      </div>
      {pending ? (
        <SkeletonRows count={3} label={t('common.loading')} />
      ) : error ? (
        <Notice tone="danger" alert title={t('common.brainUnreachable')}>
          {errorMessage(error, t('common.brainUnreachableHelp'))}
        </Notice>
      ) : all.length === 0 ? (
        <EmptyState icon="music" title={t('music.song.lib.empty')}>
          {t('music.song.lib.emptyHelp')}
        </EmptyState>
      ) : shown.length === 0 ? (
        <EmptyState
          icon="search"
          title={t('music.song.lib.noResult')}
          action={
            <Button
              onClick={() => {
                setQ('')
                setFilter('all')
              }}
            >
              {t('music.list.showAll')}
            </Button>
          }
        >
          {t('music.song.lib.noResultHelp')}
        </EmptyState>
      ) : (
        <ul className={c.songs}>
          {shown.map(({ song, title }) => {
            const kind = kindOf(song)
            const preset = presetOf({ steps: song.steps, cot: song.chainOfThought, cfgAuto: song.cfg === null || song.cfg === 1.01 || song.cfg === 1 })
            return (
              <li key={song.id} id={`song-${song.id}`} className={`${s.card} ${c.song} ${fresh === song.id ? c.songFresh : ''}`}>
                <span className={c.songCover}>
                  <Cover seed={song.style} />
                </span>
                <div className={c.songInfo}>
                  <h3>{title}</h3>
                  <p className={c.songStyle} title={song.style}>
                    {song.style}
                  </p>
                  <div className={c.songBadges}>
                    {kind === 'running' && <Badge tone="accent">{t('music.song.lib.running')}</Badge>}
                    {kind === 'failed' && <Badge tone="danger">{song.state === 'Cancelled' ? t('music.song.lib.cancelled') : t('music.song.lib.failed')}</Badge>}
                    <Badge>{preset ? t(`music.song.preset.${preset}.name`) : t('music.song.custom')}</Badge>
                    {song.seed !== null && <Badge>{t('music.song.lib.seed', { seed: song.seed })}</Badge>}
                    {song.parentSongId && <Badge>{t('music.song.lib.variation')}</Badge>}
                    <span className={c.songDate}>{when(song.createdAt, i18n.language)}</span>
                  </div>
                </div>
                <div className={c.songPlayer}>
                  {song.mediaId ? (
                    <Player mediaId={song.mediaId} label={title} seconds={song.durationSeconds} />
                  ) : (
                    <p className={c.songNoAudio} title={song.error ?? undefined}>
                      {kind === 'running' ? t('music.song.lib.noAudioRunning') : t('music.song.lib.noAudioFailed')}
                    </p>
                  )}
                </div>
                <div className={c.songActs}>
                  <SongActions song={song} title={title} h={handlers} variant="row" />
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
