import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { ConfirmDialog, type Confirm } from '../audio/ConfirmDialog'
import { mediaUrl } from '../media/api'
import { when } from '../media/util'
import s from '../media/Studio.module.css'
import { useDeletePlaylist, usePlaylists, type Playlist } from './api'
import { Cover } from './Cover'
import { LinkButton } from './LinkButton'
import { MusicHeader } from './MusicHeader'
import m from './Music.module.css'
import { progressOf, sourceTitle, STEPS } from './util'

type Filter = 'all' | 'prep' | 'done'

/** Sub-steps dots of a card: done in green, current in accent. */
export function StepDots({ playlist }: { playlist: Playlist }) {
  const { t } = useTranslation()
  const p = progressOf(playlist)
  return (
    <ol className={`${s.steps} ${m.stepsThree}`} aria-label={t('music.list.progress')}>
      {STEPS.map((k, i) => (
        <li key={k} className={p.done[i] ? s.stepDone : p.current === i + 1 ? s.stepNow : ''}>
          {t(`music.steps.${k}`)}
        </li>
      ))}
    </ol>
  )
}

function PlaylistCard({ playlist, onDelete }: { playlist: Playlist; onDelete: () => void }) {
  const { t, i18n } = useTranslation()
  const p = progressOf(playlist)
  const thumb = playlist.publication.thumbnail.mediaId
  const title = sourceTitle(playlist.source)
  const busy = p.label === 'composing' || p.label === 'rendering'
  return (
    <li>
      <article className={`${s.card} ${m.pcard}`} aria-labelledby={`pl-${playlist.id}`}>
        <div className={s.th}>
          <Cover seed={playlist.name} image={thumb ? mediaUrl(thumb) : null} />
          <span className={`${s.pill} ${s.pillBr}`}>
            <Icon name="music" />
            {playlist.trackCount > 0 ? t('music.list.tracks', { count: playlist.trackCount }) : t('music.list.noTrack')}
          </span>
          <button type="button" className={m.cardx} onClick={onDelete} aria-label={t('music.list.deleteAria', { name: playlist.name })}>
            <Icon name="trash" size={16} />
          </button>
        </div>
        <div className={m.pbody}>
          <h3 id={`pl-${playlist.id}`}>
            <Link to={`/music/playlists/${playlist.id}?step=${STEPS[p.current - 1] ?? 'morceaux'}`}>{playlist.name}</Link>
          </h3>
          <p className={m.src}>{title || <em>{t('music.list.noSource')}</em>}</p>
          <div className={m.cardRow}>
            <Badge tone={p.tone}>
              {busy && <span className={`${s.spinner} ${m.tinySpin}`} aria-hidden="true" />}
              {t(`music.status.${p.label}`)}
            </Badge>
            <span className={m.when}>{when(playlist.updatedAt, i18n.language)}</span>
          </div>
          <StepDots playlist={playlist} />
        </div>
      </article>
    </li>
  )
}

/** `/music/playlists`: search, filter, cards. */
export function PlaylistsPage() {
  const { t } = useTranslation()
  const toast = useToast()
  const list = usePlaylists()
  const del = useDeletePlaylist()
  const [q, setQ] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const [confirm, setConfirm] = useState<Confirm | null>(null)

  const all = list.data ?? []
  const isDone = (p: Playlist) => p.publication.videoMediaId !== null
  const needle = q.trim().toLowerCase()
  const shown = all.filter(
    (p) =>
      (!needle || `${p.name} ${sourceTitle(p.source)}`.toLowerCase().includes(needle)) &&
      (filter === 'all' || (filter === 'done') === isDone(p)),
  )
  const counts: Record<Filter, number> = { all: all.length, prep: all.filter((p) => !isDone(p)).length, done: all.filter(isDone).length }

  const ask = (p: Playlist) => {
    setConfirm({
      title: t('music.delete.title'),
      body: t('music.delete.body', { name: p.name, tracks: p.trackCount }),
      label: t('music.delete.confirm'),
      run: async () => {
        await del.mutateAsync(p.id)
        toast.show(t('music.delete.done', { name: p.name }), 'ok')
      },
    })
  }

  return (
    <>
      <MusicHeader title={t('music.spaces.playlists.title')} lead={t('music.spaces.playlists.lead')} />
      {list.isPending ? (
        <SkeletonRows count={3} label={t('common.loading')} />
      ) : list.isError ? (
        <Notice tone="danger" alert title={t('common.brainUnreachable')}>
          {errorMessage(list.error, t('common.brainUnreachableHelp'))}
        </Notice>
      ) : all.length === 0 ? (
        <section className={`${s.card} ${m.bigEmpty}`} aria-labelledby="music-empty">
          <div className={m.bigEmptyText}>
            <div>
              <h2 id="music-empty">{t('music.empty.title')}</h2>
              <p className={s.lead}>{t('music.empty.lead')}</p>
            </div>
            <ol>
              {(['import', 'keep', 'publish'] as const).map((k) => (
                <li key={k}>
                  <span>{t(`music.empty.${k}`)}</span>
                </li>
              ))}
            </ol>
            <LinkButton to="/music/playlists/new" icon="plus" size="lg">
              {t('music.empty.cta')}
            </LinkButton>
          </div>
          <div className={m.art} aria-hidden="true">
            <Cover seed="music" />
          </div>
        </section>
      ) : (
        <>
          <div className={s.toolbar}>
            <div className={s.search}>
              <Icon name="search" />
              <input
                className={s.input}
                type="search"
                aria-label={t('music.list.search')}
                placeholder={t('music.list.searchPlaceholder')}
                value={q}
                onChange={(e) => {
                  setQ(e.target.value)
                }}
              />
            </div>
            <div className={s.chips} role="group" aria-label={t('music.list.filter')}>
              {(['all', 'prep', 'done'] as const).map((k) => (
                <button key={k} type="button" className={s.chip} aria-pressed={filter === k} onClick={() => { setFilter(k) }}>
                  {t(`music.list.filters.${k}`)} <small>{counts[k]}</small>
                </button>
              ))}
            </div>
            <span className={s.spacer} />
            <LinkButton to="/music/playlists/new" icon="plus">
              {t('music.list.new')}
            </LinkButton>
          </div>
          {shown.length === 0 ? (
            <EmptyState
              icon="search"
              title={t('music.list.noResult')}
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
              {t('music.list.noResultHelp')}
            </EmptyState>
          ) : (
            <ul className={m.pgrid}>
              <li>
                <Link className={`${s.card} ${m.pcard} ${m.pnew}`} to="/music/playlists/new">
                  <span className={m.pnewIco}>
                    <Icon name="plus" size={22} />
                  </span>
                  <b>{t('music.list.newCard')}</b>
                  <span className={m.pnewDesc}>{t('music.list.newCardHelp')}</span>
                </Link>
              </li>
              {shown.map((p) => (
                <PlaylistCard
                  key={p.id}
                  playlist={p}
                  onDelete={() => {
                    ask(p)
                  }}
                />
              ))}
            </ul>
          )}
        </>
      )}
      <ConfirmDialog
        target={confirm}
        onClose={() => {
          setConfirm(null)
        }}
      />
    </>
  )
}
