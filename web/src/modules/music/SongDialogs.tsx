import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Dialog } from '../../ui/Dialog'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import s from '../media/Studio.module.css'
import { mediaUrl } from '../media/api'
import { abcFacts } from './abc'
import { usePlaylists } from './api'
import { Cover } from './Cover'
import { LinkButton } from './LinkButton'
import { removeTrack, useAddSongToPlaylist, type Song } from './songs-api'
import { Staff } from './Staff'
import { useCopy } from './useCopy'
import c from './Songs.module.css'

/** Lists the playlists of the account; a click adds the song at the end as a new track (with an undo). */
export function PlaylistDialog({ song, title, onClose }: { song: Song | null; title: string; onClose: () => void }) {
  const { t } = useTranslation()
  const toast = useToast()
  const lists = usePlaylists()
  const add = useAddSongToPlaylist()
  const all = lists.data ?? []

  return (
    <Dialog open={song !== null} onClose={onClose} title={t('music.song.pl.title')}>
      {lists.isPending ? (
        <SkeletonRows count={2} label={t('common.loading')} />
      ) : all.length === 0 ? (
        <EmptyState icon="list" title={t('music.song.pl.none')} action={<LinkButton to="/music/playlists/new" variant="secondary">{t('music.song.pl.create')}</LinkButton>}>
          {t('music.song.pl.noneHelp')}
        </EmptyState>
      ) : (
        <>
          <p className={s.muted}>{t('music.song.pl.pick', { title })}</p>
          <ul className={c.plist}>
            {all.map((p) => (
              <li key={p.id}>
                <button
                  type="button"
                  disabled={add.isPending}
                  onClick={() => {
                    if (!song) return
                    add.mutate(
                      { playlistId: p.id, songId: song.id, title },
                      {
                        onSuccess: (tracks) => {
                          const track = tracks[tracks.length - 1]
                          onClose()
                          toast.show(t('music.song.pl.added', { title, name: p.name }), 'ok', {
                            label: t('music.undo'),
                            run: () => {
                              if (track) void removeTrack(p.id, track.id).then(() => lists.refetch())
                            },
                          })
                        },
                      },
                    )
                  }}
                >
                  <span className={c.plCover}>
                    <Cover seed={p.name} image={p.publication.thumbnail.mediaId ? mediaUrl(p.publication.thumbnail.mediaId) : null} />
                  </span>
                  <span>
                    <b>{p.name}</b>
                    <small>{t('music.list.tracks', { count: p.trackCount })}</small>
                  </span>
                  <Icon name="plus" />
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
      {add.isError && (
        <Notice tone="danger" alert>
          {errorMessage(add.error, t('music.song.pl.failed'))}
        </Notice>
      )}
    </Dialog>
  )
}

/** The ABC score of a song: facts, simplified staff, the text, and "use this score" for the next song. */
export function ScoreDialog({ song, title, onClose, onUse }: { song: Song | null; title: string; onClose: () => void; onUse: (abc: string) => void }) {
  const { t } = useTranslation()
  const copy = useCopy()
  const abc = song?.abcScore ?? ''
  const facts = abcFacts(abc)
  return (
    <Dialog
      open={song !== null}
      onClose={onClose}
      title={t('music.song.scoreDlg.title', { title })}
      footer={
        <>
          <Button
            icon="copy"
            onClick={() => {
              copy(abc, t('music.song.scoreDlg.copyWhat'))
            }}
          >
            {t('music.song.scoreDlg.copy')}
          </Button>
          <Button
            variant="primary"
            onClick={() => {
              onUse(abc)
            }}
          >
            {t('music.song.scoreDlg.use')}
          </Button>
        </>
      }
    >
      {facts && (
        <div className={c.abcmeta}>
          {facts.meter && <Badge>{facts.meter}</Badge>}
          {facts.tempo && <Badge>♩ = {facts.tempo}</Badge>}
          <Badge>{t('music.song.abc.bars', { count: facts.bars })}</Badge>
        </div>
      )}
      <Staff src={abc} />
      <details className={s.plain}>
        <summary>{t('music.song.scoreDlg.text')}</summary>
        <pre className={c.rawbox} tabIndex={0}>
          {abc}
        </pre>
      </details>
      <p className={s.hint}>{t('music.song.scoreDlg.hint')}</p>
    </Dialog>
  )
}
