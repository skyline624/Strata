import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import s from '../media/Studio.module.css'
import { mediaUrl } from '../media/api'
import { DownloadLink } from './LinkButton'
import { fileNameOf } from './lyrics'
import type { Song } from './songs-api'

export interface SongHandlers {
  reuse: (song: Song) => void
  vary: (song: Song) => void
  toPlaylist: (song: Song) => void
  showScore: (song: Song) => void
  remove?: (song: Song) => void
  /** A generation is running: Vary waits. */
  busy: boolean
}

/**
 * What can be done with a finished song: reuse its settings, vary it, put it in a playlist, download it, read its score.
 * `row` is the compact form of the library, `result` the one under the result player.
 */
export function SongActions({ song, title, h, variant }: { song: Song; title: string; h: SongHandlers; variant: 'row' | 'result' }) {
  const { t } = useTranslation()
  const row = variant === 'row'
  const size = row ? 'sm' : 'md'
  const ready = song.state === 'Succeeded' && song.mediaId !== null
  const score = song.abcScore !== null && song.abcScore.trim() !== ''
  return (
    <>
      <Button size={size} variant={row ? 'secondary' : 'primary'} icon="refresh" onClick={() => { h.reuse(song) }}>
        {t('music.song.act.reuse')}
      </Button>
      <Button size={size} icon="dice" disabled={h.busy} onClick={() => { h.vary(song) }}>
        {t('music.song.act.vary')}
      </Button>
      {ready && (
        <Button size={size} icon="list" onClick={() => { h.toPlaylist(song) }}>
          {row ? t('music.song.act.playlistShort') : t('music.song.act.playlist')}
        </Button>
      )}
      {ready && !row && song.mediaId && (
        <DownloadLink href={mediaUrl(song.mediaId)} fileName={fileNameOf(title)}>
          {t('music.song.act.download')}
        </DownloadLink>
      )}
      {score && !row && (
        <Button variant="ghost" icon="sheet" onClick={() => { h.showScore(song) }}>
          {t('music.song.act.score')}
        </Button>
      )}
      {row && score && (
        <button type="button" className={s.iconbtn} aria-label={t('music.song.act.scoreOf', { title })} onClick={() => { h.showScore(song) }}>
          <Icon name="sheet" />
        </button>
      )}
      {row && ready && song.mediaId && (
        <a className={s.iconbtn} href={mediaUrl(song.mediaId)} download={fileNameOf(title)} aria-label={t('music.song.act.downloadOf', { title })}>
          <Icon name="download" size={16} />
        </a>
      )}
      {row && h.remove && (
        <button type="button" className={s.iconbtn} aria-label={t('music.song.act.deleteOf', { title })} onClick={() => { h.remove?.(song) }}>
          <Icon name="trash" />
        </button>
      )}
    </>
  )
}
