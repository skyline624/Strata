import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { formatBytes } from '../../ui/format'
import { mediaUrl, type MediaItem } from '../media/api'
import { KeyValue, OptionCards, RangeField } from '../media/kit'
import { clock, seconds as secondsText } from '../media/util'
import s from '../media/Studio.module.css'
import { useMediaInfo, type AudioFormat, type PlaylistDetail, type useAssemble } from './api'
import { MobileBar } from './Bits'
import { useCopy } from './useCopy'
import { chaptersOf, chaptersText, maxFade, MAX_TRACKS, parseChapters, timestamp, totalSeconds } from './chapters'
import { LinkButton, DownloadLink } from './LinkButton'
import m from './Music.module.css'
import { Player } from './Player'
import type { StepKey } from './util'

interface Props {
  playlist: PlaylistDetail
  info: Map<string, MediaItem>
  goto: (step: StepKey) => void
  assemble: ReturnType<typeof useAssemble>
  busy: boolean
}

const BYTES_PER_SECOND: Record<AudioFormat, number> = { mp3: 40_000, wav: 192_000 }

/** Step 2: format and fade, a preview of the chapters, and the assembled audio once it exists. */
export function ComposeStep({ playlist, info, goto, assemble, busy }: Props) {
  const { t, i18n } = useTranslation()
  const copy = useCopy()
  const [format, setFormat] = useState<AudioFormat>(playlist.assembly.format)
  const [wanted, setWanted] = useState(playlist.assembly.fadeSeconds)
  const result = useMediaInfo(playlist.assembly.mediaId)

  const kept = playlist.tracks.filter((x) => x.retainedTakeMediaId)
  const known = kept.flatMap((x) => {
    const seconds = info.get(x.retainedTakeMediaId ?? '')?.durationSeconds
    return seconds ? [{ title: x.title, durationSeconds: seconds }] : []
  })
  const durations = known.map((k) => k.durationSeconds)
  const mf = maxFade(durations)
  const fade = Math.min(wanted, mf)
  const chapters = chaptersOf(known, fade)
  const total = totalSeconds(durations, fade)
  const loading = known.length < kept.length
  const tooMany = kept.length > MAX_TRACKS
  const skipped = playlist.tracks.length - kept.length

  if (kept.length === 0) {
    return (
      <div className={s.card}>
        <EmptyState
          icon="music"
          title={t('music.compose.noneTitle')}
          action={
            <LinkButton to={`/music/playlists/${playlist.id}?step=morceaux`}>{t('music.compose.noneBack')}</LinkButton>
          }
        >
          {t('music.compose.noneHelp')}
        </EmptyState>
      </div>
    )
  }

  const a = playlist.assembly
  const chapterLines = playlist.chaptersText.trim() ? playlist.chaptersText.trim().split('\n').length : 0
  const stale = a.mediaId !== null && (a.format !== format || a.fadeSeconds !== fade || chapterLines !== kept.length)
  const start = () => {
    assemble.mutate({ format, fadeSeconds: fade })
  }
  const label = busy ? t('music.compose.running') : a.mediaId ? t('music.compose.again') : t('music.compose.go')
  const fileName = `${playlist.name}.${a.format}`

  return (
    <div className={s.createGrid}>
      <div className={m.stack}>
        {a.mediaId && (
          <section className={`${s.card} ${m.result}`} aria-labelledby="music-result">
            <div className={m.chead}>
              <h2 id="music-result">{t('music.compose.resultTitle')}</h2>
              <Badge tone="ok">{t('music.compose.ready')}</Badge>
            </div>
            {stale && (
              <Notice tone="warn" title={t('music.compose.staleTitle')}>
                {t('music.compose.staleHelp')}
              </Notice>
            )}
            <Player
              big
              mediaId={a.mediaId}
              seconds={result.data?.durationSeconds ?? null}
              label={t('music.compose.playerLabel')}
              marks={parseChapters(playlist.chaptersText)}
            />
            <KeyValue
              rows={[
                [t('music.compose.file'), <span key="file" className={m.mono}>{fileName}</span>],
                [t('music.compose.length'), result.data?.durationSeconds ? timestamp(result.data.durationSeconds) : '—'],
                [t('music.compose.size'), result.data ? formatBytes(result.data.bytes, i18n.language) : '—'],
                [t('music.compose.chapters'), String(chapterLines)],
              ]}
            />
            <div className={s.actions}>
              <DownloadLink variant="primary" href={mediaUrl(a.mediaId)} fileName={fileName}>
                {t('music.compose.download')}
              </DownloadLink>
              <Button
                onClick={() => {
                  goto('publication')
                }}
              >
                {t('music.compose.toPublication')}
                <Icon name="arrow" size={16} />
              </Button>
            </div>
          </section>
        )}
        <form className={`${s.card} ${s.form}`} noValidate autoComplete="off" onSubmit={(e) => { e.preventDefault() }}>
          <section className={s.sec} aria-labelledby="music-fmt">
            <header>
              <h2 id="music-fmt">{t('music.compose.format')}</h2>
            </header>
            <OptionCards
              name="music-format"
              label={t('music.compose.format')}
              value={format}
              onChange={setFormat}
              options={[
                { value: 'mp3', title: t('music.compose.mp3'), icon: 'music', description: t('music.compose.mp3Help') },
                { value: 'wav', title: t('music.compose.wav'), icon: 'audio', description: t('music.compose.wavHelp') },
              ]}
            />
          </section>
          <section className={s.sec} aria-labelledby="music-fade">
            <header>
              <h2 id="music-fade">{t('music.compose.fadeTitle')}</h2>
              <p className={s.sub}>{t('music.compose.fadeHelp')}</p>
            </header>
            <RangeField
              label={t('music.compose.fade')}
              value={fade}
              min={0}
              max={mf}
              step={0.5}
              onChange={setWanted}
              display={fade ? secondsText(fade, i18n.language) : t('music.compose.noFade')}
              hint={t('music.compose.fadeLimit', { max: mf, shortest: durations.length > 0 ? clock(Math.min(...durations)) : '—' })}
            />
          </section>
        </form>
        <section className={`${s.card} ${m.cardPad} ${m.stack}`} aria-labelledby="music-chap">
          <div className={m.chead}>
            <h2 id="music-chap" className={m.h2}>
              {t('music.compose.chaptersTitle')}
            </h2>
            <Button
              size="sm"
              icon="copy"
              disabled={loading}
              onClick={() => {
                copy(chaptersText(chapters), t('music.copyWhat.chapters'))
              }}
            >
              {t('music.copy')}
            </Button>
          </div>
          <div className={m.chapbar} aria-hidden="true">
            {chapters.map((c, i) => (
              <i key={`${c.startSeconds}-${String(i)}`} style={{ flex: c.durationSeconds, '--ch': (hueStep(i) + 275) % 360 } as React.CSSProperties} title={c.title} />
            ))}
          </div>
          <ol className={m.chap} aria-label={t('music.compose.chaptersLabel')}>
            {chapters.map((c, i) => (
              <li key={`${c.startSeconds}-${String(i)}`}>
                <time>{c.timestamp}</time>
                <b>{c.title}</b>
                <span>{clock(c.durationSeconds)}</span>
              </li>
            ))}
          </ol>
          {loading && <p className={s.hint}>{t('music.compose.loadingLengths')}</p>}
          {skipped > 0 && (
            <Notice tone="warn" title={t('music.compose.skipped', { count: skipped })}>
              {t('music.compose.skippedHelp')}
            </Notice>
          )}
          <p className={s.hint}>{t('music.compose.chaptersHint', { total: timestamp(total), fade })}</p>
        </section>
      </div>
      <aside className={`${s.card} ${s.launch}`} aria-labelledby="music-sum">
        <h2 id="music-sum">{t('music.summary')}</h2>
        <KeyValue
          rows={[
            [t('music.compose.sumTracks'), String(kept.length)],
            [t('music.compose.sumLength'), loading ? '…' : timestamp(total)],
            [t('music.compose.sumFormat'), format === 'mp3' ? t('music.compose.mp3') : t('music.compose.wav')],
            [t('music.compose.sumFade'), fade ? secondsText(fade, i18n.language) : t('music.compose.noFade')],
            [t('music.compose.sumSize'), loading ? '…' : `≈ ${formatBytes(total * BYTES_PER_SECOND[format], i18n.language)}`],
          ]}
        />
        <div className={s.est}>
          <div>
            <span className={s.muted} style={{ fontSize: 'var(--text-sm)' }}>
              {t('music.estimate')}
            </span>
            <small>{t('music.cpuOnly')}</small>
          </div>
          <span className={s.estBig}>≈ 1 min</span>
        </div>
        {tooMany && (
          <Notice tone="danger" alert>
            {t('music.compose.tooMany', { max: MAX_TRACKS })}
          </Notice>
        )}
        {assemble.isError && (
          <Notice tone="danger" alert>
            {errorMessage(assemble.error, t('music.compose.startFailed'))}
          </Notice>
        )}
        <div className={s.goDesktop}>
          <Button variant={a.mediaId ? 'secondary' : 'primary'} size="lg" block icon="refresh" loading={busy || assemble.isPending} disabled={tooMany} onClick={start}>
            {label}
          </Button>
        </div>
        <p className={`${s.hint} ${s.goDesktop}`}>{t('music.cpuHint')}</p>
      </aside>
      <MobileBar label={t('music.compose.sumLength')} value={loading ? '…' : timestamp(total)}>
        <Button variant="primary" size="lg" loading={busy || assemble.isPending} disabled={tooMany} onClick={start}>
          {t('music.compose.short')}
        </Button>
      </MobileBar>
    </div>
  )
}

/** Hue offset between two chapters of the bar. */
const hueStep = (i: number) => i * 37

