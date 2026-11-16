import { useState, type CSSProperties } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { formatBytes } from '../../ui/format'
import { mediaUrl, useUploadMedia, type MediaItem, type MediaKind } from '../media/api'
import { KeyValue, OptionCards, RangeField } from '../media/kit'
import { MediaPicker } from '../media/MediaPicker'
import { MediaThumb } from '../media/MediaThumb'
import { clock, seconds as secondsText } from '../media/util'
import s from '../media/Studio.module.css'
import {
  useMediaInfo,
  useRenderThumbnail,
  useRenderVideo,
  useSetBackground,
  useStartDraft,
  type LoopMode,
  type PatchBody,
  type PlaylistDetail,
  type ThumbPosition,
} from './api'
import { MobileBar } from './Bits'
import { useCopy } from './useCopy'
import { chaptersOf, chaptersText } from './chapters'
import { FileButton } from './FilePicker'
import { DownloadLink, LinkButton } from './LinkButton'
import m from './Music.module.css'
import { ThumbnailCanvas } from './ThumbnailCanvas'
import { useAutosaved } from './useAutosaved'
import { fullDescription, retitle, thumbnailTexts, type StepKey } from './util'

/** Neon colours of the thumbnail. */
const COLORS = ['#ff3ec8', '#2de2ff', '#a78bff', '#ffb43a', '#8dff5a', '#ffffff'] as const
const COLOR_KEYS = ['rose', 'cyan', 'violet', 'amber', 'green', 'white'] as const
const POSITIONS: ThumbPosition[] = ['top', 'center', 'bottom']
const LOOPS: { value: LoopMode; icon: 'fade' | 'refresh' | 'arrow' }[] = [
  { value: 'xfade', icon: 'fade' },
  { value: 'pingpong', icon: 'refresh' },
  { value: 'plain', icon: 'arrow' },
]
/** The brain refuses a looping clip longer than this (only the plain loop takes a longer one). */
const MAX_LOOP_CLIP = 30
const TITLE_MAX = 80
const SUBTITLE_MAX = 100
const VIDEO_TITLE_ADVISED = 100

interface Props {
  playlist: PlaylistDetail
  info: Map<string, MediaItem>
  goto: (step: StepKey) => void
  patch: (body: PatchBody) => void
  patching: boolean
  /** A job (assembly, video or drafting) runs. */
  busy: { video: boolean; draft: boolean }
}

function Counter({ len, max, advised = false }: { len: number; max: number; advised?: boolean }) {
  const { t } = useTranslation()
  return (
    <span className={`${m.cnt} ${len > max ? m.over : ''}`} title={advised ? t('music.pub.advised') : undefined}>
      {len} / {max}
    </span>
  )
}

function useLinks(id: string) {
  const key = `sia.music.links.${id}`
  const [links, setLinks] = useState(() => {
    try {
      return localStorage.getItem(key) ?? ''
    } catch {
      return ''
    }
  })
  const set = (v: string) => {
    setLinks(v)
    try {
      localStorage.setItem(key, v)
    } catch {
      /* storage blocked: the field just is not remembered */
    }
  }
  return [links, set] as const
}

/** Step 3: background, thumbnail, YouTube text, and the 1080p video. */
export function PublishStep({ playlist, info, goto, patch, patching, busy }: Props) {
  const { t, i18n } = useTranslation()
  const copy = useCopy()
  const pub = playlist.publication
  const bgId = pub.backgroundMediaId
  const bg = useMediaInfo(bgId)
  const video = useMediaInfo(pub.videoMediaId)
  const setBackground = useSetBackground(playlist.id)
  const upload = useUploadMedia()
  const render = useRenderVideo(playlist.id)
  const thumbnail = useRenderThumbnail(playlist.id)
  const draft = useStartDraft(playlist.id)
  const [picker, setPicker] = useState<MediaKind | null>(null)
  const [links, setLinks] = useLinks(playlist.id)
  const [thumbError, setThumbError] = useState(false)

  const videoTitle = useAutosaved(pub.videoTitle, (v) => { patch({ videoTitle: v }) })
  const description = useAutosaved(pub.description, (v) => { patch({ description: v }) })
  const chapters = useAutosaved(playlist.chaptersText, (v) => { patch({ chaptersText: v }) })
  const scene = useAutosaved(pub.scenePrompt, (v) => { patch({ scenePrompt: v }) })
  const motion = useAutosaved(pub.motionPrompt, (v) => { patch({ motionPrompt: v }) })
  const thumbTitle = useAutosaved(pub.thumbnail.title, (v) => { patch({ thumbnailTitle: v }) })
  const thumbSub = useAutosaved(pub.thumbnail.subtitle, (v) => { patch({ thumbnailSubtitle: v }) })
  const loopFade = useAutosaved(String(pub.loopFadeSeconds), (v) => { patch({ loopFadeSeconds: Number(v) }) }, 500)

  if (playlist.assembly.mediaId === null) {
    return (
      <div className={s.card}>
        <EmptyState
          icon="lock"
          title={t('music.pub.lockedTitle')}
          action={<LinkButton to={`/music/playlists/${playlist.id}?step=recomposer`}>{t('music.pub.lockedGo')}</LinkButton>}
        >
          {t('music.pub.lockedHelp')}
        </EmptyState>
      </div>
    )
  }

  const bgInfo = bg.data
  const isClip = bgInfo?.kind === 'video'
  const clipSeconds = bgInfo?.durationSeconds ?? 0
  const fadeSeconds = Number(loopFade.value)
  const clipTooLong = isClip && pub.loopMode !== 'plain' && clipSeconds > MAX_LOOP_CLIP
  const fadeTooLong = isClip && pub.loopMode === 'xfade' && clipSeconds > 0 && fadeSeconds > clipSeconds / 2
  const bgReady = bgId !== null && !clipTooLong && !fadeTooLong
  const typedTitle = thumbTitle.value.trim()
  const texts = thumbnailTexts({ name: playlist.name, videoTitle: videoTitle.value, title: thumbTitle.value, subtitle: thumbSub.value })
  const effectiveName = videoTitle.value.trim() || playlist.name
  const full = fullDescription(description.value, chapters.value, links)
  const fileBase = playlist.name
  const done = pub.draft.state === 'Succeeded'

  const pick = (media: MediaItem) => {
    setPicker(null)
    setBackground.mutate(media.id)
  }
  const importBackground = (file: File | undefined) => {
    if (file) upload.mutate(file, { onSuccess: (media) => { setBackground.mutate(media.id) } })
  }
  const makeVideo = () => {
    render.mutate({ loopMode: pub.loopMode, loopFadeSeconds: fadeSeconds })
  }
  const makeThumbnail = () => {
    thumbTitle.flush()
    thumbSub.flush()
    if (!texts.title) {
      setThumbError(true)
      return
    }
    setThumbError(false)
    thumbnail.mutate({ title: texts.title.slice(0, TITLE_MAX), subtitle: texts.subtitle.slice(0, SUBTITLE_MAX), color: pub.thumbnail.color, position: pub.thumbnail.position })
  }
  const applyProposal = (title: string) => {
    const old = effectiveName
    videoTitle.set(title)
    videoTitle.flush()
    const next = retitle(description.value, old, title)
    if (next !== description.value) {
      description.set(next)
      description.flush()
    }
  }
  const resetChapters = () => {
    const items = playlist.tracks.flatMap((x) => {
      const seconds = info.get(x.retainedTakeMediaId ?? '')?.durationSeconds
      return seconds ? [{ title: x.title, durationSeconds: seconds }] : []
    })
    chapters.set(chaptersText(chaptersOf(items, playlist.assembly.fadeSeconds)))
    chapters.flush()
  }

  const checks: [boolean, string, string][] = [
    [bgReady, t('music.pub.checkBg'), bgId ? (clipTooLong || fadeTooLong ? t('music.pub.checkBgBad') : (bgInfo?.originalName ?? '')) : t('music.pub.checkBgMissing')],
    [texts.title.length > 0, t('music.pub.checkThumb'), texts.title ? t('music.pub.checkThumbOk') : t('music.pub.checkThumbMissing')],
    [Boolean(videoTitle.value.trim() && description.value.trim()), t('music.pub.checkText'), videoTitle.value.trim() && description.value.trim() ? t('music.pub.checkTextOk') : t('music.pub.checkTextMissing')],
    [Boolean(chapters.value.trim()), t('music.pub.checkChapters'), chapters.value.trim() ? t('music.pub.checkChaptersOk') : t('music.pub.checkChaptersMissing')],
  ]
  const canRender = bgReady && !busy.video && !render.isPending
  const goLabel = busy.video ? t('music.pub.rendering') : pub.videoMediaId ? t('music.pub.again') : t('music.pub.go')

  const bgButtons = (primary: boolean) => (
    <div className={m.bgBtns}>
      <Button variant={primary ? 'primary' : 'secondary'} size={primary ? 'md' : 'sm'} icon="image" onClick={() => { setPicker('image') }}>
        {t('music.pub.pickImage')}
      </Button>
      <Button variant="secondary" size={primary ? 'md' : 'sm'} icon="film" onClick={() => { setPicker('video') }}>
        {t('music.pub.pickClip')}
      </Button>
      <FileButton
        label={t('music.pub.importBg')}
        icon="upload"
        size={primary ? 'md' : 'sm'}
        multiple={false}
        accept="image/*,video/*"
        ariaLabel={t('music.pub.importBgAria')}
        onFiles={(files) => { importBackground(files[0]) }}
      />
    </div>
  )

  return (
    <>
      {pub.videoMediaId && (
        <section className={`${s.card} ${m.result}`} aria-labelledby="music-video-ready">
          <div className={m.chead}>
            <h2 id="music-video-ready">{t('music.pub.videoReady')}</h2>
            <Badge tone="ok">
              {t('music.pub.videoBadge', {
                length: video.data?.durationSeconds ? clock(video.data.durationSeconds) : '—',
                size: video.data ? formatBytes(video.data.bytes, i18n.language) : '—',
              })}
            </Badge>
          </div>
          {/* oxlint-disable-next-line jsx-a11y/media-has-caption -- the video is music over a background: no spoken text */}
          <video className={m.videoEl} controls preload="metadata" src={mediaUrl(pub.videoMediaId)} aria-label={t('music.pub.videoLabel')} />
          <div className={s.actions}>
            <DownloadLink variant="primary" href={mediaUrl(pub.videoMediaId)} fileName={`${fileBase}.mp4`}>
              {t('music.pub.downloadVideo')}
            </DownloadLink>
            {pub.thumbnail.mediaId && (
              <DownloadLink icon="image" href={mediaUrl(pub.thumbnail.mediaId)} fileName={`${fileBase}.jpg`}>
                {t('music.pub.downloadThumb')}
              </DownloadLink>
            )}
            <Button icon="copy" onClick={() => { copy(videoTitle.value, t('music.copyWhat.title')) }}>
              {t('music.pub.copyTitle')}
            </Button>
            <Button icon="copy" onClick={() => { copy(full, t('music.copyWhat.description')) }}>
              {t('music.pub.copyDescription')}
            </Button>
          </div>
          <p className={s.hint}>{t('music.pub.manualUpload')}</p>
        </section>
      )}
      <div className={s.createGrid}>
        <form className={`${s.card} ${s.form}`} noValidate autoComplete="off" onSubmit={(e) => { e.preventDefault() }}>
          <section className={s.sec} aria-labelledby="music-bg">
            <header>
              <h2 id="music-bg">{t('music.pub.bgTitle')}</h2>
              <p className={s.sub}>{t('music.pub.bgHelp')}</p>
            </header>
            {bgId ? (
              <div className={m.bgslot}>
                <div className={m.bgThumb}>
                  <MediaThumb mediaId={bgId} seed={bgId} icon={isClip ? 'film' : 'image'}>
                    <span className={`${s.pill} ${s.pillTl}`}>
                      <Icon name={isClip ? 'film' : 'image'} />
                      {isClip ? t('music.pub.clip', { seconds: Math.round(clipSeconds) }) : t('music.pub.still')}
                    </span>
                  </MediaThumb>
                </div>
                <div className={m.bgSide}>
                  <b className={m.wrap}>{bgInfo?.originalName ?? bgId}</b>
                  {bgButtons(false)}
                  <Button size="sm" variant="ghost" icon="x" onClick={() => { setBackground.mutate(null) }}>
                    {t('music.pub.removeBg')}
                  </Button>
                </div>
              </div>
            ) : (
              <div className={m.bgempty}>
                <span className={m.dropIco}>
                  <Icon name="image" size={22} />
                </span>
                <div>
                  <b>{t('music.pub.noBg')}</b>
                  <p className={s.hint}>{t('music.pub.noBgHelp')}</p>
                </div>
                {bgButtons(true)}
              </div>
            )}
            {(setBackground.isError || upload.isError) && (
              <Notice tone="danger" alert>
                {errorMessage(setBackground.error ?? upload.error, t('music.pub.bgFailed'))}
              </Notice>
            )}
            {isClip && (
              <div className={s.field}>
                <span className={s.lbl} id="music-loop-l">
                  {t('music.pub.loop')}
                </span>
                <OptionCards
                  name="music-loop"
                  label={t('music.pub.loop')}
                  value={pub.loopMode}
                  onChange={(v) => { patch({ loopMode: v }) }}
                  options={LOOPS.map((l) => ({ value: l.value, icon: l.icon, title: t(`music.pub.loops.${l.value}.name`), description: t(`music.pub.loops.${l.value}.help`) }))}
                />
                {pub.loopMode === 'xfade' && (
                  <RangeField
                    label={t('music.pub.loopFade')}
                    value={fadeSeconds}
                    min={0}
                    max={3}
                    step={0.5}
                    onChange={(v) => { loopFade.set(String(v)) }}
                    display={fadeSeconds ? secondsText(fadeSeconds, i18n.language) : t('music.compose.noFade')}
                  />
                )}
                {clipTooLong && (
                  <p className={s.err} role="alert">
                    <Icon name="warn" size={14} />
                    {t('music.pub.clipTooLong', { seconds: Math.round(clipSeconds), max: MAX_LOOP_CLIP })}
                  </p>
                )}
                {fadeTooLong && (
                  <p className={s.err} role="alert">
                    <Icon name="warn" size={14} />
                    {t('music.pub.fadeTooLong', { max: clipSeconds / 2 })}
                  </p>
                )}
              </div>
            )}
            {bgId && !isClip && bgInfo && (
              <Notice tone="info">{t('music.pub.stillHelp')}</Notice>
            )}
          </section>

          <section className={s.sec} aria-labelledby="music-thumb">
            <header>
              <h2 id="music-thumb">{t('music.pub.thumbTitle')}</h2>
              <p className={s.sub}>{t('music.pub.thumbHelp')}</p>
            </header>
            <ThumbnailCanvas
              imageUrl={bgId ? `${mediaUrl(bgId)}/thumbnail` : null}
              label={t('music.pub.thumbPreview', { title: texts.title || t('music.pub.noTitle') })}
              title={texts.title}
              subtitle={texts.subtitle}
              color={pub.thumbnail.color}
              position={pub.thumbnail.position}
            />
            <div className={m.grid2}>
              <div className={s.field}>
                <div className={m.lblrow}>
                  <label htmlFor="music-tt">{t('music.pub.thumbName')}</label>
                  <Counter len={typedTitle.length} max={TITLE_MAX} />
                </div>
                <input
                  id="music-tt"
                  className={`${s.input} ${thumbError ? s.invalid : ''}`}
                  value={thumbTitle.value}
                  maxLength={TITLE_MAX}
                  placeholder={texts.title}
                  aria-invalid={thumbError || undefined}
                  onChange={(e) => { thumbTitle.set(e.target.value) }}
                  onBlur={thumbTitle.flush}
                />
              </div>
              <div className={s.field}>
                <div className={m.lblrow}>
                  <label htmlFor="music-ts">
                    {t('music.pub.thumbSub')} <span className={s.muted}>({t('music.optional')})</span>
                  </label>
                  <Counter len={thumbSub.value.length} max={SUBTITLE_MAX} />
                </div>
                <input
                  id="music-ts"
                  className={s.input}
                  value={thumbSub.value}
                  maxLength={SUBTITLE_MAX}
                  placeholder={typedTitle ? '' : texts.subtitle}
                  onChange={(e) => { thumbSub.set(e.target.value) }}
                  onBlur={thumbSub.flush}
                />
              </div>
            </div>
            <div className={m.grid2}>
              <div className={s.field}>
                <span className={s.lbl} id="music-col-l">
                  {t('music.pub.color')}
                </span>
                <div className={m.swRow} role="radiogroup" aria-labelledby="music-col-l">
                  {COLORS.map((c, i) => {
                    const name = t(`music.pub.colors.${COLOR_KEYS[i] ?? 'rose'}`)
                    return (
                      <label key={c} className={m.sw} title={name}>
                        <input type="radio" name="music-color" value={c} checked={pub.thumbnail.color.toLowerCase() === c} aria-label={name} onChange={() => { patch({ thumbnailColor: c }) }} />
                        <i style={{ '--c': c } as CSSProperties} />
                      </label>
                    )
                  })}
                </div>
              </div>
              <div className={s.field}>
                <span className={s.lbl} id="music-pos-l">
                  {t('music.pub.position')}
                </span>
                <div className={s.seg} role="radiogroup" aria-labelledby="music-pos-l">
                  {POSITIONS.map((p) => (
                    <label key={p}>
                      <input type="radio" name="music-pos" value={p} checked={pub.thumbnail.position === p} onChange={() => { patch({ thumbnailPosition: p }) }} />
                      <span>{t(`music.pub.positions.${p}`)}</span>
                    </label>
                  ))}
                </div>
              </div>
            </div>
            {thumbError && (
              <p className={s.err} role="alert">
                <Icon name="warn" size={14} />
                {t('music.pub.thumbNeedsTitle')}
              </p>
            )}
            {thumbnail.isError && (
              <Notice tone="danger" alert>
                {errorMessage(thumbnail.error, t('music.pub.thumbFailed'))}
              </Notice>
            )}
            <div className={s.actions}>
              <Button icon="image" loading={thumbnail.isPending} disabled={!bgId} onClick={makeThumbnail}>
                {pub.thumbnail.mediaId ? t('music.pub.thumbRedo') : t('music.pub.thumbMake')}
              </Button>
              {pub.thumbnail.mediaId && (
                <DownloadLink href={mediaUrl(pub.thumbnail.mediaId)} fileName={`${fileBase}.jpg`}>
                  {t('music.pub.thumbDownload')}
                </DownloadLink>
              )}
            </div>
            {!bgId && <p className={s.hint}>{t('music.pub.thumbNeedsBg')}</p>}
            {pub.thumbnail.mediaId && (
              <figure className={m.thumbFinal}>
                <img src={mediaUrl(pub.thumbnail.mediaId)} alt={t('music.pub.thumbFinalAlt')} />
                <figcaption className={s.hint}>{t('music.pub.thumbFinal')}</figcaption>
              </figure>
            )}
          </section>

          <section className={s.sec} aria-labelledby="music-text">
            <header>
              <h2 id="music-text">{t('music.pub.textTitle')}</h2>
              <p className={s.sub}>{t('music.pub.textHelp')}</p>
            </header>
            <div className={m.llmbar}>
              <Button
                variant="primary"
                icon="sparkle"
                loading={draft.isPending}
                disabled={busy.draft}
                onClick={() => { draft.mutate({ parts: ['videoTitles', 'scene', 'description'] }) }}
              >
                {t('music.pub.llm')}
              </Button>
              <span className={s.hint}>{done ? t('music.pub.llmDone') : t('music.pub.llmHelp')}</span>
            </div>
            {draft.isError && (
              <Notice tone="danger" alert>
                {errorMessage(draft.error, t('music.draft.startFailed'))}
              </Notice>
            )}
            <div className={s.field}>
              <div className={m.lblrow}>
                <label htmlFor="music-vt">{t('music.pub.videoTitleLabel')}</label>
                <Counter len={videoTitle.value.length} max={VIDEO_TITLE_ADVISED} advised />
              </div>
              <input
                id="music-vt"
                className={s.input}
                value={videoTitle.value}
                placeholder={playlist.name}
                onChange={(e) => { videoTitle.set(e.target.value) }}
                onBlur={videoTitle.flush}
              />
              {pub.videoTitleProposals.length > 0 && (
                <div className={m.proposals}>
                  <span className={s.hint}>{t('music.pub.proposals')}</span>
                  {pub.videoTitleProposals.map((title) => (
                    <button key={title} type="button" className={s.chip} aria-pressed={videoTitle.value === title} onClick={() => { applyProposal(title) }}>
                      {title}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <div className={s.field}>
              <div className={m.lblrow}>
                <label htmlFor="music-vd">{t('music.pub.descriptionLabel')}</label>
                <Counter len={description.value.length} max={5000} />
              </div>
              <textarea
                id="music-vd"
                className={s.input}
                rows={8}
                value={description.value}
                maxLength={5000}
                placeholder={t('music.pub.descriptionPlaceholder')}
                onChange={(e) => { description.set(e.target.value) }}
                onBlur={description.flush}
              />
            </div>
            <div className={s.field}>
              <div className={m.lblrow}>
                <label htmlFor="music-vc">{t('music.pub.chaptersLabel')}</label>
                <Button size="sm" variant="ghost" icon="refresh" onClick={resetChapters}>
                  {t('music.pub.chaptersReset')}
                </Button>
              </div>
              <textarea
                id="music-vc"
                className={`${s.input} ${m.monoArea}`}
                rows={7}
                value={chapters.value}
                aria-describedby="music-vc-h"
                onChange={(e) => { chapters.set(e.target.value) }}
                onBlur={chapters.flush}
              />
              <p id="music-vc-h" className={s.hint}>
                {t('music.pub.chaptersHint')}
              </p>
            </div>
            <div className={s.field}>
              <label htmlFor="music-vl">{t('music.pub.linksLabel')}</label>
              <textarea
                id="music-vl"
                className={s.input}
                rows={3}
                value={links}
                placeholder={t('music.pub.linksPlaceholder')}
                aria-describedby="music-vl-h"
                onChange={(e) => { setLinks(e.target.value) }}
              />
              <p id="music-vl-h" className={s.hint}>
                {t('music.pub.linksHint')}
              </p>
            </div>
            <details className={s.plain}>
              <summary>{t('music.pub.fullPreview')}</summary>
              <pre className={s.composed} tabIndex={0} style={{ maxHeight: '16rem' }}>
                {full}
              </pre>
            </details>
            <div className={s.actions}>
              <Button size="sm" icon="copy" onClick={() => { copy(videoTitle.value || playlist.name, t('music.copyWhat.title')) }}>
                {t('music.pub.copyTitle')}
              </Button>
              <Button size="sm" icon="copy" onClick={() => { copy(full, t('music.copyWhat.description')) }}>
                {t('music.pub.copyFull')}
              </Button>
            </div>
            <details className={s.plain}>
              <summary>{t('music.pub.scenes')}</summary>
              <div className={m.sceneBox}>
                <p className={s.hint}>{t('music.pub.scenesHelp')}</p>
                <div className={s.field}>
                  <label htmlFor="music-scene">{t('music.pub.scenePrompt')}</label>
                  <textarea id="music-scene" className={s.input} rows={4} value={scene.value} onChange={(e) => { scene.set(e.target.value) }} onBlur={scene.flush} />
                  <Button size="sm" icon="copy" disabled={!scene.value} onClick={() => { copy(scene.value, t('music.copyWhat.scene')) }}>
                    {t('music.copy')}
                  </Button>
                </div>
                <div className={s.field}>
                  <label htmlFor="music-motion">{t('music.pub.motionPrompt')}</label>
                  <textarea id="music-motion" className={s.input} rows={3} value={motion.value} onChange={(e) => { motion.set(e.target.value) }} onBlur={motion.flush} />
                  <Button size="sm" icon="copy" disabled={!motion.value} onClick={() => { copy(motion.value, t('music.copyWhat.motion')) }}>
                    {t('music.copy')}
                  </Button>
                </div>
              </div>
            </details>
          </section>

          <section className={s.sec} aria-labelledby="music-vid">
            <header>
              <h2 id="music-vid">{t('music.pub.videoTitle')}</h2>
            </header>
            <p className={s.hint}>{t('music.pub.videoSpec', { length: video.data?.durationSeconds ? clock(video.data.durationSeconds) : '' })}</p>
          </section>
        </form>

        <aside className={`${s.card} ${s.launch}`} aria-labelledby="music-pub-sum">
          <h2 id="music-pub-sum">{t('music.pub.summary')}</h2>
          <ul className={m.ckl} aria-label={t('music.pub.checklist')}>
            {checks.map(([ok, name, detail]) => (
              <li key={name} className={ok ? m.ckOk : m.ckWarn}>
                <span className={m.ckMark} aria-hidden="true">
                  {ok && <Icon name="check" />}
                </span>
                <span>
                  <b>{name}</b>
                  <small>{detail}</small>
                  <span className="sr-only">{ok ? t('music.pub.ready') : t('music.pub.todo')}</span>
                </span>
              </li>
            ))}
          </ul>
          <KeyValue rows={[[t('music.pub.sumStatus'), patching ? t('music.pub.saving') : t('music.pub.saved')]]} />
          <div className={s.est}>
            <div>
              <span className={s.muted} style={{ fontSize: 'var(--text-sm)' }}>
                {t('music.estimate')}
              </span>
              <small>{t('music.cpuOnly')}</small>
            </div>
            <span className={s.estBig}>≈ 3 min</span>
          </div>
          {render.isError && (
            <Notice tone="danger" alert>
              {errorMessage(render.error, t('music.pub.startFailed'))}
            </Notice>
          )}
          <div className={s.goDesktop}>
            <Button variant="primary" size="lg" block icon="film" loading={busy.video || render.isPending} disabled={!canRender} onClick={makeVideo}>
              {goLabel}
            </Button>
          </div>
          <p className={`${s.hint} ${s.goDesktop}`}>{bgReady ? t('music.pub.goHint') : t('music.pub.goNeedsBg')}</p>
          <div className={s.goDesktop}>
            <Button variant="ghost" size="sm" onClick={() => { goto('recomposer') }}>
              <Icon name="back" size={16} />
              {t('music.steps.recomposer')}
            </Button>
          </div>
        </aside>
      </div>
      <MobileBar label={t('music.pub.mobileLabel')} value="1080p">
        <Button variant="primary" size="lg" loading={busy.video || render.isPending} disabled={!canRender} onClick={makeVideo}>
          {pub.videoMediaId ? t('music.pub.againShort') : t('music.pub.goShort')}
        </Button>
      </MobileBar>
      {picker && (
        <MediaPicker
          open
          kind={picker}
          title={picker === 'image' ? t('music.pub.pickImageTitle') : t('music.pub.pickClipTitle')}
          onClose={() => { setPicker(null) }}
          onPick={pick}
        />
      )}
    </>
  )
}
