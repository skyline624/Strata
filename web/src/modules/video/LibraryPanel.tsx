import { useState, type Ref } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router'
import { ApiError, errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import b from '../../ui/Button.module.css'
import { Button } from '../../ui/Button'
import { formatBytes } from '../../ui/format'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { useToast } from '../../ui/Toast'
import { mediaUrl, sheetUrl, thumbnailUrl, useDeleteMedia, useLoras, type MediaItem } from '../media/api'
import { KeyValue } from '../media/kit'
import { DeleteZone, PanelFrame } from '../media/library'
import { MediaThumb } from '../media/MediaThumb'
import s from '../media/Studio.module.css'
import { seconds, when } from '../media/util'
import { useDeleteMontage, useDeleteSequence, type VideoModel } from './api'
import { useModelText } from './labels'
import { capabilities, continuationDraft, draftFromSequence, useVideoContext, type CreateDraft } from './studio'
import { titleOf, type LibItem } from './useLibrary'

interface Props {
  item: LibItem
  items: LibItem[]
  titleRef: Ref<HTMLHeadingElement>
  names: ReadonlyMap<string, string>
  audio: MediaItem[]
  models: VideoModel[]
  onOpen: (id: string) => void
  onClose: () => void
  /** The item is gone (deleted). */
  onDeleted: () => void
}

/** Detail of one library entry: the player, its settings and what can be done with it. Keyed by item by the caller. */
export function LibraryPanel({ item, items, titleRef, names, audio, models, onOpen, onClose, onDeleted }: Props) {
  const { t, i18n } = useTranslation()
  const navigate = useNavigate()
  const toast = useToast()
  const modelText = useModelText()
  const loras = useLoras()
  const { setCreate, montage, setMontage } = useVideoContext()
  const delSequence = useDeleteSequence()
  const delMontage = useDeleteMontage()
  const delMedia = useDeleteMedia()
  const [confirm, setConfirm] = useState(false)
  const [used, setUsed] = useState(false)
  const [sheet, setSheet] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const media = item.media
  const sequence = item.type === 'sequence' ? item.sequence : null
  const montageItem = item.type === 'montage' ? item.montage : null
  const lost = sequence !== null && (sequence.state === 'Failed' || sequence.state === 'Cancelled')
  const running = (sequence && (sequence.state === 'Queued' || sequence.state === 'Running')) || (montageItem && (montageItem.state === 'Queued' || montageItem.state === 'Running'))
  const isVideo = media?.kind === 'video'
  const isImage = media?.kind === 'image'
  const text = titleOf(item, t('video.library.untitled'))
  const params = sequence?.params
  const model = models.find((m) => m.id === sequence?.modelId)
  const parent = sequence?.parentSequenceId ? items.find((i) => i.id === sequence.parentSequenceId) : undefined
  const inMontage = media !== undefined && montage.clips.some((c) => c.mediaId === media.id)
  const fileName = media?.originalName ?? media?.id ?? item.id
  const heading = lost ? t('video.panel.titleFailed') : item.type === 'montage' ? t('video.panel.titleMontage') : item.type === 'import' ? t('video.panel.titleImport') : t('video.panel.titleShot')

  const goCreate = (next: CreateDraft | ((prev: CreateDraft) => CreateDraft)) => {
    setCreate(next)
    void navigate('/video/create')
  }
  const asReference = (role: string) => {
    if (!media) return
    goCreate((prev) => ({ ...prev, parent: undefined, refs: { ...prev.refs, [role]: { mediaId: media.id, name: fileName } } }))
    toast.show(t('video.panel.refAdded', { role: t(`video.refs.${role}.title`) }))
  }
  const addToMontage = () => {
    if (!media) return
    if (inMontage) {
      toast.show(t('video.panel.alreadyInMontage'))
      return
    }
    setMontage((prev) => ({
      ...prev,
      clips: [...prev.clips, { mediaId: media.id, ...(sequence ? { sequenceId: sequence.id } : {}), transition: 'cut' }],
      selected: media.id,
    }))
    toast.show(t('video.panel.addedToMontage'))
  }
  const reopen = () => {
    if (!montageItem) return
    const track = montageItem.musicMediaId ? audio.find((a) => a.id === montageItem.musicMediaId) : undefined
    setMontage({
      name: montageItem.name,
      clips: montageItem.items.map((i) => ({ mediaId: i.mediaId, ...(i.sequenceId ? { sequenceId: i.sequenceId } : {}), transition: i.transition })),
      music: track ? { mediaId: track.id, name: mediaName(track), durationSeconds: track.durationSeconds ?? 0 } : undefined,
      profile: montageItem.profile,
      selected: montageItem.items[0]?.mediaId,
      pps: montage.pps,
    })
    void navigate('/video/montage')
  }

  // The file goes with its record. A montage that uses it (the one being edited, or a rendered one) keeps it.
  const usedBy = (mediaId: string) =>
    montage.clips.some((c) => c.mediaId === mediaId) ||
    items.some((i) => i.type === 'montage' && i.montage.id !== item.id && i.montage.items.some((c) => c.mediaId === mediaId))
  const fail = (e: unknown) => {
    if (e instanceof ApiError && e.status === 409) setUsed(true)
    else setError(errorMessage(e, t('video.panel.deleteFailed')))
  }
  const remove = () => {
    setError(null)
    if (media && usedBy(media.id)) {
      setUsed(true)
      return
    }
    const dropFile = () => {
      if (!media) {
        onDeleted()
        return
      }
      delMedia.mutate(media.id, { onSuccess: onDeleted, onError: fail })
    }
    if (sequence) delSequence.mutate(sequence.id, { onSuccess: dropFile, onError: fail })
    else if (montageItem) delMontage.mutate(montageItem.id, { onSuccess: dropFile, onError: fail })
    else dropFile()
  }

  const rows: [string, string][] = []
  if (sequence && params) {
    rows.push([t('video.panel.model'), modelText(sequence.modelId).name + (params.turbo ? ' · Turbo' : '')])
    const asked = params.width && params.height ? `${String(params.width)} × ${String(params.height)}` : ''
    if (lost) {
      if (asked) rows.push([t('video.panel.sizeAsked'), asked])
    } else if (media?.width && media.height) {
      const real = `${String(media.width)} × ${String(media.height)}`
      rows.push([t('video.panel.size'), asked && asked !== real ? t('video.panel.sizeAskedNote', { real, asked }) : real])
    }
    const dur = media?.durationSeconds ?? (params.frames && params.fps ? params.frames / params.fps : undefined)
    if (dur) rows.push([t('video.panel.duration'), seconds(dur, i18n.language)])
    if (params.steps) rows.push([t('video.panel.steps'), String(params.steps)])
    if (sequence.seed !== null && sequence.seed !== undefined) rows.push([t('video.panel.seed'), String(sequence.seed)])
  } else if (montageItem) {
    rows.push([t('video.panel.profile'), montageItem.profile])
    if (media?.durationSeconds) rows.push([t('video.panel.duration'), seconds(media.durationSeconds, i18n.language)])
  } else if (media) {
    rows.push([t('video.panel.type'), isImage ? t('studio.kindShort.image') : t('studio.kindShort.video')])
    if (media.width && media.height) rows.push([t('video.panel.size'), `${String(media.width)} × ${String(media.height)}`])
    if (media.durationSeconds) rows.push([t('video.panel.duration'), seconds(media.durationSeconds, i18n.language)])
  }
  if (media && !lost) rows.push([t('video.panel.weight'), formatBytes(media.bytes, i18n.language)])
  rows.push([t('video.panel.created'), when(item.at, i18n.language)])

  const loraBadges = Object.entries(Object.fromEntries((params?.loras ?? []).map((l) => [l.loraId, l.weight]))).map(([id, w]) => {
    const known = loras.data?.find((x) => x.id === id)
    const label = known ? (known.card?.step ? `${known.name} · ${known.card.step}` : known.name) : id
    return { id, text: `${label} × ${new Intl.NumberFormat(i18n.language, { maximumFractionDigits: 2 }).format(w)}` }
  })
  const refs = params?.references ?? []

  return (
    <PanelFrame title={heading} titleRef={titleRef} onClose={onClose}>
      <div className={s.player}>
        {lost || !media ? (
          <MediaThumb failed={lost} seed={item.id}>
            {lost && (
              <span className={`${s.pill} ${s.pillTl} ${s.pillDanger}`}>
                <Icon name="warn" />
                {t('video.run.failedPill')}
              </span>
            )}
          </MediaThumb>
        ) : isImage ? (
          <img className={s.playerMedia} src={media.url} alt={text} />
        ) : (
          // oxlint-disable-next-line jsx-a11y/media-has-caption -- generated clips have no caption track
          <video className={s.playerMedia} controls preload="metadata" poster={thumbnailUrl(media.id)} src={mediaUrl(media.id)} aria-label={text} />
        )}
      </div>
      {lost && sequence && (
        <Notice tone="danger" alert title={sequence.state === 'Cancelled' ? t('video.run.cancelledTitle') : t('video.run.failed')}>
          {sequence.error ?? ''} {t('video.panel.failedAdvice')}
        </Notice>
      )}
      {running && <Notice tone="info">{t('video.panel.running')}</Notice>}
      <div>
        <h3 className={s.panelTitle}>{text}</h3>
        {parent && (
          <p className={s.parentLink}>
            <Icon name="link" size={14} /> {t('video.panel.continuationOf')}
            <Button size="sm" variant="ghost" onClick={() => { onOpen(parent.id) }}>
              {titleOf(parent, t('video.library.untitled')).slice(0, 38)}…
            </Button>
          </p>
        )}
      </div>

      <div className={s.actions}>
        {sequence && (
          <>
            <Button
              variant="primary"
              icon="refresh"
              onClick={() => {
                goCreate(draftFromSequence(sequence, names))
                toast.show(t('video.panel.reused'))
              }}
            >
              {lost ? t('video.panel.openSettings') : t('video.panel.reuse')}
            </Button>
            {!lost && !running && model && capabilities(model).modes.includes('continuation') && (
              <Button
                icon="arrow"
                onClick={() => {
                  goCreate(continuationDraft(sequence, names))
                  toast.show(t('video.continue.toast'))
                }}
              >
                {t('video.panel.continue')}
              </Button>
            )}
          </>
        )}
        {montageItem && media && (
          <Button variant="primary" icon="scissors" onClick={reopen}>
            {t('video.panel.reopen')}
          </Button>
        )}
        {item.type === 'import' && isVideo && (
          <Button variant="primary" icon="film" onClick={() => { asReference('structure') }}>
            {t('video.panel.asStructure')}
          </Button>
        )}
        {item.type === 'import' && isImage && (
          <>
            <Button variant="primary" icon="image" onClick={() => { asReference('style') }}>
              {t('video.panel.asStyle')}
            </Button>
            <Button icon="user" onClick={() => { asReference('character') }}>
              {t('video.panel.asCharacter')}
            </Button>
          </>
        )}
      </div>
      {media && !lost && (
        <div className={s.actions}>
          {isVideo && (
            <>
              <Button size="sm" icon="sheet" aria-pressed={sheet} onClick={() => { setSheet(!sheet) }}>
                {t('video.panel.sheet')}
              </Button>
              {item.type !== 'montage' && (
                <Button size="sm" icon="plus" onClick={addToMontage}>
                  {t('video.panel.addToMontage')}
                </Button>
              )}
            </>
          )}
          <a className={[b.btn, b.ghost, b.sm].join(' ')} href={mediaUrl(media.id)} download={fileName}>
            <Icon name="download" size={16} />
            {t('video.panel.download')}
          </a>
        </div>
      )}
      {sheet && media && (
        <div>
          <p className={s.lbl} style={{ marginBottom: 'var(--space-2)' }}>{t('video.panel.sheetTitle')}</p>
          <img className={s.sheetImg} src={sheetUrl(media.id)} alt={t('video.panel.sheetAlt')} />
          <p className={s.hint} style={{ marginTop: 'var(--space-2)' }}>{t('video.panel.sheetHint')}</p>
        </div>
      )}

      <KeyValue rows={rows} />
      {loraBadges.length > 0 && (
        <div>
          <p className={s.lbl} style={{ marginBottom: 'var(--space-2)' }}>{t('video.panel.loras')}</p>
          <div className={s.chips}>
            {loraBadges.map((l) => (
              <Badge key={l.id} tone="accent">{l.text}</Badge>
            ))}
          </div>
        </div>
      )}
      {refs.length > 0 && (
        <div>
          <p className={s.lbl} style={{ marginBottom: 'var(--space-2)' }}>{t('video.panel.refs')}</p>
          <div className={s.refrow}>
            {refs.map((r) => (
              <span key={`${r.role ?? ''}-${r.mediaId}`} className={s.refchip}>
                <span className={s.mini}>
                  <MediaThumb mediaId={r.mediaId} seed={r.mediaId} />
                </span>
                <span>
                  <b style={{ display: 'block', fontWeight: 600 }}>
                    {r.role === 'structure' || r.role === 'character' || r.role === 'style' ? t(`video.refs.${r.role}.title`) : (r.role ?? '')}
                  </b>
                  {names.get(r.mediaId) ?? r.mediaId}
                </span>
              </span>
            ))}
          </div>
        </div>
      )}
      {params && (
        <details className={s.plain}>
          <summary>{t('video.panel.json')}</summary>
          <pre className={s.logbox}>{JSON.stringify(params, null, 2)}</pre>
        </details>
      )}
      <hr className={s.hr} />
      <DeleteZone
        phase={confirm ? 'confirm' : 'idle'}
        busy={delSequence.isPending || delMontage.isPending || delMedia.isPending}
        error={error}
        blocked={used ? { title: t('video.panel.usedTitle'), text: t('video.panel.usedText'), action: <Button size="sm" onClick={() => { void navigate('/video/montage') }}>{t('video.panel.openMontage')}</Button> } : null}
        onAsk={() => { setConfirm(true); setUsed(false) }}
        onYes={remove}
        onNo={() => { setConfirm(false); setError(null) }}
        onDismiss={() => { setUsed(false); setConfirm(false) }}
      />
    </PanelFrame>
  )
}

function mediaName(m: MediaItem): string {
  return m.originalName ?? m.id
}
