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
import { mediaUrl, useDeleteMedia, useLoras } from '../media/api'
import { KeyValue } from '../media/kit'
import { DeleteZone, PanelFrame } from '../media/library'
import { MediaThumb } from '../media/MediaThumb'
import s from '../media/Studio.module.css'
import { when } from '../media/util'
import { useDeleteGeneratedImage, useDeleteGeneration } from './api'
import { useModelText } from './labels'
import { draftFromGeneration, useImageContext } from './studio'
import type { LibItem } from './useLibrary'

const VIDEO_DRAFT_KEY = 'sia.video.create'

/** The video form lives in localStorage (its layout reads it at mount): add the image to its references. */
function addVideoReference(role: 'style' | 'character', mediaId: string, name: string): void {
  try {
    let draft: { refs?: Record<string, unknown> } = {}
    try {
      draft = (JSON.parse(localStorage.getItem(VIDEO_DRAFT_KEY) ?? '{}') as typeof draft | null) ?? {}
    } catch {
      /* corrupted draft: start from an empty one */
    }
    localStorage.setItem(VIDEO_DRAFT_KEY, JSON.stringify({ ...draft, refs: { ...draft.refs, [role]: { mediaId, name } } }))
  } catch {
    /* storage blocked: the video form simply opens without the reference */
  }
}

interface Props {
  item: LibItem
  titleRef: Ref<HTMLHeadingElement>
  /** File names by id, for the references. */
  names: ReadonlyMap<string, string>
  onClose: () => void
  /** The item is gone (deleted). */
  onDeleted: () => void
}

/** Detail of one library entry: the image, its settings and what can be done with it. Keyed by item by the caller. */
export function LibraryPanel({ item, titleRef, names, onClose, onDeleted }: Props) {
  const { t, i18n } = useTranslation()
  const navigate = useNavigate()
  const { setCreate } = useImageContext()
  const modelText = useModelText()
  const loras = useLoras()
  const delImage = useDeleteGeneratedImage()
  const delMedia = useDeleteMedia()
  const delGeneration = useDeleteGeneration()
  const [confirm, setConfirm] = useState(false)
  const [used, setUsed] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const generation = item.type === 'import' ? null : item.generation
  const media = item.type === 'failed' ? undefined : item.media
  const mediaId = item.type === 'failed' ? null : item.id
  const params = generation?.params
  const title = params?.prompt ?? (media?.originalName || mediaId) ?? ''
  const fileName = media?.originalName ?? mediaId ?? 'image'
  const draft = generation ? draftFromGeneration(generation, names) : null
  const size = media?.width && media.height ? `${String(media.width)} × ${String(media.height)}` : null
  const batch = generation?.params.count ?? 1
  const index = item.type === 'image' ? item.index : 0

  const reuse = () => {
    if (!draft) return
    setCreate(draft)
    void navigate('/image/create')
  }
  // Same settings, the first seed no image of this batch used.
  const vary = () => {
    if (!draft) return
    setCreate({ ...draft, seed: draft.seed + Math.max(1, draft.count) })
    void navigate('/image/create')
  }
  const toVideo = (role: 'style' | 'character') => {
    if (!mediaId) return
    addVideoReference(role, mediaId, fileName)
    void navigate('/video/create')
  }

  const remove = () => {
    setError(null)
    const done = {
      onSuccess: onDeleted,
      onError: (e: unknown) => {
        if (e instanceof ApiError && e.status === 409) setUsed(true)
        else setError(errorMessage(e, t('image.panel.deleteFailed')))
      },
    }
    if (item.type === 'image') delImage.mutate({ generationId: item.generation.id, mediaId: item.id }, done)
    else if (item.type === 'import') delMedia.mutate(item.id, done)
    else delGeneration.mutate(item.generation.id, done)
  }

  const rows: [string, string][] = []
  if (generation && params) {
    rows.push([t('image.panel.model'), modelText(generation.modelId).name])
    if (item.type === 'failed') {
      if (params.width && params.height) rows.push([t('image.panel.sizeAsked'), `${String(params.width)} × ${String(params.height)}`])
    } else if (size) rows.push([t('image.panel.size'), size])
    if (params.steps) rows.push([t('image.panel.steps'), String(params.steps)])
    if (params.guidance !== undefined) rows.push([t('image.panel.guidance'), String(params.guidance)])
    const seed = generation.seed ?? params.seed
    if (seed !== undefined && seed !== null) rows.push([t('image.panel.seed'), String(seed + index)])
    if (batch > 1) rows.push([t('image.panel.position'), `${String(index + 1)} / ${String(batch)}`])
    rows.push([t('image.panel.created'), when(generation.createdAt, i18n.language)])
  } else if (media) {
    rows.push([t('image.panel.name'), fileName])
    if (size) rows.push([t('image.panel.size'), size])
    rows.push([t('image.panel.weight'), formatBytes(media.bytes, i18n.language)])
    rows.push([t('image.panel.created'), when(media.createdAt, i18n.language)])
  }

  const heading = item.type === 'failed' ? t('image.panel.titleFailed') : item.type === 'import' ? t('image.panel.titleImport') : t('image.panel.titleImage')
  const loraBadges = (params?.loras ?? []).map((l) => {
    const known = loras.data?.find((x) => x.id === l.loraId)
    const label = known ? (known.card?.step ? `${known.name} · ${known.card.step}` : known.name) : l.loraId
    return { id: l.loraId, text: `${label} × ${new Intl.NumberFormat(i18n.language, { maximumFractionDigits: 2 }).format(l.weight)}` }
  })
  const refs = params?.references ?? []

  return (
    <PanelFrame title={heading} titleRef={titleRef} onClose={onClose}>
      <div className={s.stage}>
        {item.type === 'failed' ? (
          <MediaThumb failed seed={item.id} icon="image" ratio="16 / 9">
            <span className={`${s.pill} ${s.pillTl} ${s.pillDanger}`}>
              <Icon name="warn" />
              {t('image.run.failedPill')}
            </span>
          </MediaThumb>
        ) : (
          mediaId && <img className={s.stageImg} src={media?.url ?? mediaUrl(mediaId)} alt={title} />
        )}
      </div>
      {item.type === 'failed' && (
        <Notice tone="danger" alert title={item.generation.state === 'Cancelled' ? t('image.run.cancelledTitle') : t('image.run.failed')}>
          {item.generation.error ?? ''}
        </Notice>
      )}
      <h3 className={s.panelTitle}>{title}</h3>
      {params?.negativePrompt && (
        <p className={s.hint}>
          {t('image.panel.negative')} : {params.negativePrompt}
        </p>
      )}

      <div className={s.actions}>
        {draft && (
          <Button variant="primary" icon="refresh" onClick={reuse}>
            {item.type === 'failed' ? t('image.panel.openSettings') : t('image.panel.reuse')}
          </Button>
        )}
        {draft && item.type === 'image' && (
          <Button icon="dice" onClick={vary}>
            {t('image.panel.vary')}
          </Button>
        )}
      </div>
      {mediaId && (
        <div className={s.stack}>
          <p className={s.lbl}>{t('image.panel.inVideo')}</p>
          <div className={s.actions}>
            <Button size="sm" icon="film" onClick={() => { toVideo('style') }}>
              {t('image.panel.asStyle')}
            </Button>
            <Button size="sm" icon="user" onClick={() => { toVideo('character') }}>
              {t('image.panel.asCharacter')}
            </Button>
            <a className={[b.btn, b.ghost, b.sm].join(' ')} href={media?.url ?? mediaUrl(mediaId)} download={fileName}>
              <Icon name="download" size={16} />
              {t('image.panel.download')}
            </a>
          </div>
        </div>
      )}

      <KeyValue rows={rows} />
      {loraBadges.length > 0 && (
        <div>
          <p className={s.lbl} style={{ marginBottom: 'var(--space-2)' }}>
            {t('image.panel.loras')}
          </p>
          <div className={s.chips}>
            {loraBadges.map((l) => (
              <Badge key={l.id} tone="accent">
                {l.text}
              </Badge>
            ))}
          </div>
        </div>
      )}
      {refs.length > 0 && (
        <div>
          <p className={s.lbl} style={{ marginBottom: 'var(--space-2)' }}>
            {t('image.panel.refs')}
          </p>
          <div className={s.refrow}>
            {refs.map((r) => (
              <span key={`${r.role ?? ''}-${r.mediaId}`} className={s.refchip}>
                <span className={s.mini}>
                  <MediaThumb mediaId={r.mediaId} seed={r.mediaId} icon="image" />
                </span>
                <span>
                  <b style={{ display: 'block', fontWeight: 600 }}>
                    {r.role === 'edit' || r.role === 'subject' || r.role === 'style' ? t(`image.refs.roles.${r.role}.title`) : (r.role ?? '')}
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
          <summary>{t('image.panel.json')}</summary>
          <pre className={s.logbox}>{JSON.stringify(params, null, 2)}</pre>
        </details>
      )}
      <hr className={s.hr} />
      <DeleteZone
        phase={confirm ? 'confirm' : 'idle'}
        busy={delImage.isPending || delMedia.isPending || delGeneration.isPending}
        error={error}
        blocked={used ? { title: t('image.panel.usedTitle'), text: t('image.panel.usedText') } : null}
        onAsk={() => {
          setConfirm(true)
          setUsed(false)
        }}
        onYes={remove}
        onNo={() => {
          setConfirm(false)
          setError(null)
        }}
        onDismiss={() => {
          setUsed(false)
          setConfirm(false)
        }}
      />
    </PanelFrame>
  )
}
