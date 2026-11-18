import { useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Dialog } from '../../ui/Dialog'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { mediaName, useMedia, useUploadMedia, type MediaItem, type MediaKind } from './api'
import { MediaThumb } from './MediaThumb'
import { clock } from './util'
import s from './Studio.module.css'

interface Props {
  open: boolean
  onClose: () => void
  kind: MediaKind
  title: string
  description?: string
  onPick: (media: MediaItem) => void
}

/** Choose a file of the shared media library, or upload one from the computer. */
export function MediaPicker({ open, onClose, kind, title, description, onPick }: Props) {
  const { t } = useTranslation()
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={title}
      footer={
        <Button variant="ghost" onClick={onClose}>
          {t('common.cancel')}
        </Button>
      }
    >
      <PickerBody kind={kind} description={description} onPick={onPick} />
    </Dialog>
  )
}

function PickerBody({
  kind,
  description,
  onPick,
}: Pick<Props, 'kind' | 'description' | 'onPick'>) {
  const { t } = useTranslation()
  const media = useMedia(kind)
  const upload = useUploadMedia()
  const input = useRef<HTMLInputElement>(null)
  const items = media.data ?? []

  return (
    <>
      {description && <p className={s.muted}>{description}</p>}
      {media.isPending ? (
        <SkeletonRows count={2} label={t('common.loading')} />
      ) : media.isError ? (
        <Notice tone="danger" alert>
          {errorMessage(media.error, t('common.brainUnreachableHelp'))}
        </Notice>
      ) : items.length === 0 ? (
        <EmptyState icon={kind === 'audio' ? 'music' : kind === 'image' ? 'image' : 'film'} title={t('studio.picker.empty')}>
          {t('studio.picker.emptyHelp', { kind: t(`studio.kindOne.${kind}`) })}
        </EmptyState>
      ) : kind === 'audio' ? (
        <div className={s.tracks}>
          {items.map((m) => (
            <button
              key={m.id}
              type="button"
              className={s.track}
              onClick={() => {
                onPick(m)
              }}
            >
              <Icon name="music" />
              <b>{mediaName(m)}</b>
              <span className={s.trackDur}>{clock(m.durationSeconds ?? 0)}</span>
            </button>
          ))}
        </div>
      ) : (
        <div className={s.pick}>
          {items.map((m) => (
            <button
              key={m.id}
              type="button"
              className={s.pickBtn}
              onClick={() => {
                onPick(m)
              }}
            >
              <MediaThumb mediaId={m.id} seed={m.id} icon={kind === 'image' ? 'image' : 'film'} />
              <span className={s.pickMeta}>
                <b>{mediaName(m)}</b>
                {m.durationSeconds ? clock(m.durationSeconds) : t(`studio.kindShort.${m.kind}`)}
              </span>
            </button>
          ))}
        </div>
      )}
      {upload.isError && (
        <Notice tone="danger" alert>
          {errorMessage(upload.error, t('studio.picker.uploadFailed'))}
        </Notice>
      )}
      <div className={s.row}>
        <Button
          icon="upload"
          loading={upload.isPending}
          onClick={() => {
            input.current?.click()
          }}
        >
          {t('studio.picker.import')}
        </Button>
        <input
          ref={input}
          type="file"
          className="sr-only"
          tabIndex={-1}
          aria-label={t('studio.picker.file')}
          accept={kind === 'model' ? '.glb' : `${kind}/*`}
          onChange={(e) => {
            const file = e.target.files?.[0]
            e.target.value = ''
            if (file) upload.mutate(file, { onSuccess: onPick })
          }}
        />
      </div>
    </>
  )
}
