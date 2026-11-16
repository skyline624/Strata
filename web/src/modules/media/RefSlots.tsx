import { useState, type DragEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Icon, type IconName } from '../../ui/Icon'
import { mediaName, useUploadMedia, type MediaItem, type MediaKind } from './api'
import { MediaPicker } from './MediaPicker'
import { MediaThumb } from './MediaThumb'
import s from './Studio.module.css'

export interface RefRole {
  id: string
  title: string
  description: string
  icon: IconName
  /** Kind of file the role takes. */
  accept: MediaKind
}

export interface RefValue {
  mediaId: string
  name: string
}

interface Props {
  roles: RefRole[]
  value: Record<string, RefValue | undefined>
  onChange: (role: string, value: RefValue | null) => void
}

const toValue = (m: MediaItem): RefValue => ({ mediaId: m.id, name: mediaName(m) })

/** One drop zone per role: drop a file, pick it in the library, or upload it. */
export function RefSlots({ roles, value, onChange }: Props) {
  const { t } = useTranslation()
  const upload = useUploadMedia()
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [over, setOver] = useState<string | null>(null)
  const [picking, setPicking] = useState<RefRole | null>(null)
  const [busy, setBusy] = useState<string | null>(null)

  const setError = (role: string, msg: string) => {
    setErrors((e) => ({ ...e, [role]: msg }))
  }

  const take = (role: RefRole, media: MediaItem) => {
    setError(role.id, '')
    onChange(role.id, toValue(media))
  }

  const drop = (role: RefRole, e: DragEvent) => {
    e.preventDefault()
    setOver(null)
    const file = e.dataTransfer.files[0]
    if (!file) return
    if (!file.type.startsWith(`${role.accept}/`)) {
      setError(role.id, t('studio.slot.badFormat', { kind: t(`studio.kindOne.${role.accept}`) }))
      return
    }
    setBusy(role.id)
    upload.mutate(file, {
      onSuccess: (m) => {
        take(role, m)
      },
      onError: (err) => {
        setError(role.id, errorMessage(err, t('studio.picker.uploadFailed')))
      },
      onSettled: () => {
        setBusy(null)
      },
    })
  }

  return (
    <>
      <div className={s.slots}>
        {roles.map((r) => {
          const v = value[r.id]
          const err = errors[r.id]
          const hover = {
            onDragEnter: (e: DragEvent) => {
              e.preventDefault()
              setOver(r.id)
            },
            onDragOver: (e: DragEvent) => {
              e.preventDefault()
              setOver(r.id)
            },
            onDragLeave: () => {
              setOver((o) => (o === r.id ? null : o))
            },
            onDrop: (e: DragEvent) => {
              drop(r, e)
            },
          }
          if (v) {
            return (
              <div key={r.id} className={`${s.slot} ${s.slotFilled}`} role="group" aria-label={r.title} {...hover}>
                <MediaThumb mediaId={v.mediaId} seed={v.mediaId} icon={r.icon}>
                  <span className={`${s.pill} ${s.pillTl}`}>
                    <Icon name={r.icon} />
                    {r.title}
                  </span>
                </MediaThumb>
                <button
                  type="button"
                  className={s.slotX}
                  aria-label={t('studio.slot.remove', { role: r.title })}
                  onClick={() => {
                    onChange(r.id, null)
                  }}
                >
                  <Icon name="x" size={14} />
                </button>
                <div className={s.slotMeta}>
                  <b title={v.name}>{v.name}</b>
                  <div className={s.row}>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        setPicking(r)
                      }}
                    >
                      {t('studio.slot.change')}
                    </Button>
                  </div>
                </div>
              </div>
            )
          }
          return (
            <div
              key={r.id}
              className={`${s.slot} ${over === r.id ? s.slotOver : ''}`}
              role="group"
              aria-label={r.title}
              {...hover}
            >
              <div className={s.slotEmpty}>
                <span className={s.slotIcon}>
                  <Icon name={r.icon} />
                </span>
                <strong>{r.title}</strong>
                <span className={s.slotDesc}>{r.description}</span>
                <Button
                  size="sm"
                  icon="plus"
                  className={s.slotAdd}
                  loading={busy === r.id}
                  aria-label={t('studio.slot.addAria', { role: r.title })}
                  onClick={() => {
                    setPicking(r)
                  }}
                >
                  {t('studio.slot.add')}
                </Button>
                <span className={s.hint}>{t('studio.slot.dropHint')}</span>
              </div>
              {err && (
                <p className={`${s.err} ${s.slotErr}`} role="alert">
                  <Icon name="warn" size={14} />
                  {err}
                </p>
              )}
            </div>
          )
        })}
      </div>
      <MediaPicker
        open={picking !== null}
        onClose={() => {
          setPicking(null)
        }}
        kind={picking?.accept ?? 'image'}
        title={t('studio.slot.pickTitle', { role: picking?.title ?? '' })}
        description={picking?.description ?? ''}
        onPick={(m) => {
          if (picking) take(picking, m)
          setPicking(null)
        }}
      />
    </>
  )
}
