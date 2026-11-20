import { useEffect, useRef, useState, type Ref } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate, useSearchParams } from 'react-router'
import { ApiError, errorMessage } from '../../api/client'
import b from '../../ui/Button.module.css'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { formatBytes } from '../../ui/format'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { mediaName, mediaUrl, useDeleteMedia, useMedia, useUploadMedia, type MediaItem } from '../media/api'
import { KeyValue } from '../media/kit'
import { DeleteZone, LibraryCard, LibraryLayout, LibraryToolbar, PanelFrame } from '../media/library'
import { MediaThumb } from '../media/MediaThumb'
import s from '../media/Studio.module.css'
import { when } from '../media/util'
import { GlbPreview } from './GlbPreview'
import m from './Model3d.module.css'

interface PanelProps {
  model: MediaItem
  titleRef: Ref<HTMLHeadingElement>
  onClose: () => void
  onDeleted: () => void
}

/** Detail of one model: orbit preview, download, the scene, deletion. Keyed by model by the caller. */
function ModelPanel({ model, titleRef, onClose, onDeleted }: PanelProps) {
  const { t, i18n } = useTranslation()
  const del = useDeleteMedia()
  const [confirm, setConfirm] = useState(false)
  const [used, setUsed] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const name = mediaName(model)
  const link = `${b.btn} ${b.secondary} ${b.md} ${m.linkBtn}`

  const remove = () => {
    setError(null)
    del.mutate(model.id, {
      onSuccess: onDeleted,
      onError: (e) => {
        if (e instanceof ApiError && e.status === 409) setUsed(true)
        else setError(errorMessage(e, t('model3d.library.deleteFailed')))
      },
    })
  }

  return (
    <PanelFrame title={t('model3d.library.panelTitle')} titleRef={titleRef} onClose={onClose}>
      <GlbPreview mediaId={model.id} />
      <h3 className={s.panelTitle}>{name}</h3>
      <div className={s.actions}>
        <a className={link} href={mediaUrl(model.id)} download={name}>
          <Icon name="download" size={16} />
          {t('model3d.result.download')}
        </a>
        {/* shortcut: the scene cannot open a given model yet (its draft is local), so this is a plain link; add a model param there to upgrade. */}
        <Link className={link} to="/image/scene">
          <Icon name="layers" size={16} />
          {t('model3d.result.scene')}
        </Link>
      </div>
      <KeyValue
        rows={[
          [t('model3d.library.weight'), formatBytes(model.bytes, i18n.language)],
          [t('model3d.library.created'), when(model.createdAt, i18n.language)],
        ]}
      />
      <hr className={s.hr} />
      <DeleteZone
        phase={confirm ? 'confirm' : 'idle'}
        busy={del.isPending}
        error={error}
        blocked={used ? { title: t('model3d.library.usedTitle'), text: t('model3d.library.usedText') } : null}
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

/** Bibliothèque 3D: every model (GLB) of the account, newest first, with a detail panel (`?sel=`). */
export default function ModelLibraryPage() {
  const { t, i18n } = useTranslation()
  const navigate = useNavigate()
  const toast = useToast()
  const models = useMedia('model')
  const upload = useUploadMedia()
  const [params, setParams] = useSearchParams()
  const [query, setQuery] = useState('')
  const grid = useRef<HTMLDivElement>(null)
  const title = useRef<HTMLHeadingElement>(null)
  const returnTo = useRef<number | null>(null)

  const sel = params.get('sel')
  const all = [...(models.data ?? [])].sort((a, z) => z.createdAt.localeCompare(a.createdAt))
  const selected = all.find((x) => x.id === sel)
  const q = query.trim().toLowerCase()
  const visible = all.filter((x) => !q || mediaName(x).toLowerCase().includes(q))

  // A deep link to a model that does not exist (any more): drop it, once the list is up to date.
  const gone = sel !== null && !models.isPending && !models.isFetching && !selected
  useEffect(() => {
    if (gone) setParams({}, { replace: true })
  }, [gone, setParams])

  // Opening a panel moves the focus to its title; closing it gives the focus back to the card.
  const selectedId = selected?.id
  useEffect(() => {
    if (selectedId) title.current?.focus({ preventScroll: true })
    else if (returnTo.current !== null) {
      grid.current?.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')[returnTo.current]?.focus()
      returnTo.current = null
    }
  }, [selectedId])

  const open = (id: string) => {
    returnTo.current = visible.findIndex((x) => x.id === id)
    setParams({ sel: id })
  }
  const close = () => {
    returnTo.current = visible.findIndex((x) => x.id === sel)
    setParams({})
  }
  const deleted = () => {
    returnTo.current = null
    setParams({})
    toast.show(t('model3d.library.deleted'))
    document.getElementById('library-q')?.focus()
  }
  const importFile = async (file: File) => {
    await upload.mutateAsync(file)
    toast.show(t('model3d.library.imported', { name: file.name }))
  }

  const gridNode = models.isPending ? (
    <SkeletonRows count={3} label={t('common.loading')} />
  ) : models.error ? (
    <Notice tone="danger" alert>
      {errorMessage(models.error, t('common.brainUnreachableHelp'))}
    </Notice>
  ) : visible.length === 0 ? (
    <div className={`${s.card} ${s.libEmpty}`}>
      {all.length === 0 ? (
        <EmptyState
          icon="cube"
          title={t('model3d.library.emptyTitle')}
          action={
            <Button
              variant="primary"
              icon="sparkle"
              onClick={() => {
                void navigate('/3d/create')
              }}
            >
              {t('model3d.library.emptyCreate')}
            </Button>
          }
        >
          {t('model3d.library.emptyHelp')}
        </EmptyState>
      ) : (
        <EmptyState
          icon="search"
          title={t('model3d.library.noResult')}
          action={
            <Button
              onClick={() => {
                setQuery('')
              }}
            >
              {t('model3d.library.reset')}
            </Button>
          }
        >
          {t('model3d.library.noResultHelp')}
        </EmptyState>
      )}
    </div>
  ) : (
    <div ref={grid} className={s.grid}>
      {visible.map((x) => (
        <LibraryCard
          key={x.id}
          selected={x.id === sel}
          onSelect={() => {
            open(x.id)
          }}
          label={mediaName(x)}
          title={mediaName(x)}
          // shortcut: the brain makes no thumbnail for a GLB (thumbnailUrl is null), so a cube stands in; render one server side to upgrade.
          thumb={
            <MediaThumb mediaId={null} seed={x.id} ratio="1" icon="cube">
              <span className={`${s.pill} ${s.pillTl}`}>
                <Icon name="cube" />
                {t('model3d.library.pill')}
              </span>
            </MediaThumb>
          }
          sub={
            <>
              <span>{when(x.createdAt, i18n.language)}</span>
              <span>· {formatBytes(x.bytes, i18n.language)}</span>
            </>
          }
        />
      ))}
    </div>
  )

  return (
    <>
      <LibraryToolbar
        query={query}
        onQuery={setQuery}
        filters={[]}
        filter=""
        onFilter={() => undefined}
        onImport={importFile}
        importing={upload.isPending}
        accept=".glb"
      />
      {upload.isError && (
        <div style={{ marginBottom: 'var(--space-4)' }}>
          <Notice tone="danger" alert>
            {errorMessage(upload.error, t('studio.picker.uploadFailed'))}
          </Notice>
        </div>
      )}
      <LibraryLayout
        grid={gridNode}
        onClose={close}
        panel={selected ? <ModelPanel key={selected.id} model={selected} titleRef={title} onClose={close} onDeleted={deleted} /> : null}
      />
    </>
  )
}
