import { useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate, useSearchParams } from 'react-router'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { useUploadMedia, mediaName } from '../media/api'
import { LibraryCard, LibraryLayout, LibraryToolbar } from '../media/library'
import { MediaThumb } from '../media/MediaThumb'
import s from '../media/Studio.module.css'
import { when } from '../media/util'
import { useModelText } from './labels'
import { LibraryPanel } from './LibraryPanel'
import { useImageLibrary, type LibItem } from './useLibrary'

type Filter = 'all' | 'generated' | 'imports' | 'failed'
const FILTERS: Filter[] = ['all', 'generated', 'imports', 'failed']

const titleOf = (i: LibItem) => (i.type === 'import' ? mediaName(i.media) : (i.generation.params.prompt ?? i.id))

/** Bibliothèque: every generated image, the failures and the imported files, with a detail panel (`?sel=`). */
export function LibraryPage() {
  const { t, i18n } = useTranslation()
  const navigate = useNavigate()
  const toast = useToast()
  const modelText = useModelText()
  const library = useImageLibrary()
  const upload = useUploadMedia()
  const [params, setParams] = useSearchParams()
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const grid = useRef<HTMLDivElement>(null)
  const title = useRef<HTMLHeadingElement>(null)
  const returnTo = useRef<number | null>(null)

  const sel = params.get('sel')
  const selected = library.items.find((i) => i.id === sel)
  const names = useMemo(() => new Map(library.media.map((m) => [m.id, mediaName(m)])), [library.media])

  const visible = library.items.filter((i) => {
    if (filter === 'generated' && i.type !== 'image') return false
    if (filter === 'imports' && i.type !== 'import') return false
    if (filter === 'failed' && i.type !== 'failed') return false
    const q = query.trim().toLowerCase()
    if (!q) return true
    const model = i.type === 'import' ? '' : i.generation.modelId
    return `${titleOf(i)} ${model}`.toLowerCase().includes(q)
  })

  const cards = () => [...(grid.current?.querySelectorAll<HTMLButtonElement>('button[aria-pressed]') ?? [])]

  // A deep link to something that does not exist (any more): drop it, once the lists are up to date.
  const gone = sel !== null && !library.isPending && !library.isFetching && !selected
  useEffect(() => {
    if (gone) setParams({}, { replace: true })
  }, [gone, setParams])

  // Opening a panel moves the focus to its title; closing it gives the focus back to the card.
  const selectedId = selected?.id
  useEffect(() => {
    if (selectedId) title.current?.focus({ preventScroll: true })
    else if (returnTo.current !== null) {
      cards()[returnTo.current]?.focus()
      returnTo.current = null
    }
  }, [selectedId])

  const open = (id: string) => {
    returnTo.current = visible.findIndex((i) => i.id === id)
    setParams({ sel: id })
  }
  const close = () => {
    returnTo.current = visible.findIndex((i) => i.id === sel)
    setParams({})
  }
  const deleted = () => {
    returnTo.current = null
    setParams({})
    toast.show(t('image.library.deleted'))
    document.getElementById('library-q')?.focus()
  }
  const importFile = (file: File) => {
    upload.mutate(file, {
      onSuccess: () => {
        setFilter('all')
        toast.show(t('image.library.imported', { name: file.name }))
      },
    })
  }
  // Arrow keys walk the grid (a listener, not a prop: the grid itself is not an interactive element).
  const hasGrid = visible.length > 0
  useEffect(() => {
    const el = grid.current
    if (!el) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return
      const all = cards()
      const at = all.indexOf(document.activeElement as HTMLButtonElement)
      const next = all[at + (e.key === 'ArrowRight' ? 1 : -1)]
      if (at >= 0 && next) {
        e.preventDefault()
        next.focus()
      }
    }
    el.addEventListener('keydown', onKey)
    return () => {
      el.removeEventListener('keydown', onKey)
    }
  }, [hasGrid])

  const empty = library.items.length === 0
  const gridNode = library.isPending ? (
    <SkeletonRows count={3} label={t('common.loading')} />
  ) : library.error ? (
    <Notice tone="danger" alert>
      {errorMessage(library.error, t('common.brainUnreachableHelp'))}
    </Notice>
  ) : visible.length === 0 ? (
    <div className={`${s.card} ${s.libEmpty}`}>
      {empty ? (
        <EmptyState
          icon="image"
          title={t('image.library.emptyTitle')}
          action={
            <Button
              variant="primary"
              icon="sparkle"
              onClick={() => {
                void navigate('/image/create')
              }}
            >
              {t('image.library.emptyCreate')}
            </Button>
          }
        >
          {t('image.library.emptyHelp')}
        </EmptyState>
      ) : (
        <EmptyState
          icon="search"
          title={t('image.library.noResult')}
          action={
            <Button
              onClick={() => {
                setQuery('')
                setFilter('all')
              }}
            >
              {t('image.library.reset')}
            </Button>
          }
        >
          {t('image.library.noResultHelp')}
        </EmptyState>
      )}
    </div>
  ) : (
    <div ref={grid} className={s.grid}>
      {visible.map((i) => {
        const failed = i.type === 'failed'
        const media = i.type === 'failed' ? undefined : i.media
        const text = titleOf(i)
        return (
          <LibraryCard
            key={i.id}
            selected={i.id === sel}
            onSelect={() => {
              open(i.id)
            }}
            label={failed ? t('image.library.cardFailed', { title: text }) : text}
            title={text}
            thumb={
              <MediaThumb mediaId={failed ? null : i.id} seed={i.id} ratio="1" icon="image" failed={failed}>
                <span className={`${s.pill} ${s.pillTl} ${failed ? s.pillDanger : ''}`}>
                  <Icon name={failed ? 'warn' : 'image'} />
                  {failed ? t('image.run.failedPill') : i.type === 'import' ? t('image.library.importPill') : modelText(i.generation.modelId).name}
                </span>
              </MediaThumb>
            }
            sub={
              <>
                <span>{when(i.at, i18n.language)}</span>
                {media?.width && media.height ? <span>· {`${String(media.width)}×${String(media.height)}`}</span> : null}
              </>
            }
          />
        )
      })}
    </div>
  )

  return (
    <>
      <LibraryToolbar
        query={query}
        onQuery={setQuery}
        filters={FILTERS.map((f) => ({ key: f, label: t(`image.library.filters.${f}`) }))}
        filter={filter}
        onFilter={(f) => {
          setFilter(f as Filter)
        }}
        onImport={importFile}
        importing={upload.isPending}
        accept="image/*"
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
        panel={
          selected ? (
            <LibraryPanel key={selected.id} item={selected} titleRef={title} names={names} onClose={close} onDeleted={deleted} />
          ) : null
        }
      />
    </>
  )
}
