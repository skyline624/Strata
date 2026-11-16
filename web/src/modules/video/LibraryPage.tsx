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
import { useMedia, useUploadMedia, mediaName } from '../media/api'
import { HoverOverlay, LibraryCard, LibraryLayout, LibraryToolbar } from '../media/library'
import { MediaThumb } from '../media/MediaThumb'
import s from '../media/Studio.module.css'
import { clock, seconds, when } from '../media/util'
import { useVideoModels, type Sequence } from './api'
import { useModelText } from './labels'
import { LibraryPanel } from './LibraryPanel'
import { titleOf, useVideoLibrary } from './useLibrary'

type Filter = 'all' | 'video' | 'montage' | 'import' | 'failed'
const FILTERS: Filter[] = ['all', 'video', 'montage', 'import', 'failed']

const isLost = (q: Sequence) => q.state === 'Failed' || q.state === 'Cancelled'

/** Bibliothèque: sequences, montages and imported files, with a detail panel (`?sel=`). */
export function LibraryPage() {
  const { t, i18n } = useTranslation()
  const navigate = useNavigate()
  const toast = useToast()
  const modelText = useModelText()
  const library = useVideoLibrary()
  const models = useVideoModels()
  const audio = useMedia('audio')
  const upload = useUploadMedia()
  const [params, setParams] = useSearchParams()
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const grid = useRef<HTMLDivElement>(null)
  const title = useRef<HTMLHeadingElement>(null)
  const returnTo = useRef<number | null>(null)

  const sel = params.get('sel')
  const selected = library.items.find((i) => i.id === sel)
  const names = useMemo(
    () => new Map(library.items.flatMap((i) => (i.media ? [[i.media.id, mediaName(i.media)] as [string, string]] : []))),
    [library.items],
  )
  const fallbackTitle = t('video.library.untitled')

  const visible = library.items.filter((i) => {
    if (filter === 'video' && !(i.type === 'sequence' && !isLost(i.sequence))) return false
    if (filter === 'montage' && i.type !== 'montage') return false
    if (filter === 'import' && i.type !== 'import') return false
    if (filter === 'failed' && !(i.type === 'sequence' && isLost(i.sequence))) return false
    const q = query.trim().toLowerCase()
    if (!q) return true
    const model = i.type === 'sequence' ? i.sequence.modelId : ''
    return `${titleOf(i, fallbackTitle)} ${model}`.toLowerCase().includes(q)
  })

  const cards = () => [...(grid.current?.querySelectorAll<HTMLButtonElement>('button[aria-pressed]') ?? [])]

  // A deep link to something that does not exist (any more): drop it, once the lists are up to date.
  const gone = sel !== null && !library.isPending && !selected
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
    toast.show(t('video.library.deleted'))
    document.getElementById('library-q')?.focus()
  }
  const importFile = (file: File) => {
    upload.mutate(file, {
      onSuccess: () => {
        setFilter('all')
        toast.show(t('video.library.imported', { name: file.name }))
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
          icon="film"
          title={t('video.library.emptyTitle')}
          action={
            <Button variant="primary" icon="sparkle" onClick={() => { void navigate('/video/create') }}>
              {t('video.library.emptyCreate')}
            </Button>
          }
        >
          {t('video.library.emptyHelp')}
        </EmptyState>
      ) : (
        <EmptyState
          icon="search"
          title={t('video.library.noResult')}
          action={
            <Button
              onClick={() => {
                setQuery('')
                setFilter('all')
              }}
            >
              {t('video.library.reset')}
            </Button>
          }
        >
          {t('video.library.noResultHelp', { query })}
        </EmptyState>
      )}
    </div>
  ) : (
    <div ref={grid} className={s.grid}>
      {visible.map((i) => {
        const text = titleOf(i, fallbackTitle)
        const failed = i.type === 'sequence' && isLost(i.sequence)
        const running = (i.type === 'sequence' && (i.sequence.state === 'Queued' || i.sequence.state === 'Running')) || (i.type === 'montage' && (i.montage.state === 'Queued' || i.montage.state === 'Running'))
        const media = i.media
        const isImage = media?.kind === 'image'
        const pill = failed
          ? t('video.run.failedPill')
          : running
            ? t('video.library.running')
            : i.type === 'montage'
              ? t('video.library.montagePill')
              : i.type === 'import'
                ? t('video.library.importPill')
                : modelText(i.sequence.modelId).name
        return (
          <LibraryCard
            key={i.id}
            selected={i.id === sel}
            onSelect={() => { open(i.id) }}
            label={failed ? t('video.library.cardFailed', { title: text }) : text}
            title={text}
            thumb={
              <MediaThumb mediaId={media?.id} seed={i.id} failed={failed} icon={i.type === 'montage' ? 'scissors' : isImage ? 'image' : 'film'}>
                <span className={`${s.pill} ${s.pillTl} ${failed ? s.pillDanger : ''}`}>
                  <Icon name={failed ? 'warn' : i.type === 'montage' ? 'scissors' : isImage ? 'image' : 'film'} />
                  {pill}
                </span>
                {media?.durationSeconds ? <span className={`${s.pill} ${s.pillBr}`}>{clock(media.durationSeconds)}</span> : null}
                {media && !isImage && !failed && <HoverOverlay />}
              </MediaThumb>
            }
            sub={
              <>
                <span>{when(i.at, i18n.language)}</span>
                {media?.durationSeconds ? <span>· {seconds(media.durationSeconds, i18n.language)}</span> : null}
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
        filters={FILTERS.map((f) => ({ key: f, label: t(`video.library.filters.${f}`) }))}
        filter={filter}
        onFilter={(f) => { setFilter(f as Filter) }}
        onImport={importFile}
        importing={upload.isPending}
        accept="video/*,image/*"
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
            <LibraryPanel
              key={selected.id}
              item={selected}
              items={library.items}
              titleRef={title}
              names={names}
              audio={audio.data ?? []}
              models={models.data ?? []}
              onOpen={open}
              onClose={close}
              onDeleted={deleted}
            />
          ) : null
        }
      />
    </>
  )
}
