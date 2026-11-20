import { useEffect, useRef, useState, type PointerEvent, type ReactNode, type Ref } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Chip } from './kit'
import s from './Studio.module.css'

interface ToolbarProps {
  query: string
  onQuery: (q: string) => void
  filters: { key: string; label: string }[]
  filter: string
  onFilter: (key: string) => void
  onImport: (file: File) => Promise<void>
  importing: boolean
  accept: string
}

/** Search box, type filters and the import button above a library grid. */
export function LibraryToolbar({ query, onQuery, filters, filter, onFilter, onImport, importing, accept }: ToolbarProps) {
  const { t } = useTranslation()
  const input = useRef<HTMLInputElement>(null)
  const [batch, setBatch] = useState(false)
  const [failures, setFailures] = useState<string[]>([])
  async function importFiles(files: File[]) {
    setBatch(true)
    setFailures([])
    const failed: string[] = []
    try {
      for (const file of files) {
        try {
          await onImport(file)
        } catch {
          failed.push(file.name)
        }
      }
    } finally {
      setFailures(failed)
      setBatch(false)
    }
  }
  return (
    <div className={s.toolbar}>
      <div className={s.search}>
        <Icon name="search" />
        <label htmlFor="library-q" className="sr-only">
          {t('studio.library.search')}
        </label>
        <input
          id="library-q"
          type="search"
          className={s.input}
          placeholder={t('studio.library.searchPlaceholder')}
          value={query}
          onChange={(e) => {
            onQuery(e.target.value)
          }}
        />
      </div>
      {filters.length > 0 && (
        <div className={s.chips} role="group" aria-label={t('studio.library.filter')}>
          {filters.map((f) => (
            <Chip
              key={f.key}
              pressed={filter === f.key}
              onClick={() => {
                onFilter(f.key)
              }}
            >
              {f.label}
            </Chip>
          ))}
        </div>
      )}
      <span className={s.spacer} />
      <Link to="/media/groups">{t('mediaGroups.title')}</Link>
      <Button
        icon="upload"
        loading={importing || batch}
        onClick={() => {
          input.current?.click()
        }}
      >
        {t('studio.library.import')}
      </Button>
      <input
        ref={input}
        type="file"
        className="sr-only"
        tabIndex={-1}
        multiple
        disabled={batch}
        accept={accept}
        aria-label={t('studio.library.importFile')}
        onChange={(e) => {
          const files = Array.from(e.target.files ?? [])
          e.target.value = ''
          if (files.length) void importFiles(files)
        }}
      />
      {failures.length > 0 && <Notice tone="danger" alert>{t('studio.library.importFailures', { names: failures.join(', ') })}</Notice>}
    </div>
  )
}

/** Grid on the left, detail panel on the right (a drawer under 70rem). Escape closes the panel. */
export function LibraryLayout({
  grid,
  panel,
  onClose,
}: {
  grid: ReactNode
  /** Null = no panel. */
  panel: ReactNode
  onClose: () => void
}) {
  const open = panel !== null
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !document.querySelector('dialog[open]')) onClose()
    }
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('keydown', onKey)
    }
  }, [open, onClose])

  const scrub = (e: PointerEvent) => {
    const th = (e.target as HTMLElement).closest<HTMLElement>(`.${s.th ?? ''}`)
    if (!th) return
    const r = th.getBoundingClientRect()
    th.style.setProperty('--p', String(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width))))
  }

  return (
    <div className={`${s.lib} ${open ? s.hasPanel : ''}`}>
      <div className={s.libMain} onPointerMove={scrub}>
        {grid}
      </div>
      {open && (
        <>
          <div className={s.libScrim} aria-hidden="true" onClick={onClose} />
          {panel}
        </>
      )}
    </div>
  )
}

/** One card of the grid. */
export function LibraryCard({
  selected,
  onSelect,
  thumb,
  title,
  sub,
  label,
}: {
  selected: boolean
  onSelect: () => void
  thumb: ReactNode
  title: string
  sub: ReactNode
  label: string
}) {
  return (
    <button type="button" className={s.vcard} aria-pressed={selected} aria-label={label} onClick={onSelect}>
      {thumb}
      <span className={s.meta}>
        <span className={s.ttl}>{title}</span>
        <span className={s.vsub}>{sub}</span>
      </span>
    </button>
  )
}

/** Overlay shown on a hovered thumbnail: play badge and scrub line. */
export function HoverOverlay() {
  return (
    <>
      <span className={s.play}>
        <i>
          <Icon name="play" size={20} />
        </i>
      </span>
      <span className={s.scrubline} />
    </>
  )
}

export function PanelFrame({
  title,
  titleRef,
  onClose,
  children,
}: {
  title: string
  titleRef?: Ref<HTMLHeadingElement>
  onClose: () => void
  children: ReactNode
}) {
  const { t } = useTranslation()
  return (
    <aside className={`${s.card} ${s.panel}`} aria-label={t('studio.library.detail')}>
      <div className={s.panelHead}>
        <h2 ref={titleRef} tabIndex={-1}>
          {title}
        </h2>
        <button type="button" className={s.iconbtn} aria-label={t('studio.library.closePanel')} onClick={onClose}>
          <Icon name="x" />
        </button>
      </div>
      <div className={s.panelBody}>{children}</div>
    </aside>
  )
}

/** Delete button, then its irreversible-action confirmation, or the "still in use" notice. */
export function DeleteZone({
  phase,
  busy,
  error,
  blocked,
  onAsk,
  onYes,
  onNo,
  onDismiss,
}: {
  phase: 'idle' | 'confirm'
  busy: boolean
  error: string | null
  /** Why the file cannot go (e.g. used in a montage), when it cannot. */
  blocked: { title: string; text: string; action?: ReactNode } | null
  onAsk: () => void
  onYes: () => void
  onNo: () => void
  onDismiss: () => void
}) {
  const { t } = useTranslation()
  if (blocked) {
    return (
      <Notice tone="warn" title={blocked.title} alert>
        {blocked.text}
        <div className={s.actions} style={{ marginTop: 'var(--space-2)' }}>
          {blocked.action}
          <Button size="sm" variant="ghost" onClick={onDismiss}>
            {t('studio.library.understood')}
          </Button>
        </div>
      </Notice>
    )
  }
  if (phase === 'confirm') {
    return (
      <div className={s.confirm} role="alertdialog" aria-labelledby="confirm-title">
        <p id="confirm-title">
          <b>{t('studio.library.confirmTitle')}</b>
          <br />
          <span className={s.hint}>{t('studio.library.confirmText')}</span>
        </p>
        {error && (
          <Notice tone="danger" alert>
            {error}
          </Notice>
        )}
        <div className={s.actions}>
          <Button size="sm" variant="dangerFill" loading={busy} onClick={onYes}>
            {t('common.delete')}
          </Button>
          <Button size="sm" onClick={onNo}>
            {t('common.cancel')}
          </Button>
        </div>
      </div>
    )
  }
  return (
    <div>
      <Button size="sm" variant="danger" icon="trash" onClick={onAsk}>
        {t('common.delete')}
      </Button>
    </div>
  )
}
