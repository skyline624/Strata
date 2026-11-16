import { useEffect, useId, useRef, useState, type DragEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import { Dialog } from '../../ui/Dialog'
import { Icon } from '../../ui/Icon'
import { useToast } from '../../ui/Toast'
import s from '../media/Studio.module.css'
import { EmptyState } from '../../ui/EmptyState'
import {
  lines,
  lyricsText,
  parseLyrics,
  section,
  SECTION_META,
  SECTION_TYPES,
  stripAccents,
  type Analysis,
  type Flag,
  type Section,
  type SectionType,
} from './lyrics'
import { move } from './util'
import { useCopy } from './useCopy'
import c from './Songs.module.css'
import m from './Music.module.css'

/** A lyrics-wide or style alert: bold title, text, and a one-click fix when there is one. */
export function FlagRow({ flag, onFix }: { flag: Flag; onFix?: (fix: NonNullable<Flag['fix']>) => void }) {
  const { t } = useTranslation()
  const { fix } = flag
  return (
    <div className={`${c.fw} ${flag.level === 'err' ? c.fwErr : ''}`}>
      <Icon name="warn" size={16} />
      <div className={c.fwBody}>
        <span className="sr-only">{t(flag.level === 'err' ? 'music.song.flagErr' : 'music.song.flagWarn')} </span>
        <strong>{t(`music.song.flags.${flag.id}.title`)}</strong> {t(`music.song.flags.${flag.id}.text`, flag.params ?? {})}
      </div>
      {fix && onFix && (
        <Button size="sm" onClick={() => { onFix(fix) }}>
          {t(`music.song.fix.${fix}`)}
        </Button>
      )}
    </div>
  )
}

interface Props {
  sections: Section[]
  analysis: Analysis
  /** Takes the new list, or a function of the current one (for the undo). */
  onChange: (next: Section[] | ((prev: Section[]) => Section[])) => void
}

/** Lyrics by section: a card per `[Tag]` with the exact case YuE2 reads, reordered by drag, grip arrows or buttons. */
export function LyricsEditor({ sections, analysis, onChange }: Props) {
  const { t } = useTranslation()
  const toast = useToast()
  const copy = useCopy()
  const addId = useId()
  const [live, setLive] = useState('')
  const [armed, setArmed] = useState<string | null>(null)
  const [dragging, setDragging] = useState<string | null>(null)
  const [dropAt, setDropAt] = useState<{ id: string; after: boolean } | null>(null)
  const [paste, setPaste] = useState<string | null>(null)
  const refocus = useRef<string | null>(null)
  const last = useRef<HTMLTextAreaElement | null>(null)
  const n = sections.length

  // Reordering moves the nodes: put the focus back on the grip that was used.
  useEffect(() => {
    if (!refocus.current) return
    document.getElementById(`grip-${refocus.current}`)?.focus({ preventScroll: true })
    refocus.current = null
  })

  const name = (type: SectionType) => t(`music.song.sections.${type}.name`)
  const labelOf = (i: number, list = sections) => {
    const sec = list[i]
    if (!sec) return ''
    const same = list.filter((x) => x.t === sec.t)
    return name(sec.t) + (same.length > 1 ? ` ${String(same.indexOf(sec) + 1)}` : '')
  }

  const moveTo = (id: string, to: number, keepFocus = false) => {
    const from = sections.findIndex((x) => x.id === id)
    if (from < 0 || to < 0 || to >= n || to === from) return
    const next = move(sections, from, to)
    if (keepFocus) refocus.current = id
    onChange(next)
    setLive(t('music.song.secMoved', { label: labelOf(to, next), pos: to + 1, total: n }))
  }
  const patch = (id: string, p: Partial<Section>) => {
    onChange(sections.map((x) => (x.id === id ? { ...x, ...p } : x)))
  }
  const add = (type: SectionType, at?: number) => {
    const next = [...sections]
    next.splice(at ?? next.length, 0, section(type))
    onChange(next)
    setLive(t('music.song.secAdded', { name: name(type) }))
    queueMicrotask(() => {
      last.current?.focus()
      last.current?.scrollIntoView?.({ block: 'center' })
    })
  }
  const remove = (i: number) => {
    const gone = sections[i]
    if (!gone) return
    const label = labelOf(i)
    onChange(sections.filter((x) => x !== gone))
    toast.show(t('music.song.secDeleted', { label }), 'neutral', {
      label: t('music.undo'),
      run: () => {
        onChange((prev) => (prev.some((x) => x.id === gone.id) ? prev : [...prev.slice(0, i), gone, ...prev.slice(i)]))
      },
    })
  }

  const drop = () => {
    const from = dragging
    const target = dropAt
    setDragging(null)
    setDropAt(null)
    if (!from || !target || target.id === from) return
    const fromIndex = sections.findIndex((x) => x.id === from)
    let to = sections.findIndex((x) => x.id === target.id) + (target.after ? 1 : 0)
    if (fromIndex < to) to--
    moveTo(from, to)
  }

  const parsed = paste === null ? null : parseLyrics(paste)

  return (
    <>
      <div className={c.fwarn}>
        {analysis.flags.map((f) => (
          <FlagRow
            key={f.id}
            flag={f}
            onFix={(fix) => {
              if (fix === 'addChorus') {
                const i = sections.findIndex((x) => x.t === 'Verse')
                add('Chorus', i >= 0 ? i + 1 : undefined)
              } else {
                onChange(sections.map((x) => ({ ...x, x: stripAccents(x.x) })))
                toast.show(t('music.song.accentsRemoved'), 'ok')
              }
            }}
          />
        ))}
      </div>
      {n === 0 ? (
        <EmptyState icon="music" title={t('music.song.noSection')}>
          {t('music.song.noSectionHelp')}
        </EmptyState>
      ) : (
        <ol className={c.secs} aria-label={t('music.song.sectionsList')}>
          {sections.map((sec, i) => {
            const label = labelOf(i)
            const warns = analysis.perSection[sec.id] ?? []
            const ls = lines(sec.x)
            const cls = [
              c.scard,
              warns.length ? c.scardW : '',
              dragging === sec.id ? m.dragging : '',
              dropAt?.id === sec.id ? (dropAt.after ? m.dropAfter : m.dropBefore) : '',
            ].join(' ')
            return (
              // oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- drag source and drop target; the grip with the arrow keys and the up/down buttons are the keyboard path
              <li
                key={sec.id}
                className={cls}
                draggable={armed === sec.id}
                onDragStart={(e: DragEvent) => {
                  e.dataTransfer.effectAllowed = 'move'
                  e.dataTransfer.setData('text/plain', sec.id)
                  setDragging(sec.id)
                }}
                onDragOver={(e) => {
                  if (!dragging || dragging === sec.id) return
                  e.preventDefault()
                  const r = e.currentTarget.getBoundingClientRect()
                  setDropAt({ id: sec.id, after: e.clientY > r.top + r.height / 2 })
                }}
                onDrop={(e) => {
                  e.preventDefault()
                  drop()
                }}
                onDragEnd={() => {
                  setArmed(null)
                  setDragging(null)
                  setDropAt(null)
                }}
              >
                <div className={c.sHead}>
                  <button
                    type="button"
                    id={`grip-${sec.id}`}
                    className={m.grip}
                    aria-label={t('music.song.gripAria', { label, pos: i + 1, total: n })}
                    title={t('music.song.gripTitle')}
                    onPointerDown={() => {
                      setArmed(sec.id)
                    }}
                    onPointerUp={() => {
                      setArmed(null)
                    }}
                    onKeyDown={(e) => {
                      if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return
                      e.preventDefault()
                      moveTo(sec.id, i + (e.key === 'ArrowUp' ? -1 : 1), true)
                    }}
                  >
                    <Icon name="grip" />
                  </button>
                  <span className={m.num} aria-hidden="true">
                    {i + 1}
                  </span>
                  <select
                    className={s.input}
                    aria-label={t('music.song.typeAria', { n: i + 1 })}
                    value={sec.t}
                    onChange={(e) => {
                      const type = e.target.value as SectionType
                      patch(sec.id, { t: type })
                      setLive(t('music.song.tagIs', { tag: type }))
                    }}
                  >
                    {SECTION_TYPES.map((type) => (
                      <option key={type} value={type}>
                        {name(type)} · [{type}]
                      </option>
                    ))}
                  </select>
                  <span className={c.stag} title={t('music.song.tagHelp')}>
                    [{sec.t}]
                  </span>
                  <span className={m.mv}>
                    <button type="button" className={s.iconbtn} disabled={i === 0} aria-label={t('music.song.up', { label })} onClick={() => { moveTo(sec.id, i - 1) }}>
                      <Icon name="up" size={16} />
                    </button>
                    <button type="button" className={s.iconbtn} disabled={i === n - 1} aria-label={t('music.song.down', { label })} onClick={() => { moveTo(sec.id, i + 1) }}>
                      <Icon name="down" size={16} />
                    </button>
                  </span>
                  <span className={c.sActs}>
                    <button
                      type="button"
                      className={s.iconbtn}
                      aria-label={t('music.song.dup', { label })}
                      onClick={() => {
                        const next = [...sections]
                        next.splice(i + 1, 0, section(sec.t, sec.x))
                        onChange(next)
                        setLive(t('music.song.secDup'))
                      }}
                    >
                      <Icon name="copy" size={16} />
                    </button>
                    <button type="button" className={s.iconbtn} aria-label={t('music.song.delSection', { label })} onClick={() => { remove(i) }}>
                      <Icon name="trash" size={16} />
                    </button>
                  </span>
                </div>
                <div className={c.sBody}>
                  <label className="sr-only" htmlFor={`tx-${sec.id}`}>
                    {t('music.song.textAria', { label })}
                  </label>
                  <textarea
                    id={`tx-${sec.id}`}
                    ref={i === n - 1 ? last : undefined}
                    className={s.input}
                    rows={Math.max(3, Math.min(10, ls.length + 1))}
                    value={sec.x}
                    placeholder={t(`music.song.sections.${sec.t}.ph`)}
                    spellCheck={false}
                    aria-describedby={`sf-${sec.id}`}
                    onChange={(e) => {
                      patch(sec.id, { x: e.target.value })
                    }}
                  />
                </div>
                <div id={`sf-${sec.id}`} className={c.sFoot}>
                  <span>
                    {t('music.song.lineCount', { count: ls.length })} · {t('music.song.charCount', { count: sec.x.length })}
                    {SECTION_META[sec.t].instrumental && ls.length === 0 ? ` · ${t('music.song.instrumental')}` : ''}
                  </span>
                  {warns.map((w) => (
                    <span key={w.id} className={c.sWarn}>
                      <Icon name="warn" size={14} />
                      {t(`music.song.secWarn.${w.id}`, { count: w.count ?? 0 })}
                    </span>
                  ))}
                </div>
              </li>
            )
          })}
        </ol>
      )}
      <div className={c.addrow}>
        <span id={addId} className={s.lbl}>
          {t('music.song.addSection')}
        </span>
        <div className={s.chips} role="group" aria-labelledby={addId}>
          {SECTION_TYPES.map((type) => (
            <button
              key={type}
              type="button"
              className={`${s.chip} ${c.chipS} ${c.chipAdd}`}
              aria-label={t('music.song.addAria', { name: name(type), tag: type })}
              onClick={() => {
                add(type)
              }}
            >
              <Icon name="plus" size={14} />[{type}]
            </button>
          ))}
        </div>
      </div>
      <div className={s.row}>
        <Button size="sm" icon="copy" onClick={() => { setPaste('') }}>
          {t('music.song.paste')}
        </Button>
        <Button
          size="sm"
          variant="ghost"
          icon="copy"
          onClick={() => {
            copy(lyricsText(sections), t('music.song.copyWhat'))
          }}
        >
          {t('music.song.copyLyrics')}
        </Button>
      </div>
      <details className={s.plain}>
        <summary>{t('music.song.rawSummary')}</summary>
        <pre className={c.rawbox} tabIndex={0} aria-label={t('music.song.rawAria')}>
          {lyricsText(sections) || t('music.song.rawEmpty')}
        </pre>
      </details>
      <p className="sr-only" role="status">
        {live}
      </p>
      <Dialog
        open={paste !== null}
        onClose={() => {
          setPaste(null)
        }}
        title={t('music.song.pasteTitle')}
        footer={
          <>
            <Button
              variant="ghost"
              onClick={() => {
                setPaste(null)
              }}
            >
              {t('common.cancel')}
            </Button>
            <Button
              variant="primary"
              disabled={!parsed || parsed.sections.length === 0}
              onClick={() => {
                if (!parsed?.sections.length) return
                onChange(parsed.sections)
                toast.show(t('music.song.pasted', { count: parsed.sections.length }), 'ok')
                setPaste(null)
              }}
            >
              {t('music.song.pasteGo')}
            </Button>
          </>
        }
      >
        <p className={s.hint}>{t('music.song.pasteHelp')}</p>
        <div className={s.field}>
          <label htmlFor="song-paste" className={s.lbl}>
            {t('music.song.pasteLabel')}
          </label>
          <textarea
            id="song-paste"
            className={`${s.input} ${c.pasteBox} ${m.monoArea}`}
            value={paste ?? ''}
            placeholder={'[verse]\nFirst line\nSecond line\n\n[chorus]\n…'}
            spellCheck={false}
            onChange={(e) => {
              setPaste(e.target.value)
            }}
          />
        </div>
        <p className={s.hint} role="status">
          {!parsed || parsed.sections.length === 0
            ? t('music.song.pasteNone')
            : [
                t('music.song.pasteFound', { count: parsed.sections.length }),
                parsed.fixes.length
                  ? t('music.song.pasteFixes', { list: parsed.fixes.slice(0, 6).join(' ; ') + (parsed.fixes.length > 6 ? '…' : '') })
                  : t('music.song.pasteNoFix'),
                parsed.unknown.length ? t('music.song.pasteUnknown', { list: parsed.unknown.join(', ') }) : '',
              ]
                .filter(Boolean)
                .join(' ')}
        </p>
      </Dialog>
    </>
  )
}
