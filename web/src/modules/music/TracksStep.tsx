import { useState, type DragEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useMe } from '../../api/queries'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Dialog } from '../../ui/Dialog'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { useToast } from '../../ui/Toast'
import { ConfirmDialog, type Confirm } from '../audio/ConfirmDialog'
import type { MediaItem } from '../media/api'
import { KeyValue } from '../media/kit'
import s from '../media/Studio.module.css'
import { useImportFiles, useImportFolder, useTrackOps, type ImportResult, type PlaylistDetail, type Track } from './api'
import { MobileBar } from './Bits'
import { DropZone, FileButton } from './FilePicker'
import { isAudioFile, isDescriptionFile } from './names'
import m from './Music.module.css'
import { Player } from './Player'
import { length, move, trackLabel, type StepKey } from './util'

interface Props {
  playlist: PlaylistDetail
  info: Map<string, MediaItem>
  goto: (step: StepKey) => void
  /** Ask the LLM for title proposals. */
  onProposeTitles: () => void
  proposing: boolean
}

const takeName = (info: Map<string, MediaItem>, id: string) => info.get(id)?.originalName ?? id

/** What an import did, file by file, grouped by track. */
function ImportReport({ result, tracks, onClose }: { result: ImportResult; tracks: Track[]; onClose: () => void }) {
  const { t } = useTranslation()
  const groups = new Map<string, { files: string[]; created: boolean }>()
  for (const f of result.imported) {
    const g = groups.get(f.trackId) ?? { files: [], created: false }
    g.files.push(f.fileName)
    g.created ||= f.newTrack
    groups.set(f.trackId, g)
  }
  const created = [...groups.values()].filter((g) => g.created).length
  return (
    <section className={`${s.card} ${m.report}`} aria-labelledby="music-report" role="status">
      <div className={m.chead}>
        <h3 id="music-report">{t('music.import.title')}</h3>
        <Button size="sm" variant="ghost" icon="x" onClick={onClose} aria-label={t('music.import.close')} />
      </div>
      <p>
        {t('music.import.summary', { files: result.imported.length, created, joined: groups.size - created, skipped: result.skipped.length })}
      </p>
      {groups.size > 0 && (
        <ul className={m.reportList}>
          {[...groups].map(([trackId, g]) => {
            const track = tracks.find((x) => x.id === trackId)
            return (
              <li key={trackId}>
                <b>{track ? trackLabel(track) : trackId}</b>
                <Badge tone={g.created ? 'accent' : 'ok'}>{g.created ? t('music.import.newTrack') : t('music.import.joined')}</Badge>
                <span className={m.reportFiles}>{g.files.join(', ')}</span>
              </li>
            )
          })}
        </ul>
      )}
      {result.skipped.length > 0 && (
        <Notice tone="warn" title={t('music.import.skipped', { count: result.skipped.length })}>
          <ul className={m.reportList}>
            {result.skipped.map((f, i) => (
              <li key={`${f.fileName}${String(i)}`}>
                <b>{f.fileName}</b>
                <span className={m.reportFiles}>{f.reason}</span>
              </li>
            ))}
          </ul>
        </Notice>
      )}
    </section>
  )
}

function MoveTake({ others, onMove }: { others: Track[]; onMove: (toTrackId: string) => void }) {
  const { t } = useTranslation()
  const [to, setTo] = useState('')
  return (
    <span className={m.moveTake}>
      <select
        className={`${s.input} ${m.moveSel}`}
        aria-label={t('music.takes.moveTo')}
        value={to}
        onChange={(e) => {
          setTo(e.target.value)
        }}
      >
        <option value="">{t('music.takes.moveTo')}</option>
        {others.map((o) => (
          <option key={o.id} value={o.id}>
            {o.position + 1}. {trackLabel(o)}
          </option>
        ))}
      </select>
      <Button
        size="sm"
        disabled={!to}
        onClick={() => {
          onMove(to)
          setTo('')
        }}
      >
        {t('music.takes.move')}
      </Button>
    </span>
  )
}

interface RowProps {
  track: Track
  index: number
  total: number
  open: boolean
  info: Map<string, MediaItem>
  others: Track[]
  drop: 'before' | 'after' | null
  dragging: boolean
  onToggle: () => void
  onRename: (title: string) => void
  onShift: (delta: number) => void
  onDelete: () => void
  onRetain: (mediaId: string) => void
  onDeleteTake: (mediaId: string) => void
  onAddTakes: (files: File[]) => void
  onMoveTake: (mediaId: string, toTrackId: string) => void
  onMerge: (intoTrackId: string) => void
  onDragStart: () => void
  onDragOver: (after: boolean) => void
  onDragEnd: () => void
  onDrop: () => void
}

function TrackRow(p: RowProps) {
  const { t } = useTranslation()
  const { track, index, total, info } = p
  const [armed, setArmed] = useState(false)
  const [mergeInto, setMergeInto] = useState('')
  const label = trackLabel(track)
  const retained = track.retainedTakeMediaId
  const rank = retained ? track.takes.indexOf(retained) + 1 : 0
  const retainedSeconds = retained ? (info.get(retained)?.durationSeconds ?? null) : null
  const cls = [s.card, m.trk, p.dragging ? m.dragging : '', p.drop === 'before' ? m.dropBefore : '', p.drop === 'after' ? m.dropAfter : ''].join(' ')

  return (
    // oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- drag source and drop target; the grip with the arrow keys and the up/down buttons are the keyboard path
    <li
      className={cls}
      draggable={armed}
      onDragStart={(e: DragEvent) => {
        e.dataTransfer.effectAllowed = 'move'
        e.dataTransfer.setData('text/plain', track.id)
        p.onDragStart()
      }}
      onDragOver={(e) => {
        const r = e.currentTarget.getBoundingClientRect()
        p.onDragOver(e.clientY > r.top + r.height / 2)
        e.preventDefault()
      }}
      onDrop={(e) => {
        e.preventDefault()
        p.onDrop()
      }}
      onDragEnd={() => {
        setArmed(false)
        p.onDragEnd()
      }}
    >
      <div className={m.trkHead}>
        <button
          type="button"
          className={m.grip}
          aria-label={t('music.tracks.gripAria', { title: label, pos: index + 1, total })}
          title={t('music.tracks.gripTitle')}
          onPointerDown={() => {
            setArmed(true)
          }}
          onPointerUp={() => {
            setArmed(false)
          }}
          onKeyDown={(e) => {
            if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return
            e.preventDefault()
            p.onShift(e.key === 'ArrowUp' ? -1 : 1)
          }}
        >
          <Icon name="grip" />
        </button>
        <span className={m.num} aria-hidden="true">
          {String(index + 1).padStart(2, '0')}
        </span>
        <label className="sr-only" htmlFor={`ti-${track.id}`}>
          {t('music.tracks.titleLabel', { n: index + 1 })}
        </label>
        <input
          key={`${track.id}|${track.title}`}
          id={`ti-${track.id}`}
          className={s.input}
          defaultValue={track.title}
          maxLength={200}
          placeholder={t('music.tracks.titlePlaceholder')}
          onBlur={(e) => {
            const v = e.target.value.trim()
            if (v && v !== track.title) p.onRename(v)
            else e.target.value = track.title
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur()
          }}
        />
        <span className={m.mv}>
          <button type="button" className={s.iconbtn} disabled={index === 0} aria-label={t('music.tracks.up', { title: label })} onClick={() => { p.onShift(-1) }}>
            <Icon name="up" size={16} />
          </button>
          <button type="button" className={s.iconbtn} disabled={index === total - 1} aria-label={t('music.tracks.down', { title: label })} onClick={() => { p.onShift(1) }}>
            <Icon name="down" size={16} />
          </button>
        </span>
        <Button size="sm" variant="ghost" aria-expanded={p.open} aria-controls={`tk-${track.id}`} onClick={p.onToggle} className={m.toggle}>
          {t('music.takeCount', { count: track.takes.length })}
          <Icon name="chevron" size={16} />
        </Button>
        <button type="button" className={s.iconbtn} aria-label={t('music.tracks.delete', { title: label })} onClick={p.onDelete}>
          <Icon name="trash" size={16} />
        </button>
      </div>
      {track.titleProposals.length > 0 && (
        <div className={m.proposals}>
          <span className={s.hint}>{t('music.tracks.proposals')}</span>
          {track.titleProposals.map((title) => (
            <button key={title} type="button" className={s.chip} onClick={() => { p.onRename(title) }}>
              {title}
            </button>
          ))}
        </div>
      )}
      <div className={m.trkSub}>
        <div className={m.meta}>
          {track.originalTitle && <span>{t('music.tracks.original', { title: track.originalTitle })}</span>}
          {retained && (
            <Badge tone="ok">{t('music.tracks.keptBadge', { n: rank })}</Badge>
          )}
        </div>
        {track.takes.length === 0 ? (
          <div className={m.lack}>
            <Icon name="warn" size={16} />
            <span>{t('music.tracks.noTake')}</span>
            <FileButton label={t('music.takes.add')} icon="plus" size="sm" onFiles={p.onAddTakes} accept="audio/*" ariaLabel={t('music.takes.addAria', { title: label })} />
          </div>
        ) : retained ? (
          <Player mediaId={retained} seconds={retainedSeconds} label={t('music.tracks.playerLabel', { title: label, n: rank })} />
        ) : (
          <div className={m.lack}>
            <Icon name="warn" size={16} />
            <span>{t('music.tracks.pickOne', { count: track.takes.length })}</span>
            {!p.open && (
              <Button size="sm" onClick={p.onToggle}>
                {t('music.tracks.listen')}
              </Button>
            )}
          </div>
        )}
      </div>
      {p.open && (
        <div className={m.trkTakes} id={`tk-${track.id}`}>
          <h3>
            <span>{t('music.takes.heading')}</span>
            <FileButton label={t('music.takes.add')} icon="plus" size="sm" onFiles={p.onAddTakes} accept="audio/*" ariaLabel={t('music.takes.addAria', { title: label })} />
          </h3>
          {track.takes.length === 0 ? (
            <p className={s.hint}>{t('music.takes.none')}</p>
          ) : (
            <fieldset className={m.fieldset}>
              <legend className="sr-only">{t('music.takes.legend', { title: label })}</legend>
              <ul className={m.takeList}>
                {track.takes.map((id, j) => {
                  const on = retained === id
                  return (
                    <li key={id} className={`${m.tk} ${on ? m.kept : ''}`}>
                      <div className={m.tkHead}>
                        <span className={m.rad}>
                          <input
                            type="radio"
                            id={`r-${track.id}-${id}`}
                            name={`keep-${track.id}`}
                            checked={on}
                            onChange={() => {
                              p.onRetain(id)
                            }}
                          />
                          <label htmlFor={`r-${track.id}-${id}`}>{on ? t('music.takes.takeKept', { n: j + 1 }) : t('music.takes.take', { n: j + 1 })}</label>
                        </span>
                        <span className={m.nm} title={takeName(info, id)}>
                          {takeName(info, id)}
                        </span>
                        <span className={m.soonChip} title={t('music.listen.chipHelp')}>
                          <Icon name="headphones" size={14} />
                          {t('music.listen.chip')}
                        </span>
                        <span className={m.tkActions}>
                          {p.others.length > 0 && <MoveTake others={p.others} onMove={(to) => { p.onMoveTake(id, to) }} />}
                          <button type="button" className={s.iconbtn} aria-label={t('music.takes.delete', { n: j + 1, title: label })} onClick={() => { p.onDeleteTake(id) }}>
                            <Icon name="trash" size={16} />
                          </button>
                        </span>
                      </div>
                      <Player mediaId={id} seconds={info.get(id)?.durationSeconds ?? null} label={t('music.tracks.playerLabel', { title: label, n: j + 1 })} />
                    </li>
                  )
                })}
              </ul>
            </fieldset>
          )}
          {p.others.length > 0 && (
            <div className={m.mergeRow}>
              <label htmlFor={`merge-${track.id}`}>{t('music.tracks.mergeInto')}</label>
              <select
                id={`merge-${track.id}`}
                className={`${s.input} ${m.moveSel}`}
                value={mergeInto}
                onChange={(e) => {
                  setMergeInto(e.target.value)
                }}
              >
                <option value="">{t('music.tracks.mergePick')}</option>
                {p.others.map((o) => (
                  <option key={o.id} value={o.id}>
                    {o.position + 1}. {trackLabel(o)}
                  </option>
                ))}
              </select>
              <Button
                size="sm"
                disabled={!mergeInto}
                onClick={() => {
                  p.onMerge(mergeInto)
                  setMergeInto('')
                }}
              >
                {t('music.tracks.merge')}
              </Button>
            </div>
          )}
        </div>
      )}
    </li>
  )
}

/** Step 1: the tracks, their takes, the choice of one take per track. */
export function TracksStep({ playlist, info, goto, onProposeTitles, proposing }: Props) {
  const { t } = useTranslation()
  const toast = useToast()
  const me = useMe().data
  const ops = useTrackOps(playlist.id)
  const upload = useImportFiles(playlist.id)
  const folder = useImportFolder(playlist.id)
  const tracks = playlist.tracks
  const [open, setOpen] = useState<Set<string>>(() => new Set(tracks[0] ? [tracks[0].id] : []))
  const [sent, setSent] = useState<number | null>(null)
  const [report, setReport] = useState<ImportResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [confirm, setConfirm] = useState<Confirm | null>(null)
  const [folderOpen, setFolderOpen] = useState(false)
  const [path, setPath] = useState('')
  const [live, setLive] = useState('')
  const [dragging, setDragging] = useState<string | null>(null)
  const [dropAt, setDropAt] = useState<{ id: string; after: boolean } | null>(null)

  const isAdmin = me?.role === 'Admin'
  const kept = tracks.filter((x) => x.retainedTakeMediaId)
  const missing = tracks.filter((x) => !x.retainedTakeMediaId)
  const takesTotal = tracks.reduce((n, x) => n + x.takes.length, 0)
  const keptSeconds = kept.reduce((n, x) => n + (info.get(x.retainedTakeMediaId ?? '')?.durationSeconds ?? 0), 0)
  const fail = (e: unknown) => {
    toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
  }

  const toggle = (id: string) => {
    setOpen((o) => {
      const n = new Set(o)
      if (!n.delete(id)) n.add(id)
      return n
    })
  }

  const importFiles = (files: File[], trackId?: string) => {
    const usable = files.filter((f) => isAudioFile(f) || (!trackId && isDescriptionFile(f.name)))
    if (usable.length === 0 || !usable.some(isAudioFile)) {
      toast.show(t('music.import.noAudio'), 'danger')
      return
    }
    setError(null)
    setSent(0)
    // What is not sent (an image of the folder...) is still told in the report.
    const unsent = files.filter((f) => !usable.includes(f)).map((f) => ({ fileName: f.name, reason: t('music.import.notSent') }))
    upload.mutate(
      { files: usable, ...(trackId ? { trackId } : {}), onProgress: setSent },
      {
        onSuccess: (r) => {
          if (trackId) {
            toast.show(t('music.import.takesAdded', { count: r.imported.length }), 'ok')
            setOpen((o) => new Set(o).add(trackId))
          } else setReport({ ...r, skipped: [...r.skipped, ...unsent] })
        },
        onError: (e) => {
          setError(errorMessage(e, t('music.import.failed')))
        },
        onSettled: () => {
          setSent(null)
        },
      },
    )
  }

  const importFromServer = () => {
    folder.mutate(path.trim(), {
      onSuccess: (r) => {
        setFolderOpen(false)
        setReport(r)
      },
    })
  }

  const shift = (id: string, delta: number) => {
    const from = tracks.findIndex((x) => x.id === id)
    const to = from + delta
    const next = move(tracks, from, to)
    const moved = tracks[from]
    if (next === tracks || !moved) return
    ops.cache.setTracks(next.map((x, i) => ({ ...x, position: i })))
    ops.order.mutate(next.map((x) => x.id))
    setLive(t('music.tracks.moved', { title: trackLabel(moved), pos: to + 1, total: tracks.length }))
  }

  const commitDrop = () => {
    const id = dragging
    const target = dropAt
    setDragging(null)
    setDropAt(null)
    if (!id || !target) return
    const from = tracks.findIndex((x) => x.id === id)
    let to = tracks.findIndex((x) => x.id === target.id) + (target.after ? 1 : 0)
    if (from < to) to--
    shift(id, to - from)
  }

  /** Put a deleted track back where it was, with its takes and its retained one. */
  const restoreTrack = async (track: Track) => {
    try {
      let list = await ops.add.mutateAsync({ title: track.title, originalTitle: track.originalTitle, artist: track.artist, notes: track.notes })
      const id = list.at(-1)?.id
      if (!id) return
      if (track.takes.length > 0) list = await ops.addTakes.mutateAsync({ trackId: id, mediaIds: track.takes })
      if (track.retainedTakeMediaId) list = await ops.retain.mutateAsync({ trackId: id, mediaId: track.retainedTakeMediaId })
      if (track.position < list.length - 1) await ops.order.mutateAsync(move(list, list.length - 1, track.position).map((x) => x.id))
    } catch (e) {
      fail(e)
    }
  }

  const deleteTrack = (track: Track) => {
    ops.remove.mutate(track.id, {
      onSuccess: () => {
        toast.show(t('music.tracks.deleted', { title: trackLabel(track) }), 'neutral', {
          label: t('music.undo'),
          run: () => {
            void restoreTrack(track)
          },
        })
      },
      onError: fail,
    })
  }

  const deleteTake = (track: Track, mediaId: string) => {
    const wasRetained = track.retainedTakeMediaId === mediaId
    ops.removeTake.mutate(
      { trackId: track.id, mediaId },
      {
        onSuccess: () => {
          toast.show(t('music.takes.deleted'), 'neutral', {
            label: t('music.undo'),
            run: () => {
              void (async () => {
                try {
                  await ops.addTakes.mutateAsync({ trackId: track.id, mediaIds: [mediaId] })
                  if (wasRetained) await ops.retain.mutateAsync({ trackId: track.id, mediaId })
                } catch (e) {
                  fail(e)
                }
              })()
            },
          })
        },
        onError: fail,
      },
    )
  }

  const askMerge = (from: Track, intoId: string) => {
    const into = tracks.find((x) => x.id === intoId)
    if (!into) return
    setConfirm({
      title: t('music.tracks.mergeTitle'),
      body: t('music.tracks.mergeBody', { from: trackLabel(from), into: trackLabel(into) }),
      label: t('music.tracks.merge'),
      run: async () => {
        await ops.merge.mutateAsync({ intoTrackId: into.id, trackIds: [from.id] })
        setOpen((o) => new Set(o).add(into.id))
        toast.show(t('music.tracks.merged', { into: trackLabel(into) }), 'ok')
      },
    })
  }

  const moveTake = (mediaId: string, toTrackId: string) => {
    ops.moveTake.mutate(
      { mediaId, toTrackId },
      {
        onSuccess: () => {
          setOpen((o) => new Set(o).add(toTrackId))
          toast.show(t('music.takes.moved'), 'ok')
        },
        onError: fail,
      },
    )
  }

  const ready = kept.length > 0
  const toolbar = (
    <div className={m.tbar}>
      <h2>
        {t('music.tracks.heading')} <span className={s.muted}>({tracks.length})</span>
      </h2>
      <FileButton label={t('music.import.button')} icon="upload" size="sm" accept="audio/*,.txt" onFiles={importFiles} ariaLabel={t('music.import.buttonAria')} />
      <FileButton label={t('music.files.folder')} icon="folder" size="sm" folder onFiles={importFiles} ariaLabel={t('music.files.folderAria')} />
      {isAdmin && (
        <Button size="sm" icon="cpu" onClick={() => { setFolderOpen(true) }}>
          {t('music.import.serverFolder')}
        </Button>
      )}
      <Button size="sm" variant="ghost" icon="sparkle" loading={proposing} disabled={tracks.length === 0} title={t('music.tracks.proposeHelp')} onClick={onProposeTitles}>
        {t('music.tracks.propose')}
      </Button>
    </div>
  )

  return (
    <div className={s.createGrid}>
      <div>
        <div className={m.soonbar}>
          <Icon name="info" size={18} />
          <span>
            <b>{t('music.listen.barTitle')}</b> {t('music.listen.barText')}
          </span>
        </div>
        {toolbar}
        <p className={s.hint} id="music-reorder-hint" style={{ margin: '-0.25rem 0 var(--space-3)' }}>
          {t('music.tracks.reorderHint')}
        </p>
        {sent !== null && (
          <div className={m.sending}>
            <Progress value={sent * 100} max={100} label={t('music.import.sending')} valueText={t('music.import.sendingValue', { pct: Math.round(sent * 100) })} />
          </div>
        )}
        {error && (
          <Notice tone="danger" alert>
            {error}
          </Notice>
        )}
        {report && <ImportReport result={report} tracks={tracks} onClose={() => { setReport(null) }} />}
        {tracks.length === 0 ? (
          <div className={`${s.card} ${m.cardPad}`}>
            <DropZone onFiles={importFiles} title={t('music.tracks.emptyTitle')} hint={t('music.tracks.emptyHint')} disabled={sent !== null}>
              {isAdmin && (
                <Button icon="cpu" onClick={() => { setFolderOpen(true) }}>
                  {t('music.import.serverFolder')}
                </Button>
              )}
            </DropZone>
          </div>
        ) : (
          <ol className={m.tlist} aria-label={t('music.tracks.listLabel')} aria-describedby="music-reorder-hint">
            {tracks.map((track, i) => (
              <TrackRow
                key={track.id}
                track={track}
                index={i}
                total={tracks.length}
                open={open.has(track.id)}
                info={info}
                others={tracks.filter((x) => x.id !== track.id)}
                drop={dropAt?.id === track.id ? (dropAt.after ? 'after' : 'before') : null}
                dragging={dragging === track.id}
                onToggle={() => { toggle(track.id) }}
                onRename={(title) => { ops.rename.mutate({ trackId: track.id, title }, { onError: fail }) }}
                onShift={(d) => { shift(track.id, d) }}
                onDelete={() => { deleteTrack(track) }}
                onRetain={(mediaId) => { ops.retain.mutate({ trackId: track.id, mediaId }, { onError: fail }) }}
                onDeleteTake={(mediaId) => { deleteTake(track, mediaId) }}
                onAddTakes={(files) => { importFiles(files, track.id) }}
                onMoveTake={moveTake}
                onMerge={(into) => { askMerge(track, into) }}
                onDragStart={() => { setDragging(track.id) }}
                onDragOver={(after) => { if (dragging && dragging !== track.id) setDropAt({ id: track.id, after }) }}
                onDragEnd={() => { setDragging(null); setDropAt(null) }}
                onDrop={commitDrop}
              />
            ))}
          </ol>
        )}
        <p className="sr-only" role="status">
          {live}
        </p>
      </div>
      <aside className={`${s.card} ${s.launch}`} aria-labelledby="music-where">
        <h2 id="music-where">{t('music.tracks.where')}</h2>
        <Progress value={kept.length} max={Math.max(1, tracks.length)} label={t('music.tracks.keptProgress')} valueText={`${String(kept.length)} / ${String(tracks.length)}`} tone={tracks.length > 0 && kept.length === tracks.length ? 'ok' : 'accent'} />
        {tracks.length > 0 && missing.length > 0 && (
          <Notice tone="warn" title={t('music.tracks.missing', { count: missing.length })}>
            {missing.slice(0, 3).map(trackLabel).join(', ')}
            {missing.length > 3 ? '…' : ''}. {kept.length > 0 ? t('music.tracks.missingIgnored') : ''}
          </Notice>
        )}
        {tracks.length > 0 && missing.length === 0 && <Notice tone="ok" title={t('music.tracks.allKept')} />}
        <KeyValue
          rows={[
            [t('music.tracks.sumTracks'), String(tracks.length)],
            [t('music.tracks.sumTakes'), String(takesTotal)],
            [t('music.tracks.sumLength'), keptSeconds > 0 ? length(keptSeconds) : '—'],
          ]}
        />
        <div className={s.goDesktop}>
          <Button variant="primary" size="lg" block disabled={!ready} onClick={() => { goto('recomposer') }}>
            {t('music.tracks.next')}
            <Icon name="arrow" size={16} />
          </Button>
        </div>
        <p className={`${s.hint} ${s.goDesktop}`}>{ready ? t('music.tracks.nextHint') : t('music.tracks.nextNeeds')}</p>
      </aside>
      <MobileBar label={t('music.tracks.keptShort')} value={`${String(kept.length)} / ${String(tracks.length)}`}>
        <Button variant="primary" size="lg" disabled={!ready} onClick={() => { goto('recomposer') }}>
          {t('music.steps.recomposer')}
        </Button>
      </MobileBar>
      <ConfirmDialog target={confirm} onClose={() => { setConfirm(null) }} />
      <Dialog
        open={folderOpen}
        onClose={() => { setFolderOpen(false) }}
        title={t('music.import.serverFolder')}
        footer={
          <>
            <Button variant="ghost" onClick={() => { setFolderOpen(false) }}>
              {t('common.cancel')}
            </Button>
            <Button variant="primary" loading={folder.isPending} disabled={!path.trim()} onClick={importFromServer}>
              {t('music.import.serverGo')}
            </Button>
          </>
        }
      >
        <p>{t('music.import.serverHelp')}</p>
        {folder.isError && (
          <Notice tone="danger" alert>
            {errorMessage(folder.error, t('music.import.failed'))}
          </Notice>
        )}
        <div className={s.field}>
          <label htmlFor="music-folder-path">{t('music.import.serverPath')}</label>
          <input
            id="music-folder-path"
            className={s.input}
            value={path}
            placeholder="/srv/musique/neon-highway"
            onChange={(e) => {
              setPath(e.target.value)
            }}
          />
        </div>
      </Dialog>
    </div>
  )
}
