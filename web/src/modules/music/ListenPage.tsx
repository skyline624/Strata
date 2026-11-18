import { useMutation } from '@tanstack/react-query'
import { useTask, useTaskLive } from '../../api/queries'
import { api } from '../../api/client'
import { useState } from 'react'
import { useDraft } from '../media/draft'
import { MediaPicker } from '../media/MediaPicker'
import { Player } from './Player'
import { mediaName } from '../media/api'
import { Button } from '../../ui/Button'
import { MusicHeader } from './MusicHeader'
import { usePlaylists, usePlaylist, useTrackOps } from './api'
import s from '../media/Studio.module.css'

type Slot = 'reference' | 'a' | 'b'
interface Audio { id: string; name: string; taskId?: string }
const empty: Audio = { id: '', name: '' }
const initial = { reference: empty, a: empty, b: empty, retained: '' as Slot | '', style: '', lyrics: '', exclude: '', notes: '' }
const titles = { reference: 'Référence', a: 'Prise A', b: 'Prise B' }

function PublishTake({ playlistId, mediaId }: { playlistId: string; mediaId: string }) {
  const playlist = usePlaylist(playlistId)
  const ops = useTrackOps(playlistId)
  const [trackId, setTrack] = useState('')
  const [message, setMessage] = useState('')
  async function publish() {
    setMessage('')
    try {
      if (!playlist.data?.tracks.find(t => t.id === trackId)?.takes.includes(mediaId))
        await ops.addTakes.mutateAsync({ trackId, mediaIds: [mediaId] })
      await ops.retain.mutateAsync({ trackId, mediaId })
      setMessage('Prise retenue dans la playlist.')
    } catch (e) { setMessage(String(e)) }
  }
  return <div className={s.row}><label>Morceau <select value={trackId} onChange={e => { setTrack(e.target.value); setMessage('') }}>
    <option value="">Choisir le morceau</option>{playlist.data?.tracks.map(t => <option key={t.id} value={t.id}>{t.title}</option>)}</select></label>
    <Button disabled={!trackId || ops.addTakes.isPending || ops.retain.isPending} onClick={() => void publish()}>Y retenir cette prise</Button>
    <span role="status">{message}</span></div>
}

interface Proposal { style: string; paroles: string; exclure: string }
interface Analysis { mediaId: string; vocals: string; backing: string; fiche: object; lyrics?: string; proposition: Proposal }

function AnalysisResult({ id, audio, apply }: { id: string; audio: Audio; apply: (p: Proposal) => void }) {
  const task = useTask(id)
  useTaskLive(id, task.data?.state === 'Queued' || task.data?.state === 'Running')
  const result = task.data?.resultJson ? JSON.parse(task.data.resultJson) as Analysis : null
  return <div><p role="status">{task.data?.stage} · {task.data?.state}</p>
    {(task.error || task.data?.error) && <p role="alert">{task.error?.message || task.data?.error}</p>}
    {result?.mediaId === audio.id && <><Player mediaId={result.vocals} label="Voix séparée" seconds={null} />
      <Player mediaId={result.backing} label="Accompagnement" seconds={null} />
      {result.lyrics && <details><summary>Paroles de la référence</summary><pre>{result.lyrics}</pre></details>}
      <details><summary>Fiche d’analyse</summary><pre>{JSON.stringify(result.fiche, null, 2)}</pre></details>
      <Button onClick={() => apply(result.proposition)}>Reprendre la proposition Suno</Button></>}
  </div>
}

function AnalyzeAudio({ audio, started, apply }: { audio: Audio; started: (id: string) => void; apply: (p: Proposal) => void }) {
  const [lyrics, requestLyrics] = useState(false)
  const analyze = useMutation({ mutationFn: () => api<{ taskId: string }>(`/api/music/listen/${audio.id}?lyrics=${String(lyrics)}`, { method: 'POST' }),
    onSuccess: reply => started(reply.taskId) })
  return <><label><input type="checkbox" checked={lyrics} onChange={e => requestLyrics(e.target.checked)} />Relever aussi les paroles</label><Button loading={analyze.isPending} onClick={() => analyze.mutate()}>Séparer et analyser</Button>
    {analyze.error && <p role="alert">{analyze.error.message}</p>}
    {audio.taskId && <AnalysisResult id={audio.taskId} audio={audio} apply={apply} />}</>
}

function CompareTake({ reference, take, proposal, apply }: { reference: string; take: string; proposal: Proposal; apply: (p: Proposal) => void }) {
  const comparison = useMutation({
    mutationFn: () => api<{ score: number; suggestions: { texte: string; raison: string }[]; proposition_corrigee: Proposal }>('/api/music/listen/suno/compare', {
      method: 'POST', body: { reference, take, proposal: { style: proposal.style, lyrics: proposal.paroles, exclude: proposal.exclure } },
    }),
  })
  return <div><Button loading={comparison.isPending} onClick={() => comparison.mutate()}>Comparer à la référence</Button>
    {comparison.error && <p role="alert">{comparison.error.message}</p>}
    {comparison.data && <><p>Similarité avec la référence · {comparison.data.score}/100</p>
      {comparison.data.suggestions.map((s, i) => <p key={i}>{s.texte} · {s.raison}</p>)}
      <Button onClick={() => apply(comparison.data.proposition_corrigee)}>Utiliser la proposition corrigée</Button></>}</div>
}

interface Finding { code: string; message: string }
interface Validation { valide: boolean; erreurs: Finding[]; avertissements: Finding[] }

function ValidateProposal({ style, lyrics, exclude }: { style: string; lyrics: string; exclude: string }) {
  const validation = useMutation({
    mutationFn: () => api<Validation>('/api/music/listen/suno/validate', {
      method: 'POST', body: { style, lyrics, exclude },
    }),
  })
  return <div>
    <Button loading={validation.isPending} onClick={() => validation.mutate()}>Valider la proposition Suno</Button>
    {validation.error && <p role="alert">{validation.error.message}</p>}
    {validation.data && <div role="status"><p>{validation.data.valide ? 'Proposition valide.' : 'Proposition à corriger.'}</p>
      {[...validation.data.erreurs, ...validation.data.avertissements].map((issue, i) => <p key={i}>{issue.message}</p>)}</div>}
  </div>
}

export function ListenPage() {
  const [draft, set] = useDraft('sia.music.listen', initial)
  const [slot, choose] = useState<Slot | null>(null)
  const [playlist, setPlaylist] = useState('')
  const playlists = usePlaylists()
  return <><MusicHeader title="Écoute" lead="Comparez la référence et deux prises, ajustez la proposition Suno et retenez une prise dans une playlist." />
    <section className={s.stack}>{(['reference', 'a', 'b'] as const).map(key => <fieldset className={s.panel} key={key}><legend>{titles[key]}</legend>
      <Button onClick={() => choose(key)}>{draft[key].name || 'Choisir un fichier audio'}</Button>
      {draft[key].id && <><Player key={draft[key].id} mediaId={draft[key].id} label={titles[key]} seconds={null} />
        <AnalyzeAudio key={draft[key].id} audio={draft[key]} started={taskId => {
          const id = draft[key].id
          set(d => d[key].id === id ? { ...d, [key]: { ...d[key], taskId } } : d)
        }} apply={p => set(d => ({ ...d, style: p.style, lyrics: p.paroles, exclude: p.exclure }))} />
        {key !== 'reference' && draft.reference.taskId && draft[key].taskId && <CompareTake
          key={JSON.stringify([draft.reference.taskId, draft[key].taskId, draft.style, draft.lyrics, draft.exclude])}
          reference={draft.reference.taskId} take={draft[key].taskId}
          proposal={{ style: draft.style, paroles: draft.lyrics, exclure: draft.exclude }}
          apply={p => set(d => ({ ...d, style: p.style, lyrics: p.paroles, exclude: p.exclure }))} />}
        {key !== 'reference' && <label><input type="radio" checked={draft.retained === key} onChange={() => set({ ...draft, retained: key })} />Retenir cette prise</label>}</>}
    </fieldset>)}
    <MediaPicker open={!!slot} onClose={() => choose(null)} kind="audio" title={slot ? titles[slot] : ''} onPick={m => {
      if (slot) set(d => ({ ...d, [slot]: { id: m.id, name: mediaName(m) }, retained: d.retained === slot ? '' : d.retained }))
      choose(null)
    }} />
    {([{ key: 'notes', label: 'Notes d’écoute', limit: 8000 }, { key: 'style', label: 'Style Suno', limit: 1000 },
      { key: 'exclude', label: 'Styles à exclure', limit: 1000 }, { key: 'lyrics', label: 'Paroles et sections', limit: 5000 }] as const).map(f =>
      <label key={f.key} className={s.field}>{f.label} ({draft[f.key].length}/{f.limit})<textarea className={s.input} maxLength={f.limit} value={draft[f.key]} onChange={e => set({ ...draft, [f.key]: e.target.value })} /></label>)}
    <ValidateProposal key={JSON.stringify([draft.style, draft.lyrics, draft.exclude])} style={draft.style} lyrics={draft.lyrics} exclude={draft.exclude} />
    {draft.retained && <><label>Playlist <select value={playlist} onChange={e => setPlaylist(e.target.value)}><option value="">Choisir la playlist</option>
      {playlists.data?.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></label>
      {playlist && <PublishTake key={playlist + draft[draft.retained].id} playlistId={playlist} mediaId={draft[draft.retained].id} />}</>}
    </section></>
}
