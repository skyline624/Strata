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
interface Audio { id: string; name: string }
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

export function ListenPage() {
  const [draft, set] = useDraft('sia.music.listen', initial)
  const [slot, choose] = useState<Slot | null>(null)
  const [playlist, setPlaylist] = useState('')
  const playlists = usePlaylists()
  return <><MusicHeader title="Écoute" lead="Comparez la référence et deux prises, ajustez la proposition Suno et retenez une prise dans une playlist." />
    <section className={s.stack}>{(['reference', 'a', 'b'] as const).map(key => <fieldset className={s.panel} key={key}><legend>{titles[key]}</legend>
      <Button onClick={() => choose(key)}>{draft[key].name || 'Choisir un fichier audio'}</Button>
      {draft[key].id && <><Player key={draft[key].id} mediaId={draft[key].id} label={titles[key]} seconds={null} />
        {key !== 'reference' && <label><input type="radio" checked={draft.retained === key} onChange={() => set({ ...draft, retained: key })} />Retenir cette prise</label>}</>}
    </fieldset>)}
    <MediaPicker open={!!slot} onClose={() => choose(null)} kind="audio" title={slot ? titles[slot] : ''} onPick={m => {
      if (slot) set(d => ({ ...d, [slot]: { id: m.id, name: mediaName(m) }, retained: d.retained === slot ? '' : d.retained }))
      choose(null)
    }} />
    {([{ key: 'notes', label: 'Notes d’écoute', limit: 8000 }, { key: 'style', label: 'Style Suno', limit: 1000 },
      { key: 'exclude', label: 'Styles à exclure', limit: 1000 }, { key: 'lyrics', label: 'Paroles et sections', limit: 5000 }] as const).map(f =>
      <label key={f.key} className={s.field}>{f.label} ({draft[f.key].length}/{f.limit})<textarea className={s.input} maxLength={f.limit} value={draft[f.key]} onChange={e => set({ ...draft, [f.key]: e.target.value })} /></label>)}
    {draft.retained && <><label>Playlist <select value={playlist} onChange={e => setPlaylist(e.target.value)}><option value="">Choisir la playlist</option>
      {playlists.data?.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></label>
      {playlist && <PublishTake key={playlist + draft[draft.retained].id} playlistId={playlist} mediaId={draft[draft.retained].id} />}</>}
    </section></>
}
