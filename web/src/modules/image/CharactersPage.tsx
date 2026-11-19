import { CreativeResult } from './CreativeResult'
import { useTask, useTaskLive } from '../../api/queries'
import { api } from '../../api/client'
import { useState } from 'react'
import { strToU8, zipSync } from 'fflate'
import { Button } from '../../ui/Button'
import { MediaPicker } from '../media/MediaPicker'
import { mediaUrl, thumbnailUrl } from '../media/api'
import { useDraft } from '../media/draft'
import s from '../media/Studio.module.css'

interface Candidate { group?: number; id: string; caption: string; selected: boolean; bytes: number }
const initial = { model: 'qwen-image-2.1', identity: '', taskId: '', preparation: '', sources: [] as { id: string; name: string }[], reference: '', steps: 16, candidates: [] as Candidate[] }
function CandidateBoard({ id, adopt }: { id: string; adopt: (items: Candidate[]) => void }) {
  const task = useTask(id)
  useTaskLive(id, task.data?.state === 'Queued' || task.data?.state === 'Running')
  const items = task.data?.resultJson ? (JSON.parse(task.data.resultJson) as { candidates: Candidate[] }).candidates : null
  return <><p role="status">{task.data?.stage} · {task.data?.state}</p>
    {task.data?.error && <p role="alert">{task.data.error}</p>}
    {items && !items.length && <p>Aucun visage détecté dans ces sources.</p>}
    {items && [...new Set(items.map(c => c.group))].map(group => {
      const members = items.filter(c => c.group === group)
      return <fieldset key={group}><legend>Identité {group}</legend>
        {members.slice(0, 8).map(c => <img key={c.id} src={thumbnailUrl(c.id)} width="72" alt="Visage candidat" />)}
        <Button onClick={() => adopt(members)}>Ajouter cette identité ({members.length} images)</Button></fieldset>
    })}</>
}

export function CharactersPage() {
  const [dataset, set] = useDraft('sia.image.characters', initial)
  const [open, pick] = useState(false)
  const [sourcePicker, chooseSource] = useState<'image' | 'video' | 'reference' | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const selected = dataset.candidates.filter(c => c.selected)
  const change = (id: string, patch: Partial<Candidate>) => set(d => ({ ...d, candidates: d.candidates.map(c => c.id === id ? { ...c, ...patch } : c) }))
  async function download() {
    setBusy(true)
    setError('')
    try {
      if (selected.reduce((n, c) => n + c.bytes, 0) > 128 * 1024 ** 2) throw Error('La sélection dépasse 128 Mio pour un export dans le navigateur.')
      const files: Record<string, Uint8Array> = {}
      const csv = ['image,prompt']
      for (const [i, item] of selected.entries()) {
        const res = await fetch(mediaUrl(item.id))
        if (!res.ok) throw Error('Image indisponible dans la bibliothèque.')
        const ext = ({ 'image/jpeg': 'jpg', 'image/png': 'png', 'image/webp': 'webp' } as Record<string, string>)[res.headers.get('content-type') ?? '']
        if (!ext) throw Error('Utilisez des images JPEG, PNG ou WebP pour cet entraînement.')
        const name = String(i).padStart(4, '0') + '.' + ext
        files[name] = new Uint8Array(await res.arrayBuffer())
        const caption = [dataset.identity.trim(), item.caption.trim()].filter(Boolean).join(', ')
        csv.push(name + ',"' + caption.replaceAll('"', '""') + '"')
      }
      files['metadata.csv'] = strToU8(csv.join('\r\n') + '\r\n')
      const blob = new Blob([new Uint8Array(zipSync(files, { level: 0 }))], { type: 'application/zip' })
      const link = document.createElement('a')
      link.href = URL.createObjectURL(blob)
      link.download = 'dataset-images.zip'
      link.click()
      setTimeout(() => URL.revokeObjectURL(link.href), 30000)
    } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }
  return <section className={s.stack}><label className={s.field}>Identité du personnage<input className={s.input} value={dataset.identity} onChange={e => set({ ...dataset, identity: e.target.value })} /></label>
    <div className={s.row}><Button onClick={() => chooseSource('image')}>Ajouter une source image</Button>
      <Button onClick={() => chooseSource('video')}>Ajouter une source vidéo</Button>
      <Button onClick={() => chooseSource('reference')}>{dataset.reference ? 'Changer le visage de référence' : 'Choisir un visage de référence'}</Button>
      {dataset.reference && <Button onClick={() => set(d => ({ ...d, reference: '' }))}>Retirer la référence</Button>}</div>
    <MediaPicker open={!!sourcePicker} kind={sourcePicker === 'video' ? 'video' : 'image'} title="Source du personnage"
      onClose={() => chooseSource(null)} onPick={m => { set(d => sourcePicker === 'reference' ? { ...d, reference: m.id } :
        d.sources.some(v => v.id === m.id) ? d : { ...d, sources: [...d.sources, { id: m.id, name: m.originalName || m.id }] }); chooseSource(null) }} />
    {dataset.sources.map(v => <div key={v.id}>{v.name} <Button onClick={() => set(d => ({ ...d, sources: d.sources.filter(x => x.id !== v.id) }))}>Retirer</Button></div>)}
    <Button disabled={!dataset.sources.length || busy} onClick={() => void (async () => {
      setBusy(true); setError('')
      try {
        const result = await api<{ taskId: string }>('/api/image/characters/prepare', { method: 'POST', body: {
          sources: dataset.sources.map(v => v.id), references: dataset.reference ? [dataset.reference] : [],
        } })
        set(d => ({ ...d, preparation: result.taskId }))
      } catch (e) { setError(String(e)) } finally { setBusy(false) }
    })()}>Préparer la planche de candidats</Button>
    {dataset.preparation && <CandidateBoard id={dataset.preparation} adopt={members => set(d => ({ ...d,
      candidates: [...d.candidates, ...members.filter(c => !d.candidates.some(v => v.id === c.id))] }))} />}
    <Button onClick={() => pick(true)}>Ajouter une image candidate</Button>
    <MediaPicker open={open} onClose={() => pick(false)} title="Image candidate" kind="image" onPick={m => {
      set(d => d.candidates.some(c => c.id === m.id) ? d : { ...d, candidates: [...d.candidates, { id: m.id, caption: '', selected: true, bytes: m.bytes }] })
      pick(false)
    }} />
    {dataset.candidates.map((c, i) => <fieldset key={c.id} className={s.panel}><legend>Candidate {i + 1}</legend>
      <img width="150" src={thumbnailUrl(c.id)} alt={'Candidate ' + (i + 1)} />
      <label><input type="checkbox" checked={c.selected} onChange={e => change(c.id, { selected: e.target.checked })} />Retenir pour le dataset</label>
      <label className={s.field}>Légende<textarea className={s.input} value={c.caption} onChange={e => change(c.id, { caption: e.target.value })} /></label>
      <Button onClick={() => set(d => ({ ...d, candidates: d.candidates.filter(v => v.id !== c.id) }))}>Retirer de la planche</Button></fieldset>)}
    <Button loading={busy} disabled={!dataset.identity.trim() || !selected.length || selected.some(c => !c.caption.trim())} onClick={() => void download()}>Exporter le dataset ({selected.length} images)</Button>
    <label>Modèle de base <select value={dataset.model ?? initial.model} onChange={e => set({ ...dataset, model: e.target.value })}>
      <option value="qwen-image-2.1">Qwen-Image 2.1</option><option value="minimax-h3">MiniMax H3</option><option value="ltx-2.5">LTX 2.5</option>
    </select></label>
    <label>Pas d’entraînement <input type="number" min="1" max="2000" value={dataset.steps} onChange={e => set({ ...dataset, steps: e.target.valueAsNumber || 1 })} /></label>
    <Button loading={busy} disabled={!dataset.identity.trim() || !selected.length || selected.some(c => !c.caption.trim())}
      onClick={() => void (async () => {
        setBusy(true); setError('')
        try {
          const r = await api<{ taskId: string }>('/api/image/characters/train', { method: 'POST',
            body: { model: dataset.model ?? initial.model, identity: dataset.identity, candidates: selected.map(({ id, caption }) => ({ id, caption })), steps: dataset.steps } })
          set(d => ({ ...d, taskId: r.taskId }))
        } catch (e) { setError(String(e)) } finally { setBusy(false) }
      })()}>Entraîner et publier le LoRA</Button>
    {dataset.taskId && <CreativeResult id={dataset.taskId} />}
    {error && <p role="alert">{error}</p>}</section>
}
