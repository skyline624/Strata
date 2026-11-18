import { CreativeResult } from './CreativeResult'
import { api } from '../../api/client'
import { useState } from 'react'
import { strToU8, zipSync } from 'fflate'
import { Button } from '../../ui/Button'
import { MediaPicker } from '../media/MediaPicker'
import { mediaUrl, thumbnailUrl } from '../media/api'
import { useDraft } from '../media/draft'
import s from '../media/Studio.module.css'

interface Candidate { id: string; caption: string; selected: boolean; bytes: number }
const initial = { identity: '', taskId: '', steps: 16, candidates: [] as Candidate[] }
export function CharactersPage() {
  const [dataset, set] = useDraft('sia.image.characters', initial)
  const [open, pick] = useState(false)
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
    <label>Pas d’entraînement <input type="number" min="1" max="2000" value={dataset.steps} onChange={e => set({ ...dataset, steps: e.target.valueAsNumber || 1 })} /></label>
    <Button loading={busy} disabled={!dataset.identity.trim() || !selected.length || selected.some(c => !c.caption.trim())}
      onClick={() => void (async () => {
        setBusy(true); setError('')
        try {
          const r = await api<{ taskId: string }>('/api/image/characters/train', { method: 'POST',
            body: { identity: dataset.identity, candidates: selected.map(({ id, caption }) => ({ id, caption })), steps: dataset.steps } })
          set(d => ({ ...d, taskId: r.taskId }))
        } catch (e) { setError(String(e)) } finally { setBusy(false) }
      })()}>Entraîner et publier le LoRA</Button>
    {dataset.taskId && <CreativeResult id={dataset.taskId} />}
    {error && <p role="alert">{error}</p>}</section>
}
