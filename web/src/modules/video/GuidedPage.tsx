import { useState } from 'react'
import { Link } from 'react-router'
import { useDraft } from '../media/draft'
import { mediaUrl } from '../media/api'
import { useSequence, useStartSequence, useStartMontage } from './api'
import s from '../media/Studio.module.css'
import { Button } from '../../ui/Button'

interface Shot { id: string; prompt: string; takes: string[]; selected: string }
const initial = { script: '', shots: [] as Shot[], paused: false, montage: '' }
const shot = (prompt: string): Shot => ({ id: Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-'), prompt, takes: [], selected: '' })

function Take({ id, selected, choose }: { id: string; selected: boolean; choose: () => void }) {
  const sequence = useSequence(id)
  const data = sequence.data
  return <div><label><input type="radio" checked={selected} disabled={!data?.mediaId} onChange={choose} />
    {data?.params.prompt} · {data?.state ?? (sequence.isError ? 'Prise indisponible' : 'Chargement…')}</label>
    {/* oxlint-disable-next-line jsx-a11y/media-has-caption -- editing preview of a generated take without captions */}
    {data?.mediaId && <video controls preload="none" width="250" src={mediaUrl(data.mediaId)} />}
    {data?.error && <p role="alert">{data.error}</p>}</div>
}

export function GuidedPage() {
  const [film, setFilm] = useDraft('sia.video.guided', initial)
  const generation = useStartSequence()
  const montage = useStartMontage()
  const [error, setError] = useState('')
  const update = (id: string, fn: (p: Shot) => Shot) =>
    setFilm(f => ({ ...f, shots: f.shots.map(p => p.id === id ? fn(p) : p) }))
  async function generate(p: Shot) {
    setError('')
    try {
      const result = await generation.mutateAsync({ body: { mode: 'text', prompt: p.prompt } })
      update(p.id, current => ({ ...current, takes: [...current.takes, result.id] }))
    } catch (e) { setError(String(e)) }
  }
  async function assemble() {
    setError('')
    try {
      const result = await montage.mutateAsync({ name: film.script.trim().slice(0, 80) || 'Film', profile: '720p',
        items: film.shots.map(p => ({ sequenceId: p.selected, transition: 'cut', transitionSeconds: 0 })) })
      setFilm(f => ({ ...f, montage: result.id }))
    } catch (e) { setError(String(e)) }
  }
  return <section className={s.stack}><label className={s.field}>Scénario · un plan par ligne
    <textarea className={s.input} value={film.script} onChange={e => setFilm({ ...film, script: e.target.value })} /></label>
    <div className={s.row}><Button disabled={film.shots.length > 0 || !film.script.trim()}
      onClick={() => setFilm({ ...film, shots: film.script.split(/\r?\n/).map(x => x.trim()).filter(Boolean).map(shot) })}>Découper le scénario</Button>
      <Button onClick={() => setFilm({ ...film, shots: [...film.shots, shot('')] })}>Ajouter un plan</Button>
      <Button onClick={() => setFilm({ ...film, paused: !film.paused })}>{film.paused ? 'Reprendre' : 'Suspendre les nouveaux lancements'}</Button></div>
    {film.shots.map((p, i) => <fieldset className={s.panel} key={p.id}><legend>Plan {i + 1}</legend>
      <label className={s.field}>Description<textarea className={s.input} value={p.prompt} onChange={e => update(p.id, v => ({ ...v, prompt: e.target.value }))} /></label>
      <Button disabled={!p.prompt.trim() || film.paused || generation.isPending} onClick={() => void generate(p)}>Générer une prise</Button>
      {p.takes.map(id => <Take key={id} id={id} selected={id === p.selected} choose={() => update(p.id, v => ({ ...v, selected: id }))} />)}
    </fieldset>)}
    <Button disabled={film.paused || montage.isPending || !film.shots.length || film.shots.some(p => !p.selected)} onClick={() => void assemble()}>Monter les prises retenues</Button>
    {film.montage && <Link to={'/video/library?sel=' + encodeURIComponent(film.montage)}>Voir le montage dans la bibliothèque</Link>}
    {error && <p role="alert">{error}</p>}</section>
}
