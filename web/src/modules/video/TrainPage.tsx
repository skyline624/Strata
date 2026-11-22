import { useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { api, errorMessage } from '../../api/client'
import { useCancelTask } from '../../api/queries'
import { Button } from '../../ui/Button'
import { SelectField, TextField } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { mediaName, useUploadMedia } from '../media/api'
import { useDraft } from '../media/draft'
import { MediaPicker } from '../media/MediaPicker'
import { MediaThumb } from '../media/MediaThumb'
import { useTaskRun } from '../media/run'
import s from '../media/Studio.module.css'

interface Image { id: string; name: string; caption: string }
const INITIAL = { identity: '', model: 'minimax-h3', steps: 16, images: [] as Image[], taskId: '' }
const MAX_IMAGES = 128

/** Train a LoRA (MiniMax H3 or LTX 2.5) from captioned images of the library. */
export function TrainPage() {
  const { t } = useTranslation()
  const [form, set] = useDraft('sia.video.train', INITIAL)
  const [picking, setPicking] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [captioning, setCaptioning] = useState('') // id of the image being captioned by the AI ('' = none)
  const run = useTaskRun(form.taskId || null, [], 0)
  const cancel = useCancelTask()
  const upload = useUploadMedia()
  const files = useRef<HTMLInputElement>(null)
  const result = run.task?.resultJson ? (JSON.parse(run.task.resultJson) as { name?: string }) : null
  const stepsOk = Number.isInteger(form.steps) && form.steps >= 1 && form.steps <= 2000
  const valid = !!form.identity.trim() && form.identity.length <= 128 && stepsOk && form.images.length > 0
    && form.images.every((i) => i.caption.trim() && i.caption.length <= 4000)
  const change = (id: string, caption: string) => {
    set((d) => ({ ...d, images: d.images.map((i) => (i.id === id ? { ...i, caption } : i)) }))
  }

  // The server's vision model writes the caption; a failure stops here with its message (no vision model installed, engine down…).
  async function captionWithAi(list: Image[]) {
    setError('')
    try {
      for (const i of list) {
        setCaptioning(i.id)
        const r = await api<{ caption: string }>('/api/image/characters/caption', {
          method: 'POST',
          body: { id: i.id, identity: form.identity.trim() || undefined },
        })
        change(i.id, r.caption)
      }
    } catch (e) {
      setError(errorMessage(e, t('video.train.captionFailed')))
    } finally {
      setCaptioning('')
    }
  }

  // One upload after another: the library deduplicates by content and the order of the dataset stays the order chosen.
  async function importFiles(list: File[]) {
    setError('')
    for (const file of list) {
      try {
        const m = await upload.mutateAsync(file)
        set((d) => (d.images.some((i) => i.id === m.id) || d.images.length >= MAX_IMAGES
          ? d : { ...d, images: [...d.images, { id: m.id, name: mediaName(m), caption: '' }] }))
      } catch (e) {
        setError(errorMessage(e, t('video.train.importFailed', { name: file.name })))
      }
    }
  }

  async function train() {
    setBusy(true)
    setError('')
    try {
      const r = await api<{ taskId: string }>('/api/image/characters/train', {
        method: 'POST',
        body: {
          model: form.model,
          identity: form.identity.trim(),
          candidates: form.images.map((i) => ({ id: i.id, caption: i.caption.trim() })),
          steps: form.steps,
        },
      })
      set((d) => ({ ...d, taskId: r.taskId }))
    } catch (e) {
      setError(errorMessage(e, t('video.train.failed')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className={s.stack}>
      <Notice>{t('video.train.help')}</Notice>
      <TextField
        label={t('video.train.name')}
        value={form.identity}
        maxLength={128}
        onChange={(e) => { set((d) => ({ ...d, identity: e.target.value })) }}
      />
      <SelectField label={t('video.train.model')} value={form.model} onChange={(e) => { set((d) => ({ ...d, model: e.target.value })) }}>
        <option value="minimax-h3">MiniMax H3</option>
        <option value="ltx-2.5">LTX 2.5</option>
      </SelectField>
      <TextField
        label={t('video.train.steps')}
        type="number"
        min={1}
        max={2000}
        value={form.steps}
        error={stepsOk ? undefined : t('video.train.stepsRange')}
        onChange={(e) => { set((d) => ({ ...d, steps: e.target.valueAsNumber })) }}
      />

      <h2>{t('video.train.dataset', { count: form.images.length })}</h2>
      {form.images.map((i) => (
        <div key={i.id} className={s.row}>
          <div style={{ width: '6rem' }}><MediaThumb mediaId={i.id} seed={i.id} ratio="1/1" icon="image" /></div>
          <div className={s.field} style={{ flex: 1, minWidth: '14rem' }}>
            <label htmlFor={`cap-${i.id}`}>{t('video.train.caption', { name: i.name })}</label>
            <textarea id={`cap-${i.id}`} className={s.input} maxLength={4000} value={i.caption} onChange={(e) => { change(i.id, e.target.value) }} />
          </div>
          <Button variant="secondary" loading={captioning === i.id} disabled={!!captioning} onClick={() => void captionWithAi([i])}>
            {t('video.train.captionAi', { name: i.name })}
          </Button>
          <Button variant="ghost" onClick={() => { set((d) => ({ ...d, images: d.images.filter((x) => x.id !== i.id) })) }}>
            {t('video.train.remove', { name: i.name })}
          </Button>
        </div>
      ))}
      <div className={s.actions}>
        <Button icon="plus" variant="secondary" disabled={form.images.length >= MAX_IMAGES} onClick={() => { setPicking(true) }}>
          {t('video.train.add')}
        </Button>
        <Button variant="secondary" loading={upload.isPending} disabled={form.images.length >= MAX_IMAGES} onClick={() => files.current?.click()}>
          {t('video.train.import')}
        </Button>
        <Button variant="secondary" disabled={!!captioning || !form.images.some((i) => !i.caption.trim())}
          onClick={() => void captionWithAi(form.images.filter((i) => !i.caption.trim()))}>
          {t('video.train.captionEmpty')}
        </Button>
        <input ref={files} type="file" accept=".png,.jpg,.jpeg,.webp" multiple hidden aria-label={t('video.train.import')}
          onChange={(e) => { const list = [...(e.target.files ?? [])]; e.target.value = ''; void importFiles(list) }} />
      </div>
      <MediaPicker
        open={picking}
        kind="image"
        title={t('video.train.pick')}
        onClose={() => { setPicking(false) }}
        onPick={(m) => {
          set((d) => (d.images.some((i) => i.id === m.id) ? d : { ...d, images: [...d.images, { id: m.id, name: mediaName(m), caption: '' }] }))
          setPicking(false)
        }}
      />

      <div className={s.actions}>
        <Button loading={busy} disabled={!valid} onClick={() => void train()}>{t('video.train.go')}</Button>
      </div>
      {error && <Notice tone="danger" alert>{error}</Notice>}

      {form.taskId && run.state && (run.active ? (
        <div role="status">
          <Progress value={run.pct} max={100} label={t('video.train.progress')} />
          <p className={s.hint}>{run.state === 'Running' ? run.task?.stage : t('video.activity.queued')}</p>
          <Button variant="secondary" loading={cancel.isPending} onClick={() => { cancel.mutate(form.taskId) }}>{t('common.cancel')}</Button>
        </div>
      ) : run.state === 'Succeeded' ? (
        <Notice tone="ok" title={t('video.train.done', { name: result?.name ?? form.identity })}>
          <Link to="/video/create">{t('video.train.toCreate')}</Link>
        </Notice>
      ) : (
        <Notice tone="danger" alert title={run.state === 'Cancelled' ? t('video.train.cancelled') : t('video.train.failed')}>
          {run.task?.error}
        </Notice>
      ))}
    </section>
  )
}
