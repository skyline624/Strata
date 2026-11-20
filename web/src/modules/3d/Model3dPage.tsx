import { useEffect, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { errorMessage } from '../../api/client'
import { useCancelTask } from '../../api/queries'
import { Button } from '../../ui/Button'
import b from '../../ui/Button.module.css'
import { Card } from '../../ui/Card'
import { Checkbox, SelectField, TextField } from '../../ui/Fields'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { PageHeader } from '../../ui/PageHeader'
import { Progress } from '../../ui/Progress'
import { SkeletonRows } from '../../ui/Skeleton'
import { mediaName, mediaUrl, thumbnailUrl, type MediaItem } from '../media/api'
import { useDraft } from '../media/draft'
import { MediaPicker } from '../media/MediaPicker'
import { useTaskRun } from '../media/run'
import {
  useModel3dOptions, useStartModel3d,
  type Model3dBody, type Model3dEngineOptions, type Model3dOptions, type Model3dResult, type Range, type Stage,
} from './api'
import { GlbPreview } from './GlbPreview'
import s from './Model3d.module.css'

const STAGES: Stage[] = ['structure', 'shape', 'texture']
const NO_TEXT: Record<Stage, string> = { structure: '', shape: '', texture: '' }

interface Picked { id: string; name: string }
interface Draft {
  /** '' = the default engine of GET /api/3d/options. */
  engine: string
  image: Picked | null
  mesh: Picked | null
  /** View name -> extra reference image. */
  views: Record<string, Picked>
  /** null/0/'' = the default of GET /api/3d/options, so the form follows the server. */
  symmetric: boolean | null
  resolution: string
  seed: string
  faces: string
  textureSize: number
  removeBackground: boolean | null
  /** Pixal3D: steps and guidance of each stage, '' = the default. */
  steps: Record<Stage, string>
  guidance: Record<Stage, string>
  /** Pixal3D: field of view in degrees, '' = estimated from the image. */
  fov: string
  /** The last launched task, so the result survives a reload. */
  taskId: string
}
const INITIAL: Draft = {
  engine: '', image: null, mesh: null, views: {}, symmetric: null, resolution: '', seed: '', faces: '', textureSize: 0, removeBackground: null,
  steps: NO_TEXT, guidance: NO_TEXT, fov: '', taskId: '',
}

/** Which picker is open: the main image, the mesh to texture, or an extra view (`view:<name>`). */
type Slot = 'image' | 'mesh' | `view:${string}`

interface Parsed { value: number; ok: boolean; given: boolean }

/** Empty text = the default. Otherwise a whole number inside the range. */
function parseWhole(text: string, range: Range): Parsed {
  if (text.trim() === '') return { value: range.default, ok: true, given: false }
  const value = Number(text)
  return { value, ok: Number.isInteger(value) && value >= range.min && value <= range.max, given: true }
}

/** Same for a number with decimals (guidance, field of view); empty text takes `fallback`. */
function parseDecimal(text: string, min: number, max: number, fallback: number): Parsed {
  if (text.trim() === '') return { value: fallback, ok: true, given: false }
  const value = Number(text)
  return { value, ok: Number.isFinite(value) && value >= min && value <= max, given: true }
}

/** What the user typed, by stage; undefined when nothing was typed (the server fills in the defaults). */
function typed(list: (Parsed | null)[]): Partial<Record<Stage, number>> | undefined {
  const picked: Partial<Record<Stage, number>> = {}
  STAGES.forEach((stage, i) => {
    const x = list[i]
    if (x?.given) picked[stage] = x.value
  })
  return Object.keys(picked).length ? picked : undefined
}

function parseResult(json: string | null | undefined): Model3dResult | null {
  try {
    const result = json ? JSON.parse(json) as Partial<Model3dResult> : null
    return typeof result?.mediaId === 'string' ? result as Model3dResult : null
  } catch { return null }
}

function PickRow({ label, picked, none, onChoose, onClear }: { label: string; picked: Picked | null; none: string; onChoose: () => void; onClear: () => void }) {
  const { t } = useTranslation()
  const named = (action: string) => t('model3d.pick.named', { action, label })
  return (
    <div className={s.pick}>
      <span className={s.pickLabel}>{label}</span>
      {picked
        ? <><img className={s.thumb} src={thumbnailUrl(picked.id)} alt="" /><span className={s.pickName} title={picked.name}>{picked.name}</span></>
        : <span className={`${s.pickName} ${s.pickNone}`}>{none}</span>}
      <Button size="sm" icon="image" aria-label={named(t(picked ? 'model3d.pick.change' : 'model3d.pick.choose'))} onClick={onChoose}>
        {t(picked ? 'model3d.pick.change' : 'model3d.pick.choose')}
      </Button>
      {picked && <Button size="sm" variant="ghost" aria-label={named(t('model3d.pick.clear'))} onClick={onClear}>{t('model3d.pick.clear')}</Button>}
    </div>
  )
}

type SetDraft = (next: Draft | ((prev: Draft) => Draft)) => void

function Model3dForm({ all, options, draft, set }: { all: Model3dOptions; options: Model3dEngineOptions; draft: Draft; set: SetDraft }) {
  const { t } = useTranslation()
  const [picking, pick] = useState<Slot | null>(null)
  const start = useStartModel3d()
  const cancel = useCancelTask()
  const run = useTaskRun(draft.taskId || null, [], 0)

  // An engine that cannot texture ignores the mesh of the draft, and shows no field for it.
  const texturing = options.supports.texturing && !!draft.mesh
  // Whatever the draft holds, the form shows (and sends) a value the server accepts.
  const resolutions = texturing ? options.texturingResolutions : options.resolutions
  const resolution = resolutions.includes(draft.resolution) ? draft.resolution
    : resolutions.includes(options.defaults.resolution) ? options.defaults.resolution : resolutions[0] ?? ''
  const textureSize = options.textureSizes.includes(draft.textureSize) ? draft.textureSize : options.defaults.textureSize
  const removeBackground = draft.removeBackground ?? options.defaults.removeBackground
  const seed = parseWhole(draft.seed, options.seed)
  const faces = parseWhole(draft.faces, options.faces)
  const viewIds: Record<string, string> = {}
  for (const name of options.views) { const view = draft.views[name]; if (view) viewIds[name] = view.id }
  const hasSide = !!(viewIds['gauche'] ?? viewIds['droite'])
  const symmetric = options.supports.symmetric && hasSide && (draft.symmetric ?? options.defaults.symmetric)
  const { steps: stepRange, guidance: guidanceRange, fov: fovRange } = options
  const steps = STAGES.map(stage => stepRange ? parseWhole(draft.steps[stage], stepRange) : null)
  const guidance = STAGES.map(stage => guidanceRange ? parseDecimal(draft.guidance[stage], guidanceRange.min, guidanceRange.max, guidanceRange.defaults[stage]) : null)
  const fov = fovRange ? parseDecimal(draft.fov, fovRange.min, fovRange.max, 0) : null
  const samplingOk = [...steps, ...guidance, fov].every(x => x?.ok ?? true)

  // A task just started is busy before its first fetch lands: no second launch in between.
  const busy = run.task !== undefined ? run.active : start.isSuccess
  const canStart = !!draft.image && options.available && seed.ok && (texturing || faces.ok) && samplingOk && !start.isPending && !busy
  const result = run.state === 'Succeeded' ? parseResult(run.task?.resultJson) : null

  function assign(slot: Slot, value: Picked | null) {
    set(d => {
      if (slot === 'image') return { ...d, image: value }
      if (slot === 'mesh') return { ...d, mesh: value }
      const views = { ...d.views }
      const name = slot.slice('view:'.length)
      if (value) views[name] = value
      else delete views[name]
      return { ...d, views }
    })
  }
  function submit(e: FormEvent) {
    e.preventDefault()
    if (!draft.image || !canStart) return
    const body: Model3dBody = { imageId: draft.image.id, engine: options.id, resolution, seed: seed.value, textureSize, removeBackground }
    if (texturing && draft.mesh) body.meshId = draft.mesh.id
    else {
      body.faces = faces.value
      if (Object.keys(viewIds).length) {
        body.views = viewIds
        if (symmetric) body.symmetric = true
      }
    }
    if (options.supports.sampling) {
      const stepsTyped = typed(steps)
      const guidanceTyped = typed(guidance)
      if (stepsTyped) body.steps = stepsTyped
      if (guidanceTyped) body.guidance = guidanceTyped
      if (fov?.given) body.fov = fov.value
    }
    start.mutate(body, { onSuccess: r => { set(d => ({ ...d, taskId: r.taskId })) } })
  }
  const row = (slot: Slot, label: string, picked: Picked | null, none: string) =>
    <PickRow label={label} picked={picked} none={none} onChoose={() => { pick(slot) }} onClear={() => { assign(slot, null) }} />

  return (
    <form className={s.form} noValidate onSubmit={submit}>
      <Card title={t('model3d.engine.title')}>
        <div className={s.stack}>
          <SelectField label={t('model3d.engine.label')} hint={t(`model3d.engine.hint.${options.id}`, { defaultValue: '' })} value={options.id}
            onChange={e => { set(d => ({ ...d, engine: e.target.value })) }}>
            {all.engines.map(e => (
              <option key={e.id} value={e.id} disabled={!e.available}>
                {t(`model3d.engine.names.${e.id}`, { defaultValue: e.id })}{e.available ? '' : ` (${t('model3d.engine.unavailable')})`}
              </option>
            ))}
          </SelectField>
          {!options.available && <Notice tone="warn">{t('model3d.engine.notInstalled')}</Notice>}
        </div>
      </Card>

      <Card title={t('model3d.image.title')}>
        <div className={s.stack}>
          <p className={s.help}>{t('model3d.image.help')}</p>
          {row('image', t('model3d.image.label'), draft.image, t('model3d.image.none'))}
        </div>
      </Card>

      {options.supports.texturing && (
        <Card title={t('model3d.mesh.title')}>
          <div className={s.stack}>
            <p className={s.help}>{t('model3d.mesh.help')}</p>
            {row('mesh', t('model3d.mesh.label'), draft.mesh, t('model3d.mesh.none'))}
          </div>
        </Card>
      )}

      {!texturing && options.views.length > 0 && (
        <Card title={t('model3d.views.title')}>
          <div className={s.stack}>
            <p className={s.help}>{t('model3d.views.help')}</p>
            {options.views.map(name => (
              <div key={name}>{row(`view:${name}`, t(`model3d.views.${name}`, { defaultValue: name }), draft.views[name] ?? null, t('model3d.views.none'))}</div>
            ))}
            {options.supports.symmetric && (
              <Checkbox
                label={t('model3d.views.symmetric')}
                description={t('model3d.views.symmetricHint')}
                disabled={!hasSide}
                checked={symmetric}
                onChange={e => { set(d => ({ ...d, symmetric: e.target.checked })) }}
              />
            )}
          </div>
        </Card>
      )}

      <Card title={t('model3d.settings.title')}>
        <div className={s.settings}>
          <SelectField label={t('model3d.resolution.label')} hint={t('model3d.resolution.hint')} value={resolution}
            onChange={e => { set(d => ({ ...d, resolution: e.target.value })) }}>
            {resolutions.map(r => <option key={r} value={r}>{r.replace('_', ' ')}</option>)}
          </SelectField>
          <SelectField label={t('model3d.textureSize.label')} value={String(textureSize)}
            onChange={e => { set(d => ({ ...d, textureSize: Number(e.target.value) })) }}>
            {options.textureSizes.map(size => <option key={size} value={size}>{t('model3d.textureSize.option', { size })}</option>)}
          </SelectField>
          <TextField label={t('model3d.seed.label')} hint={t('model3d.seed.hint')} type="number" inputMode="numeric" step={1}
            min={options.seed.min} max={options.seed.max} placeholder={String(options.seed.default)} value={draft.seed}
            error={seed.ok ? undefined : t('model3d.range', { min: options.seed.min, max: options.seed.max })}
            onChange={e => { set(d => ({ ...d, seed: e.target.value })) }} />
          {!texturing && (
            <TextField label={t('model3d.faces.label')} hint={t('model3d.faces.hint')} type="number" inputMode="numeric" step={1}
              min={options.faces.min} max={options.faces.max} placeholder={String(options.faces.default)} value={draft.faces}
              error={faces.ok ? undefined : t('model3d.range', { min: options.faces.min, max: options.faces.max })}
              onChange={e => { set(d => ({ ...d, faces: e.target.value })) }} />
          )}
        </div>
        <Checkbox
          label={t('model3d.removeBackground.label')}
          description={t('model3d.removeBackground.hint')}
          checked={removeBackground}
          onChange={e => { set(d => ({ ...d, removeBackground: e.target.checked })) }}
        />
        {stepRange && guidanceRange && fovRange && (
          <details className={s.adv}>
            <summary>{t('model3d.advanced.title')}</summary>
            <div className={s.stack}>
              <p className={s.help}>{t('model3d.advanced.help')}</p>
              <div className={s.settings}>
                {STAGES.map((stage, i) => (
                  <TextField key={`steps-${stage}`} label={t('model3d.advanced.steps', { stage: t(`model3d.advanced.stages.${stage}`) })}
                    type="number" inputMode="numeric" step={1} min={stepRange.min} max={stepRange.max} placeholder={String(stepRange.default)}
                    value={draft.steps[stage]} error={steps[i]?.ok === false ? t('model3d.range', { min: stepRange.min, max: stepRange.max }) : undefined}
                    onChange={e => { set(d => ({ ...d, steps: { ...d.steps, [stage]: e.target.value } })) }} />
                ))}
                {STAGES.map((stage, i) => (
                  <TextField key={`guidance-${stage}`} label={t('model3d.advanced.guidance', { stage: t(`model3d.advanced.stages.${stage}`) })}
                    type="number" inputMode="decimal" step="any" min={guidanceRange.min} max={guidanceRange.max} placeholder={String(guidanceRange.defaults[stage])}
                    value={draft.guidance[stage]} error={guidance[i]?.ok === false ? t('model3d.rangeDecimal', { min: guidanceRange.min, max: guidanceRange.max }) : undefined}
                    onChange={e => { set(d => ({ ...d, guidance: { ...d.guidance, [stage]: e.target.value } })) }} />
                ))}
                <TextField label={t('model3d.advanced.fov.label')} hint={t('model3d.advanced.fov.hint')} type="number" inputMode="decimal" step="any"
                  min={fovRange.min} max={fovRange.max} placeholder={t('model3d.advanced.fov.auto')} value={draft.fov}
                  error={fov?.ok === false ? t('model3d.rangeDecimal', { min: fovRange.min, max: fovRange.max }) : undefined}
                  onChange={e => { set(d => ({ ...d, fov: e.target.value })) }} />
              </div>
            </div>
          </details>
        )}
      </Card>

      <div className={s.actions}>
        <Button type="submit" variant="primary" icon="sparkle" loading={start.isPending} disabled={!canStart}>
          {t(texturing ? 'model3d.go.texture' : 'model3d.go.generate')}
        </Button>
      </div>
      {start.isError && <Notice tone="danger" alert>{errorMessage(start.error, t('model3d.run.startFailed'))}</Notice>}

      {run.task && (
        <Card title={t('model3d.run.title')}>
          <div className={s.stack}>
            {run.active && (
              <>
                <Progress value={run.pct} max={100} label={t('model3d.run.progress')} />
                {run.task.stage && <p className={s.help}>{run.task.stage}</p>}
                <div className={s.actions}>
                  <Button size="sm" loading={cancel.isPending} onClick={() => { cancel.mutate(run.task?.id ?? '') }}>{t('model3d.run.cancel')}</Button>
                </div>
              </>
            )}
            {cancel.isError && <Notice tone="danger" alert>{errorMessage(cancel.error, t('model3d.run.failed'))}</Notice>}
            {run.state === 'Failed' && <Notice tone="danger" alert>{run.task.error || t('model3d.run.failed')}</Notice>}
            {run.state === 'Cancelled' && <Notice tone="info">{t('model3d.run.cancelled')}</Notice>}
            {result && (
              <>
                <GlbPreview key={result.mediaId} mediaId={result.mediaId} />
                <div className={s.actions}>
                  <a className={`${b.btn} ${b.secondary} ${b.md} ${s.linkBtn}`} href={mediaUrl(result.mediaId)} download="model.glb">
                    <Icon name="download" size={16} />{t('model3d.result.download')}
                  </a>
                  <Link className={`${b.btn} ${b.secondary} ${b.md} ${s.linkBtn}`} to="/image/scene">
                    <Icon name="layers" size={16} />{t('model3d.result.scene')}
                  </Link>
                </div>
              </>
            )}
          </div>
        </Card>
      )}

      <MediaPicker
        open={picking !== null}
        onClose={() => { pick(null) }}
        kind={picking === 'mesh' ? 'model' : 'image'}
        title={t(picking === 'mesh' ? 'model3d.mesh.pickTitle' : picking === 'image' ? 'model3d.image.pickTitle' : 'model3d.views.pickTitle')}
        onPick={(m: MediaItem) => {
          if (picking) assign(picking, { id: m.id, name: mediaName(m) })
          pick(null)
        }}
      />
    </form>
  )
}

/** The engine of the draft if the server still offers it, else its default one. */
function EngineForm({ all }: { all: Model3dOptions }) {
  const { t } = useTranslation()
  const [draft, set] = useDraft('sia.3d.model', INITIAL)
  const options = all.engines.find(e => e.id === draft.engine) ?? all.engines.find(e => e.id === all.defaultEngine) ?? all.engines[0]
  if (!options) return <Notice tone="danger" title={t('model3d.loadFailed')} alert>{t('model3d.noEngine')}</Notice>
  return <Model3dForm all={all} options={options} draft={draft} set={set} />
}

export default function Model3dPage() {
  const { t } = useTranslation()
  const options = useModel3dOptions()
  useEffect(() => {
    document.title = `${t('model3d.title')} · ${t('modules.3d.name')} · ${t('app.name')}`
  }, [t])
  return (
    <>
      <PageHeader title={t('model3d.title')} description={t('model3d.lead')} />
      {options.isPending ? (
        <SkeletonRows count={3} label={t('common.loading')} />
      ) : options.isError ? (
        <Notice tone="danger" title={t('model3d.loadFailed')} alert>
          {errorMessage(options.error, t('common.brainUnreachableHelp'))}
        </Notice>
      ) : (
        <EngineForm all={options.data} />
      )}
    </>
  )
}
