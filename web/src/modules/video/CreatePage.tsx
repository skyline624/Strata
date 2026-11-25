import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useEngines, useModels } from '../../api/queries'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Checkbox, TextField } from '../../ui/Fields'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { useToast } from '../../ui/Toast'
import { useLoras, useMedia, type MediaItem, mediaName } from '../media/api'
import { GpuNote } from '../media/gates'
import { useModelGate } from '../media/useModelGate'
import { Advanced, Locked, OptionCards, RangeField, Section, Segmented, Switch, TextArea } from '../media/kit'
import { LaunchCard } from '../media/LaunchCard'
import { LoraPicker } from '../media/LoraPicker'
import { MediaPicker } from '../media/MediaPicker'
import { RefSlots, type RefRole } from '../media/RefSlots'
import s from '../media/Studio.module.css'
import { lorasFor, minutes, resize, seconds, type Ratio } from '../media/util'
import {
  useRef2va,
  useStartSequence,
  useVideoModels,
  type Ref2VaProblem,
  type Ref2VaReference,
  type Ref2VaRequest,
  type Ref2VaResult,
  type Sequence,
  type SequenceBody,
} from './api'
import { useModelText } from './labels'
import { RunPanel } from './RunPanel'
import {
  capabilities,
  continuationDraft,
  plan,
  presetsFor,
  useVideoContext,
  type CreateDraft,
  type PresetId,
} from './studio'

const FORM_ID = 'video-form'
const PRESET_IDS: PresetId[] = ['draft', 'std', 'hq']
const PRESET_ICON = { draft: 'bolt', std: 'film', hq: 'sparkle' } as const
const RATIOS: Ratio[] = ['16:9', '9:16', '1:1']
const RATIO_KEY = { '16:9': 'landscape', '9:16': 'portrait', '1:1': 'square', '4:3': 'landscape', '3:4': 'portrait' } as const
const randomSeed = () => Math.floor(Math.random() * 99_999)

/** Créer: model, preset, prompt (free or guided), references, LoRA, format and advanced settings, with the sticky summary. */
export function CreatePage() {
  const { t, i18n } = useTranslation()
  const { create: d, setCreate, createSavedAt, run, setRun, runView } = useVideoContext()
  const toast = useToast()
  const modelText = useModelText()
  const models = useVideoModels()
  const storeModels = useModels()
  const engines = useEngines()
  const loras = useLoras()
  const start = useStartSequence()
  const form = useRef<HTMLFormElement>(null)
  const [promptError, setPromptError] = useState('')
  const [musicOpen, setMusicOpen] = useState(false)

  const list = models.data ?? []
  const model = list.find((m) => m.id === d.model) ?? list[0]
  const caps = capabilities(model)
  const gate = useModelGate(model?.engineId, model?.id)
  const available = lorasFor(loras.data ?? [], model?.id)
  const activeLoras = available.filter((l) => l.id in d.loras)
  const locked = d.parent !== undefined
  const presets = presetsFor(model?.id ?? '')
  const p = plan(model?.id ?? '', caps, { w: d.w, h: d.h, seconds: d.seconds, steps: d.steps })
  const busy = start.isPending || (run !== null && runView.active)
  const blocked = !model || gate.blocked || (locked && model.id !== d.model)
  const refCount = Object.values(d.refs).filter(Boolean).length

  const videos = useMedia('video')
  const images = useMedia('image')
  const names = useMemo(
    () => new Map<string, string>([...(videos.data ?? []), ...(images.data ?? [])].map((m: MediaItem) => [m.id, mediaName(m)])),
    [videos.data, images.data],
  )

  const patch = (x: Partial<CreateDraft>) => {
    setCreate((prev) => ({ ...prev, ...x }))
  }
  const custom = (x: Partial<CreateDraft>) => {
    patch({ ...x, preset: 'custom' })
  }
  const applyPreset = (id: PresetId, modelId: string, turbo?: boolean) => {
    const pr = presetsFor(modelId)[id]
    patch({
      preset: id,
      model: modelId,
      w: pr.w,
      h: pr.h,
      seconds: pr.seconds,
      steps: pr.steps,
      ratio: '16:9',
      turbo: pr.turbo ?? turbo ?? false,
    })
  }
  const pickModel = (id: string) => {
    const next = list.find((m) => m.id === id)
    const c = capabilities(next)
    applyPreset('draft', id, c.turbo)
    patch({ audio: c.musicInput ? d.audio : 'native' })
  }
  const pickRatio = (ratio: Ratio) => {
    const size = resize(d.w, d.h, ratio, 32)
    custom({ ratio, w: size.w, h: size.h })
  }

  // ---- Guided scene: the brain composes the prompt ----
  const compose = useRef2va()
  const [composed, setComposed] = useState<Ref2VaResult | null>(null)
  const [problem, setProblem] = useState<(Ref2VaProblem & { title?: string }) | null>(null)
  const request = useMemo(() => buildRequest(d, caps.references, caps.loras ? activeLoras : [], d.parent !== undefined), [d, caps.references, caps.loras, activeLoras])
  const requestKey = JSON.stringify(request)
  const { mutate: composeNow } = compose
  useEffect(() => {
    if (!d.guided) return
    const id = setTimeout(() => {
      composeNow(request, {
        onSuccess: (r) => {
          setComposed(r)
          setProblem(null)
        },
        onError: (e) => {
          const body = (e as { problem?: Ref2VaProblem }).problem
          setProblem(body ?? { code: 'field_required' })
        },
      })
    }, 400)
    return () => {
      clearTimeout(id)
    }
    // `request` is captured through its serialized form: it is rebuilt on every render.
    // oxlint-disable-next-line react-hooks/exhaustive-deps
  }, [d.guided, requestKey, composeNow])

  const guide = (x: Partial<CreateDraft['guide']>) => {
    patch({ guide: { ...d.guide, ...x } })
  }

  // ---- Submit ----
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!model || blocked || busy) return
    if (!d.prompt.trim() && !d.parent) {
      setPromptError(t('video.prompt.required'))
      patch({ guided: false })
      setTimeout(() => form.current?.querySelector('textarea')?.focus(), 0)
      return
    }
    const references = caps.references && !locked
      ? Object.entries(d.refs).flatMap(([role, v]) => (v ? [{ mediaId: v.mediaId, role }] : []))
      : []
    const body: SequenceBody = {
      prompt: d.prompt.trim(),
      steps: d.steps,
      seed: d.seed,
      frames: p.frames,
      fps: caps.fps,
      ...(caps.loras && activeLoras.length > 0 && { loras: activeLoras.map((l) => ({ loraId: l.id, weight: d.loras[l.id] ?? 1 })) }),
      ...(caps.turbo && { turbo: d.turbo }),
      ...(!locked && {
        model: model.id,
        width: d.w,
        height: d.h,
        ...(references.length > 0 && { references }),
        ...(caps.musicInput && d.audio === 'music' && d.music && { audioMediaId: d.music.mediaId }),
      }),
    }
    start.mutate(
      { body, ...(d.parent ? { continueFrom: d.parent.id } : {}) },
      {
        onSuccess: (seq) => {
          setRun({ id: seq.id, taskId: seq.taskId, minutes: p.minutes })
          if (!d.seedLock) patch({ seed: randomSeed() })
        },
      },
    )
  }

  const continueFrom = (sequence: Sequence) => {
    setCreate(continuationDraft(sequence, names))
    setRun(null)
    toast.show(t('video.continue.toast'))
    setTimeout(() => form.current?.querySelector('textarea')?.focus(), 60)
  }

  // ---- Options ----
  const roles: RefRole[] = [
    { id: 'structure', title: t('video.refs.structure.title'), description: t('video.refs.structure.description'), icon: 'film', accept: 'video' },
    { id: 'character', title: t('video.refs.character.title'), description: t('video.refs.character.description'), icon: 'user', accept: 'image' },
    { id: 'style', title: t('video.refs.style.title'), description: t('video.refs.style.description'), icon: 'image', accept: 'image' },
  ]
  const info = (id: string) => storeModels.data?.items.find((x) => x.modelId === id)
  const gpusOf = (engineId: string) => engines.data?.find((e) => e.id === engineId)?.requirements.gpus.min

  const modelOptions = list.map((m) => {
    const text = modelText(m.id)
    const c = capabilities(m)
    const gpus = gpusOf(m.engineId)
    return {
      value: m.id,
      title: text.name,
      icon: 'sparkle' as const,
      description: text.description,
      disabled: locked,
      meta: (
        <>
          {text.badge && <Badge tone="accent">{text.badge}</Badge>}
          {gpus !== undefined && <Badge>{t('video.model.gpus', { count: gpus })}</Badge>}
          {c.references && <Badge>{t('video.model.refsLoras')}</Badge>}
          {info(m.id)?.licenseAccepted === false && <Badge tone="warn">{t('video.model.licence')}</Badge>}
        </>
      ),
    }
  })
  const presetOptions = PRESET_IDS.map((id) => {
    const pr = presets[id]
    const est = plan(model?.id ?? '', caps, { w: pr.w, h: pr.h, seconds: pr.seconds, steps: pr.steps }).minutes
    return {
      value: id,
      title: t(`video.preset.${id}.name`),
      icon: PRESET_ICON[id],
      description: `${String(pr.w)} × ${String(pr.h)} · ${String(pr.seconds)} s${caps.turbo ? ` · ${pr.turbo ? t('video.preset.turbo') : t('video.preset.noTurbo')}` : ` · ${t('video.steps', { count: pr.steps })}`}`,
      estimate: minutes(est),
    }
  })
  const otherWith = (pick: (m: NonNullable<typeof model>) => boolean) => list.find((m) => m.id !== model?.id && pick(m))
  const refsTarget = otherWith((m) => capabilities(m).references)
  const loraTarget = otherWith((m) => capabilities(m).loras)

  const rows: [string, string][] = [
    [t('video.summary.model'), model ? modelText(model.id).name + (caps.turbo && d.turbo ? ' · Turbo' : '') : '…'],
    [t('video.summary.preset'), d.preset === 'custom' ? t('video.summary.custom') : t(`video.preset.${d.preset}.name`)],
    [t('video.summary.duration'), `${seconds(p.real, i18n.language)} (${t('video.frames', { count: p.frames })})`],
    [t('video.summary.steps'), String(d.steps)],
  ]
  if (caps.references) rows.push([t('video.summary.refs'), refCount > 0 ? String(refCount) : t('video.summary.none')])
  if (caps.loras) rows.push([t('video.summary.loras'), activeLoras.length > 0 ? t('video.summary.lorasActive', { count: activeLoras.length }) : t('video.summary.none')])
  const gpuNeed = model ? gpusOf(model.engineId) : undefined
  if (gpuNeed !== undefined) rows.push([t('video.summary.gpus'), t('video.model.gpus', { count: gpuNeed })])

  const audioHint = !caps.musicInput ? t('video.adv.audioNative', { model: model ? modelText(model.id).name : '' }) : d.audio === 'music' ? t('video.adv.audioMusic') : t('video.adv.audioNativeH3')
  const disabledByParent = locked

  return (
    <>
      {run && (
        <RunPanel
          run={run}
          runView={runView}
          model={model}
          setRun={setRun}
          onVariant={() => {
            patch({ seed: d.seedLock ? d.seed + 1 : randomSeed() })
            setRun(null)
            toast.show(t('video.run.variantToast'))
          }}
          onContinue={continueFrom}
          onDraftPreset={() => {
            if (model) applyPreset('draft', model.id, caps.turbo)
            setRun(null)
            toast.show(t('video.run.draftApplied'))
          }}
        />
      )}
      <div className={s.createGrid}>
        <form ref={form} id={FORM_ID} className={`${s.card} ${s.form}`} noValidate autoComplete="off" onSubmit={submit}>
          {d.parent && (
            <div className={s.sec} style={{ borderTop: 0, paddingBottom: 0 }}>
              <Notice tone="info" title={t('video.continue.title', { title: d.parent.title })}>
                {t('video.continue.text')}
                <div className={s.actions} style={{ marginTop: 'var(--space-2)' }}>
                  <Button
                    size="sm"
                    onClick={() => {
                      patch({ parent: undefined })
                      toast.show(t('video.continue.cleared'))
                    }}
                  >
                    {t('video.continue.new')}
                  </Button>
                </div>
              </Notice>
            </div>
          )}

          <Section title={t('video.model.title')} sub={t('video.model.sub')}>
            {models.isError ? (
              <Notice tone="danger" alert>
                {errorMessage(models.error, t('video.model.loadFailed'))}
              </Notice>
            ) : list.length === 0 ? (
              <p className={s.hint}>{models.isPending ? t('common.loading') : t('video.model.none')}</p>
            ) : (
              <OptionCards name="model" label={t('video.model.title')} value={model?.id ?? ''} options={modelOptions} onChange={pickModel} />
            )}
            {model && !caps.references && (
              <Notice tone="info" title={t('video.model.limitsTitle', { model: modelText(model.id).name })}>
                {t('video.model.limits')}
              </Notice>
            )}
          </Section>

          <Section title={t('video.preset.title')} sub={t('video.preset.sub')} right={d.preset === 'custom' ? t('video.preset.custom') : undefined}>
            <OptionCards
              name="preset"
              label={t('video.preset.title')}
              value={d.preset === 'custom' ? '' : d.preset}
              options={presetOptions}
              onChange={(id) => {
                if (model) applyPreset(id, model.id, caps.turbo)
              }}
            />
          </Section>

          <Section title={t('video.prompt.title')}>
            <div className={s.row}>
              <Segmented
                name="pmode"
                label={t('video.prompt.mode')}
                value={d.guided ? 'guided' : 'free'}
                options={[
                  { value: 'free', label: t('video.prompt.free') },
                  { value: 'guided', label: t('video.prompt.guidedMode') },
                ]}
                onChange={(v) => {
                  patch({ guided: v === 'guided' })
                }}
              />
              <span className={s.hint}>{t('video.prompt.guidedHint')}</span>
            </div>
            {!d.guided ? (
              <TextArea
                label={t('video.prompt.label')}
                hint={t('video.prompt.hint')}
                error={promptError}
                rows={4}
                placeholder={t('video.prompt.placeholder')}
                value={d.prompt}
                onChange={(e) => {
                  setPromptError('')
                  patch({ prompt: e.target.value })
                }}
              />
            ) : (
              <div className={s.guided}>
                <div className={s.two}>
                  <TextField label={t('video.guide.style')} value={d.guide.style} placeholder={t('video.guide.stylePlaceholder')} onChange={(e) => { guide({ style: e.target.value }) }} />
                  <TextField label={t('video.guide.framing')} value={d.guide.framing} placeholder={t('video.guide.framingPlaceholder')} onChange={(e) => { guide({ framing: e.target.value }) }} />
                </div>
                <TextField label={t('video.guide.summary')} value={d.guide.summary} placeholder={t('video.guide.summaryPlaceholder')} onChange={(e) => { guide({ summary: e.target.value }) }} />
                {d.refs['structure'] && caps.references && (
                  <div className={s.two}>
                    <TextField label={t('video.guide.provides')} value={d.guide.structureProvides} placeholder={t('video.guide.providesPlaceholder')} onChange={(e) => { guide({ structureProvides: e.target.value }) }} />
                    <TextField label={t('video.guide.keeps')} value={d.guide.structureKeeps} placeholder={t('video.guide.keepsPlaceholder')} onChange={(e) => { guide({ structureKeeps: e.target.value }) }} />
                  </div>
                )}
                {d.refs['style'] && caps.references && (
                  <TextField label={t('video.guide.styleImage')} value={d.guide.styleDescription} placeholder={t('video.guide.styleImagePlaceholder')} onChange={(e) => { guide({ styleDescription: e.target.value }) }} />
                )}
                {request.characters.length > 0 && (
                  <>
                    <div className={s.two}>
                      <TextField label={t('video.guide.characterName')} value={d.guide.characterName} placeholder={activeLoras[0]?.name ?? ''} onChange={(e) => { guide({ characterName: e.target.value }) }} />
                      <TextField label={t('video.guide.characterDescription')} value={d.guide.characterDescription} placeholder={t('video.guide.characterDescriptionPlaceholder')} onChange={(e) => { guide({ characterDescription: e.target.value }) }} />
                    </div>
                    <div className={s.two}>
                      <TextField label={t('video.guide.characterAnatomy')} value={d.guide.characterAnatomy} placeholder={t('video.guide.characterAnatomyPlaceholder')} onChange={(e) => { guide({ characterAnatomy: e.target.value }) }} />
                      <TextField label={t('video.guide.characterAction')} value={d.guide.characterAction} placeholder={t('video.guide.characterActionPlaceholder')} onChange={(e) => { guide({ characterAction: e.target.value }) }} />
                    </div>
                  </>
                )}
                <TextField label={t('video.guide.constraints')} value={d.guide.constraints} placeholder={t('video.guide.constraintsPlaceholder')} onChange={(e) => { guide({ constraints: e.target.value }) }} />
                <Checkbox label={t('video.guide.fixedCamera')} checked={d.guide.fixedCamera} onChange={(e) => { guide({ fixedCamera: e.target.checked }) }} />
                <div>
                  <p className={s.lbl} style={{ marginBottom: '0.35rem' }}>{t('video.guide.preview')}</p>
                  <pre className={s.composed} tabIndex={0} aria-label={t('video.guide.previewLabel')}>
                    {composed?.prompt ?? t('video.guide.previewEmpty')}
                  </pre>
                </div>
                {composed && (
                  <div className={s.tagrow} aria-label={t('video.guide.tags')}>
                    {composed.labels.references.map((label, i) => (
                      <span key={label}>
                        <code>{label}</code> <span className={s.hint}>{request.references[i]?.path ?? ''}</span>
                      </span>
                    ))}
                    {Object.entries(composed.labels.characters).map(([name, label]) => (
                      <span key={label}>
                        <code>{label}</code> <span className={s.hint}>{name}</span>
                      </span>
                    ))}
                  </div>
                )}
                {problem && (
                  <Notice tone="info">
                    {problem.code === 'field_required'
                      ? t('video.guide.missing', {
                          fields: (problem.details?.fields ?? []).map((f) => t(`video.guide.fields.${f}`, { defaultValue: f })).join(', '),
                        })
                      : t(`video.guide.errors.${problem.code}`, { defaultValue: t('video.guide.errors.other') })}
                  </Notice>
                )}
                <div className={s.row}>
                  <Button
                    icon="check"
                    disabled={!composed || problem !== null}
                    onClick={() => {
                      if (!composed) return
                      patch({ prompt: composed.prompt, guided: false })
                      toast.show(t('video.guide.inserted'))
                    }}
                  >
                    {t('video.guide.use')}
                  </Button>
                  <span className={s.hint}>{t('video.guide.useHint')}</span>
                </div>
              </div>
            )}
          </Section>

          <Section title={t('video.refs.title')} tag={t('video.optional')} sub={t('video.refs.sub')}>
            {caps.references && !locked ? (
              <RefSlots
                roles={roles}
                value={d.refs}
                onChange={(role, value) => {
                  setCreate((prev) => ({ ...prev, refs: { ...prev.refs, [role]: value ?? undefined } }))
                }}
              />
            ) : (
              <Locked
                text={locked ? t('video.refs.lockedParent') : t('video.refs.locked', { model: model ? modelText(model.id).name : '' })}
                actionLabel={!locked && refsTarget ? t('video.switchTo', { name: modelText(refsTarget.id).name }) : undefined}
                onAction={() => {
                  if (refsTarget) pickModel(refsTarget.id)
                }}
              />
            )}
          </Section>

          <Section title={t('video.lora.title')} tag={t('video.optional')}>
            <div className={s.loraBox}>
              {caps.turbo ? (
                <Switch checked={d.turbo} label={t('video.lora.turbo')} hint={t('video.lora.turboHint')} onChange={(v) => { custom({ turbo: v, steps: v ? 6 : 20 }) }} />
              ) : null}
              {caps.loras ? (
                available.length > 0 ? (
                  <LoraPicker loras={available} value={d.loras} onChange={(next) => { patch({ loras: next }) }} noneHint={t('video.lora.none')} />
                ) : (
                  <p className={s.hint}>{t('video.lora.empty')}</p>
                )
              ) : (
                <Locked
                  text={t('video.lora.locked', { model: model ? modelText(model.id).name : '' })}
                  actionLabel={loraTarget ? t('video.switchTo', { name: modelText(loraTarget.id).name }) : undefined}
                  onAction={() => {
                    if (loraTarget) pickModel(loraTarget.id)
                  }}
                />
              )}
            </div>
          </Section>

          <Section title={t('video.format.title')}>
            <div className={s.row}>
              <Segmented
                name="ratio"
                label={t('video.format.ratio')}
                value={d.ratio}
                disabled={disabledByParent}
                options={RATIOS.map((r) => ({ value: r, label: `${r} ${t(`video.format.${RATIO_KEY[r]}`)}` }))}
                onChange={pickRatio}
              />
            </div>
            <RangeField
              label={t('video.format.duration')}
              hint={d.seconds > 10 ? t('video.format.durationLong') : t('video.format.durationHint')}
              min={2}
              max={15}
              step={1}
              value={d.seconds}
              display={`${String(d.seconds)} s`}
              onChange={(v) => {
                custom({ seconds: v })
              }}
            />
          </Section>

          <Advanced title={t('video.adv.title')} summary={t('video.adv.summary', { w: d.w, h: d.h, steps: d.steps, seed: d.seed })}>
            <div className={s.advGrid}>
              <TextField label={t('video.adv.width')} type="number" min={256} max={1920} step={16} value={d.w} disabled={disabledByParent} onChange={(e) => { custom({ w: Number(e.target.value) || 0 }) }} />
              <TextField label={t('video.adv.height')} type="number" min={256} max={1920} step={16} value={d.h} disabled={disabledByParent} onChange={(e) => { custom({ h: Number(e.target.value) || 0 }) }} />
              <TextField label={t('video.adv.steps')} type="number" min={2} max={60} step={1} value={d.steps} onChange={(e) => { custom({ steps: Number(e.target.value) || 0 }) }} />
            </div>
            <p className={s.hint}>{p.ow !== d.w || p.oh !== d.h ? t('video.adv.sizeRounded', { w: p.ow, h: p.oh }) : t('video.adv.sizeExact', { w: p.ow, h: p.oh })}</p>
            <div className={s.seedrow}>
              <TextField label={t('video.adv.seed')} type="number" min={0} step={1} value={d.seed} onChange={(e) => { patch({ seed: Number(e.target.value) || 0 }) }} />
              <Button icon="dice" aria-label={t('video.adv.dice')} title={t('video.adv.dice')} onClick={() => { patch({ seed: randomSeed(), seedLock: false }) }} />
            </div>
            <Checkbox label={t('video.adv.seedLock')} description={t('video.adv.seedLockHint')} checked={d.seedLock} onChange={(e) => { patch({ seedLock: e.target.checked }) }} />
            <div className={s.field}>
              <span className={s.lbl}>{t('video.adv.audio')}</span>
              <Segmented
                name="audio"
                label={t('video.adv.audio')}
                value={d.audio}
                disabled={!caps.musicInput || locked}
                options={[
                  { value: 'native', label: t('video.adv.audioNativeOption') },
                  { value: 'music', label: t('video.adv.audioMusicOption') },
                ]}
                onChange={(v) => {
                  patch({ audio: v })
                  if (v === 'music' && !d.music) setMusicOpen(true)
                }}
              />
              {d.audio === 'music' && d.music && (
                <p className={s.hint}>
                  <Icon name="music" size={14} /> {d.music.name}{' '}
                  <button type="button" className={s.chip} onClick={() => { setMusicOpen(true) }}>{t('studio.slot.change')}</button>
                </p>
              )}
              <p className={s.hint}>{audioHint}</p>
            </div>
          </Advanced>
        </form>

        <LaunchCard
          formId={FORM_ID}
          frame={{ w: p.ow, h: p.oh, label: `${String(p.ow)} × ${String(p.oh)}`, sub: t(`video.format.${RATIO_KEY[d.ratio]}`) }}
          rows={rows}
          estimate={{ text: minutes(p.minutes), minutes: p.minutes }}
          gpuNote={<GpuNote engineId={model?.engineId} />}
          gate={gate.node}
          cta={busy ? t('video.go.running') : d.parent ? t('video.go.continue') : t('video.go.cta')}
          disabled={blocked || busy}
          hint={gate.blocked ? t('video.go.hintBlocked') : busy ? t('video.go.hintBusy') : ''}
          savedAt={createSavedAt}
        />
      </div>
      {start.isError && (
        <Notice tone="danger" alert>
          {errorMessage(start.error, t('video.run.startFailed'))}
        </Notice>
      )}
      <MediaPicker
        open={musicOpen}
        onClose={() => {
          setMusicOpen(false)
          if (!d.music) patch({ audio: 'native' })
        }}
        kind="audio"
        title={t('video.adv.pickMusic')}
        onPick={(m) => {
          patch({ music: { mediaId: m.id, name: mediaName(m) }, audio: 'music' })
          setMusicOpen(false)
        }}
      />
    </>
  )
}

/** The structured request of the prompt composer, from the form. */
function buildRequest(d: CreateDraft, withRefs: boolean, loras: { name: string }[], continuation: boolean): Ref2VaRequest {
  const g = d.guide
  const references: Ref2VaReference[] = []
  const structure = d.refs['structure']
  const style = d.refs['style']
  if (withRefs && structure) references.push({ path: structure.name, video: true, role: 'structure', provides: g.structureProvides, keeps: g.structureKeeps })
  if (withRefs && style) references.push({ path: style.name, video: false, role: 'style', description: g.styleDescription })
  const first = loras[0]
  return {
    framing: g.framing,
    style: g.style,
    summary: g.summary,
    characters: first
      ? [{ name: g.characterName || first.name, description: g.characterDescription, anatomy: g.characterAnatomy, action: g.characterAction }]
      : [],
    references,
    elements: [],
    details: [],
    constraints: g.constraints.split(';').map((c) => c.trim()).filter(Boolean),
    fixedCamera: g.fixedCamera,
    continuation,
  }
}
