import { useRef, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Checkbox, TextField } from '../../ui/Fields'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { useLoras, type LoraWeight, type MediaReference } from '../media/api'
import { GpuNote } from '../media/gates'
import { useModelGate } from '../media/useModelGate'
import { Advanced, OptionCards, RangeField, Section, Segmented, TextArea } from '../media/kit'
import { LaunchCard } from '../media/LaunchCard'
import { LoraPicker } from '../media/LoraPicker'
import { RefSlots, type RefRole } from '../media/RefSlots'
import s from '../media/Studio.module.css'
import { ceilTo, lorasFor, minutes, resize, type Ratio } from '../media/util'
import { useImageModels, useStartGeneration, type GenerationBody, type ImageRole } from './api'
import { useModelText } from './labels'
import { RunPanel } from './RunPanel'
import {
  imageMinutes,
  MAX_COUNT,
  nextSeed,
  PRESET_IDS,
  PRESETS,
  presetSize,
  randomSeed,
  RATIO_LIST,
  SIDE_STEP,
  useImageContext,
  type CreateDraft,
  type PresetId,
} from './studio'

const RATIO_KEY: Record<Ratio, string> = { '1:1': 'r11', '4:3': 'r43', '3:4': 'r34', '16:9': 'r169', '9:16': 'r916' }
const PRESET_ICON = { draft: 'bolt', std: 'image', hq: 'sparkle' } as const
const ROLE_ICON = { edit: 'image', subject: 'user', style: 'sparkle' } as const
const ROLES: ImageRole[] = ['edit', 'subject', 'style']
const FORM_ID = 'image-form'

/** Créer: model, preset, prompt, references, LoRA, format and advanced settings, with the sticky summary. */
export function CreatePage() {
  const { t } = useTranslation()
  const { create: d, setCreate, createSavedAt, run, setRun, runView } = useImageContext()
  const models = useImageModels()
  const loras = useLoras()
  const start = useStartGeneration()
  const modelText = useModelText()
  const form = useRef<HTMLFormElement>(null)
  const [promptError, setPromptError] = useState('')

  const list = models.data ?? []
  const model = list.find((m) => m.id === d.model) ?? list[0]
  const gate = useModelGate(model?.engineId, model?.id)
  const canEdit = model?.imageToImage !== false
  const canLora = model?.loras !== false
  const maxCount = Math.min(MAX_COUNT, model?.maxCount ?? MAX_COUNT)
  const count = Math.min(d.count, maxCount)
  const available = lorasFor(loras.data ?? [], model?.id)
  const activeLoras = available.filter((l) => l.id in d.loras)
  const refRoles = ROLES.filter((r) => d.refs[r])
  const busy = start.isPending || (run !== null && runView.active)
  const blocked = !model || gate.blocked
  const perImage = imageMinutes(d)
  const total = perImage * count
  const ow = ceilTo(d.w, SIDE_STEP)
  const oh = ceilTo(d.h, SIDE_STEP)

  const patch = (p: Partial<CreateDraft>) => {
    setCreate((prev) => ({ ...prev, ...p }))
  }
  const custom = (p: Partial<CreateDraft>) => {
    patch({ ...p, preset: 'custom' })
  }
  const pickPreset = (id: PresetId) => {
    const size = presetSize(id, d.ratio)
    patch({ preset: id, w: size.w, h: size.h, steps: PRESETS[id].steps })
  }
  const pickRatio = (ratio: Ratio) => {
    const size = resize(d.w, d.h, ratio, SIDE_STEP)
    custom({ ratio, w: size.w, h: size.h })
  }

  const roles: RefRole[] = ROLES.map((r) => ({
    id: r,
    title: t(`image.refs.roles.${r}.title`),
    description: t(`image.refs.roles.${r}.description`),
    icon: ROLE_ICON[r],
    accept: 'image',
  }))
  const switchTo = (pick: (m: (typeof list)[number]) => boolean) => list.find((m) => m.id !== model?.id && pick(m))

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!model || blocked || busy) return
    if (!d.prompt.trim()) {
      setPromptError(t('image.prompt.required'))
      form.current?.querySelector('textarea')?.focus()
      return
    }
    const references: MediaReference[] = canEdit ? refRoles.flatMap((r) => {
          const ref = d.refs[r]
          return ref ? [{ mediaId: ref.mediaId, role: r }] : []
        }) : []
    const weights: LoraWeight[] = canLora ? activeLoras.map((l) => ({ loraId: l.id, weight: d.loras[l.id] ?? 1 })) : []
    const body: GenerationBody = {
      model: model.id,
      prompt: d.prompt.trim(),
      ...(d.negative.trim() && { negativePrompt: d.negative.trim() }),
      ...(references.length > 0 && { references }),
      ...(references.some((r) => r.role === 'edit') && { strength: d.strength }),
      width: d.w,
      height: d.h,
      steps: d.steps,
      guidance: d.guidance,
      seed: d.seed,
      count,
      ...(weights.length > 0 && { loras: weights }),
    }
    start.mutate(body, {
      onSuccess: (g) => {
        setRun({ generationId: g.id, taskId: g.taskId, minutes: total })
      },
    })
  }

  const modelOptions = list.map((m) => {
    const text = modelText(m.id)
    return {
      value: m.id,
      title: text.name,
      icon: 'sparkle' as const,
      description: text.description,
      meta: (
        <>
          {text.badge && <Badge tone="accent">{text.badge}</Badge>}
          {m.imageToImage !== false && <Badge>{t('image.model.refs')}</Badge>}
          {m.loras !== false && <Badge>{t('image.model.loras')}</Badge>}
          {m.licenseAccepted === false && <Badge tone="warn">{t('image.model.licence')}</Badge>}
        </>
      ),
    }
  })

  const presetOptions = PRESET_IDS.map((id) => {
    const size = presetSize(id, d.ratio)
    return {
      value: id,
      title: t(`image.preset.${id}.name`),
      icon: PRESET_ICON[id],
      description: `${String(size.w)} × ${String(size.h)} · ${t('image.steps', { count: PRESETS[id].steps })}`,
      estimate: minutes(imageMinutes({ ...size, steps: PRESETS[id].steps }) * count),
    }
  })

  const rows: [string, string][] = [
    [t('image.summary.model'), model ? modelText(model.id).name : '…'],
    [t('image.summary.preset'), d.preset === 'custom' ? t('image.summary.custom') : t(`image.preset.${d.preset}.name`)],
    [t('image.summary.count'), String(count)],
    [t('image.summary.steps'), String(d.steps)],
    [t('image.summary.guidance'), String(d.guidance)],
  ]
  if (canEdit) rows.push([t('image.summary.refs'), refRoles.length > 0 ? String(refRoles.length) : t('image.summary.none')])
  if (canLora) rows.push([t('image.summary.loras'), activeLoras.length > 0 ? String(activeLoras.length) : t('image.summary.none')])

  return (
    <>
      {run && (
        <RunPanel
          run={run}
          runView={runView}
          setRun={setRun}
          onVariant={() => {
            patch({ seed: nextSeed(d.seed, count, d.seedLock) })
            setRun(null)
          }}
        />
      )}
      <div className={s.stack} style={{ marginBottom: 'var(--space-5)' }}>
        <Notice tone="warn" title={t('image.licence.title')}>
          {t('image.licence.text')}
        </Notice>
      </div>
      <div className={s.createGrid}>
        <form ref={form} id={FORM_ID} className={`${s.card} ${s.form}`} noValidate autoComplete="off" onSubmit={submit}>
          <Section title={t('image.model.title')} sub={t('image.model.sub')}>
            {models.isError ? (
              <Notice tone="danger" alert>
                {errorMessage(models.error, t('image.model.loadFailed'))}
              </Notice>
            ) : list.length === 0 ? (
              <p className={s.hint}>{models.isPending ? t('common.loading') : t('image.model.none')}</p>
            ) : (
              <OptionCards
                name="model"
                label={t('image.model.title')}
                value={model?.id ?? ''}
                options={modelOptions}
                onChange={(id) => {
                  patch({ model: id })
                }}
              />
            )}
          </Section>

          <Section title={t('image.preset.title')} sub={t('image.preset.sub')} right={d.preset === 'custom' ? t('image.preset.custom') : undefined}>
            <OptionCards
              name="preset"
              label={t('image.preset.title')}
              value={d.preset === 'custom' ? '' : d.preset}
              options={presetOptions}
              onChange={pickPreset}
            />
          </Section>

          <Section title={t('image.prompt.title')}>
            <TextArea
              label={t('image.prompt.label')}
              hint={t('image.prompt.hint')}
              error={promptError}
              rows={4}
              placeholder={t('image.prompt.placeholder')}
              value={d.prompt}
              onChange={(e) => {
                setPromptError('')
                patch({ prompt: e.target.value })
              }}
            />
          </Section>

          <Section title={t('image.refs.title')} tag={t('image.optional')} sub={t('image.refs.sub')}>
            {canEdit ? (
              <>
                <RefSlots
                  roles={roles}
                  value={d.refs}
                  onChange={(role, value) => {
                    setCreate((prev) => ({ ...prev, refs: { ...prev.refs, [role]: value ?? undefined } }))
                  }}
                />
                {d.refs.edit && (
                  <RangeField
                    label={t('image.refs.strength')}
                    hint={t('image.refs.strengthHint')}
                    min={0}
                    max={1}
                    step={0.05}
                    value={d.strength}
                    display={`${String(Math.round(d.strength * 100))} %`}
                    onChange={(strength) => {
                      patch({ strength })
                    }}
                  />
                )}
              </>
            ) : (
              <Locked
                text={t('image.refs.locked', { model: model ? modelText(model.id).name : '' })}
                target={switchTo((m) => m.imageToImage !== false)}
                onSwitch={(id) => {
                  patch({ model: id })
                }}
              />
            )}
          </Section>

          <Section title={t('image.lora.title')} tag={t('image.optional')}>
            {canLora ? (
              available.length > 0 ? (
                <LoraPicker
                  loras={available}
                  value={d.loras}
                  onChange={(next) => {
                    patch({ loras: next })
                  }}
                  noneHint={t('image.lora.none')}
                />
              ) : (
                <p className={s.hint}>{t('image.lora.empty')}</p>
              )
            ) : (
              <Locked
                text={t('image.lora.locked', { model: model ? modelText(model.id).name : '' })}
                target={switchTo((m) => m.loras !== false)}
                onSwitch={(id) => {
                  patch({ model: id })
                }}
              />
            )}
          </Section>

          <Section title={t('image.format.title')}>
            <div className={s.row}>
              <Segmented
                name="ratio"
                label={t('image.format.ratio')}
                value={d.ratio}
                options={RATIO_LIST.map((r) => ({ value: r, label: `${r} ${t(`image.ratio.${RATIO_KEY[r]}`)}` }))}
                onChange={pickRatio}
              />
            </div>
            <RangeField
              label={t('image.format.count')}
              hint={t('image.format.countHint', { max: maxCount })}
              min={1}
              max={maxCount}
              step={1}
              value={count}
              display={t('image.format.countValue', { count })}
              onChange={(n) => {
                patch({ count: n })
              }}
            />
          </Section>

          <Advanced
            title={t('image.adv.title')}
            summary={t('image.adv.summary', { w: d.w, h: d.h, steps: d.steps, seed: d.seed })}
          >
            <div className={s.advGrid}>
              <TextField
                label={t('image.adv.width')}
                type="number"
                min={256}
                max={2048}
                step={SIDE_STEP}
                value={d.w}
                onChange={(e) => {
                  custom({ w: Number(e.target.value) || 0 })
                }}
              />
              <TextField
                label={t('image.adv.height')}
                type="number"
                min={256}
                max={2048}
                step={SIDE_STEP}
                value={d.h}
                onChange={(e) => {
                  custom({ h: Number(e.target.value) || 0 })
                }}
              />
              <TextField
                label={t('image.adv.steps')}
                type="number"
                min={1}
                max={100}
                step={1}
                value={d.steps}
                onChange={(e) => {
                  custom({ steps: Number(e.target.value) || 0 })
                }}
              />
              <TextField
                label={t('image.adv.guidance')}
                type="number"
                min={0}
                max={20}
                step={0.5}
                value={d.guidance}
                onChange={(e) => {
                  patch({ guidance: Number(e.target.value) || 0 })
                }}
              />
            </div>
            <p className={s.hint}>
              {ow !== d.w || oh !== d.h ? t('image.adv.sizeRounded', { w: ow, h: oh }) : t('image.adv.sizeExact', { w: ow, h: oh })}
            </p>
            <div className={s.field}>
              <label htmlFor="image-negative" className={s.lbl}>
                {t('image.adv.negative')}
              </label>
              <textarea
                id="image-negative"
                className={s.input}
                style={{ minHeight: '4.5rem' }}
                rows={2}
                value={d.negative}
                placeholder={t('image.adv.negativePlaceholder')}
                onChange={(e) => {
                  patch({ negative: e.target.value })
                }}
              />
              <p className={s.hint}>{t('image.adv.negativeHint')}</p>
            </div>
            <div className={s.seedrow}>
              <TextField
                label={t('image.adv.seed')}
                type="number"
                min={0}
                step={1}
                value={d.seed}
                onChange={(e) => {
                  patch({ seed: Number(e.target.value) || 0 })
                }}
              />
              <Button
                icon="dice"
                aria-label={t('image.adv.dice')}
                title={t('image.adv.dice')}
                onClick={() => {
                  patch({ seed: randomSeed(), seedLock: false })
                }}
              />
            </div>
            <Checkbox
              label={t('image.adv.seedLock')}
              description={t('image.adv.seedLockHint')}
              checked={d.seedLock}
              onChange={(e) => {
                patch({ seedLock: e.target.checked })
              }}
            />
          </Advanced>
        </form>

        <LaunchCard
          formId={FORM_ID}
          frame={{ w: ow, h: oh, label: `${String(ow)} × ${String(oh)}`, sub: t(`image.ratio.${RATIO_KEY[d.ratio]}`) }}
          rows={rows}
          estimate={{ text: minutes(total), minutes: total }}
          gpuNote={<GpuNote engineId={model?.engineId} />}
          gate={gate.node}
          cta={busy ? t('image.go.running') : t('image.go.cta', { count })}
          disabled={blocked || busy}
          hint={gate.blocked ? t('image.go.hintBlocked') : busy ? t('image.go.hintBusy') : ''}
          savedAt={createSavedAt}
        />
      </div>
      {start.isError && (
        <Notice tone="danger" alert>
          {errorMessage(start.error, t('image.run.startFailed'))}
        </Notice>
      )}
    </>
  )
}

/** The block shown instead of a section the model cannot use, with a shortcut to a model that can. */
function Locked({
  text,
  target,
  onSwitch,
}: {
  text: string
  target: { id: string } | undefined
  onSwitch: (id: string) => void
}) {
  const { t } = useTranslation()
  const modelText = useModelText()
  return (
    <div className={s.locked}>
      <Icon name="lock" />
      <span>{text}</span>
      {target && (
        <Button
          size="sm"
          onClick={() => {
            onSwitch(target.id)
          }}
        >
          {t('image.switchTo', { name: modelText(target.id).name })}
        </Button>
      )}
    </div>
  )
}
