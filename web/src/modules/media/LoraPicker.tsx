import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import { Icon } from '../../ui/Icon'
import type { Lora } from './api'
import { Chip } from './kit'
import s from './Studio.module.css'

interface Props {
  loras: Lora[]
  /** loraId -> weight, for the active ones. */
  value: Record<string, number>
  onChange: (value: Record<string, number>) => void
  /** Text shown when none is active. */
  noneHint: string
}

const nf = (locale: string, v: number) => new Intl.NumberFormat(locale, { maximumFractionDigits: 2 }).format(v)

/** Toggle chips, then one strength slider per active LoRA. */
export function LoraPicker({ loras, value, onChange, noneHint }: Props) {
  const { t, i18n } = useTranslation()
  const labelId = useId()
  const active = loras.filter((l) => l.id in value)

  const toggle = (l: Lora) => {
    if (l.id in value) {
      const { [l.id]: _removed, ...rest } = value
      onChange(rest)
    } else onChange({ ...value, [l.id]: l.card?.recommendedWeight ?? 1 })
  }
  const label = (l: Lora) => (l.card?.step ? `${l.name} · ${t('studio.lora.step', { step: l.card.step })}` : l.name)

  return (
    <div className={s.loraBox}>
      <div>
        <p className={s.lbl} id={labelId} style={{ marginBottom: 'var(--space-2)' }}>
          {t('studio.lora.label')} <span className={s.hint}>· {t('studio.lora.click')}</span>
        </p>
        <div className={s.chips} role="group" aria-labelledby={labelId}>
          {loras.map((l) => (
            <Chip
              key={l.id}
              pressed={l.id in value}
              onClick={() => {
                toggle(l)
              }}
            >
              {l.name}
              {l.card?.step && <small>{t('studio.lora.step', { step: l.card.step })}</small>}
            </Chip>
          ))}
        </div>
      </div>
      {active.length > 0 ? (
        <div className={s.loraRows}>
          {active.map((l) => (
            <div key={l.id} className={s.loraRow}>
              <div style={{ minWidth: 0 }}>
                <b>{label(l)}</b>
                <div className={s.loraRec}>
                  {l.card?.note ? `${l.card.note}. ` : ''}
                  {t('studio.lora.recommended', { value: nf(i18n.language, l.card?.recommendedWeight ?? 1) })}
                </div>
              </div>
              <input
                type="range"
                className={s.range}
                min={0}
                max={2}
                step={0.1}
                value={value[l.id] ?? 1}
                aria-label={t('studio.lora.strength', { name: label(l) })}
                onChange={(e) => {
                  onChange({ ...value, [l.id]: Number(e.target.value) })
                }}
              />
              <span className={s.loraVal}>{nf(i18n.language, value[l.id] ?? 1)}</span>
              <button
                type="button"
                className={s.iconbtn}
                aria-label={t('studio.lora.remove', { name: label(l) })}
                onClick={() => {
                  toggle(l)
                }}
              >
                <Icon name="x" size={16} />
              </button>
            </div>
          ))}
        </div>
      ) : (
        <p className={s.hint}>{noneHint}</p>
      )}
    </div>
  )
}
