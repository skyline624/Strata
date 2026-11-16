import { useTranslation } from 'react-i18next'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { TextField } from '../../ui/Fields'
import { Advanced, OptionCards, RangeField, Section } from '../media/kit'
import s from '../media/Studio.module.css'
import { cfgFor, COT_IDS, estimateSeconds, humanSeconds, presetOf, PRESET_IDS, PRESETS, randomSeed, type PresetId, type SongDraft } from './lyrics'
import { LIMITS, type Cot } from './songs-api'
import c from './Songs.module.css'

interface Props {
  draft: SongDraft
  /** Length of the song the lyrics describe, in seconds (0 when nothing is sung yet). */
  songSecs: number
  patch: (p: Partial<SongDraft>) => void
}

/** "Qualité et vitesse": three presets, and the advanced settings (planning, steps, cfg, seed). */
export function SongSettings({ draft: d, songSecs, patch }: Props) {
  const { t, i18n } = useTranslation()
  const preset = presetOf(d)
  const nf = new Intl.NumberFormat(i18n.language, { maximumFractionDigits: 2 })
  const est = (o: { steps: number; cot: Cot }, secs: number) => humanSeconds(estimateSeconds(secs, { ...o, cfg: d.cfg, abcOn: d.abcOn }))

  const pick = (id: PresetId) => {
    patch({ steps: PRESETS[id].steps, cot: PRESETS[id].cot, cfgAuto: true, cfg: cfgFor(d.abcOn) })
  }

  return (
    <>
      <Section title={t('music.song.quality.title')} sub={t('music.song.quality.sub')}>
        <OptionCards
          name="song-preset"
          label={t('music.song.quality.aria')}
          value={preset ?? ''}
          options={PRESET_IDS.map((id) => ({
            value: id,
            title: t(`music.song.preset.${id}.name`),
            icon: PRESETS[id].icon,
            description: t(`music.song.preset.${id}.desc`),
            meta: (
              <>
                <Badge>{t('music.song.steps', { count: PRESETS[id].steps })}</Badge>
                <Badge>{t('music.song.planning', { name: t(`music.song.cot.${PRESETS[id].cot}.name`).toLowerCase() })}</Badge>
              </>
            ),
            estimate: `${t('music.song.perMinute', { time: est(PRESETS[id], 60) })}${songSecs ? ` · ${t('music.song.thisSong', { time: est(PRESETS[id], songSecs) })}` : ''}`,
          }))}
          onChange={pick}
        />
        {!preset && <p className={s.hint}>{t('music.song.quality.custom')}</p>}
      </Section>
      <Advanced
        title={t('music.song.adv.title')}
        summary={t('music.song.adv.summary', {
          preset: preset ? t(`music.song.preset.${preset}.name`) : t('music.song.custom'),
          cot: t(`music.song.cot.${d.cot}.name`).toLowerCase(),
          steps: d.steps,
          cfg: nf.format(d.cfg),
          seed: d.seed,
        })}
      >
        <div className={c.advgrid}>
          <fieldset className={c.cot}>
            <legend className={s.lbl}>{t('music.song.cot.title')}</legend>
            <OptionCards
              name="song-cot"
              label={t('music.song.cot.title')}
              value={d.cot}
              options={COT_IDS.map((id) => ({ value: id, title: t(`music.song.cot.${id}.name`), description: t(`music.song.cot.${id}.desc`) }))}
              onChange={(cot) => {
                patch({ cot })
              }}
            />
          </fieldset>
          <div className={c.advTwo}>
            <RangeField
              label={t('music.song.adv.steps')}
              hint={t('music.song.adv.stepsHint', { min: LIMITS.stepsMin, max: LIMITS.stepsMax })}
              min={LIMITS.stepsMin}
              max={LIMITS.stepsMax}
              step={1}
              value={d.steps}
              display={String(d.steps)}
              onChange={(steps) => {
                patch({ steps })
              }}
            />
            <RangeField
              label={t('music.song.adv.cfg')}
              hint={(d.cfg === 1 ? t('music.song.adv.cfgFast') : t('music.song.adv.cfgSlow')) + (d.cfgAuto ? ` ${t('music.song.adv.cfgAuto')}` : '')}
              min={LIMITS.cfgMin}
              max={LIMITS.cfgMax}
              step={0.01}
              value={d.cfg}
              display={nf.format(d.cfg)}
              onChange={(cfg) => {
                patch({ cfg: Math.round(cfg * 100) / 100, cfgAuto: false })
              }}
            />
          </div>
          <div className={`${s.seedrow} ${c.seedBox}`}>
            <TextField
              label={t('music.song.adv.seed')}
              hint={t('music.song.adv.seedHint')}
              type="number"
              min={0}
              step={1}
              inputMode="numeric"
              value={d.seed}
              onChange={(e) => {
                patch({ seed: Math.max(0, Math.floor(Number(e.target.value) || 0)) })
              }}
            />
            <Button
              icon="dice"
              aria-label={t('music.song.adv.dice')}
              title={t('music.song.adv.dice')}
              onClick={() => {
                patch({ seed: randomSeed() })
              }}
            />
          </div>
        </div>
      </Advanced>
    </>
  )
}
