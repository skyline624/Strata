import { useEffect, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { SelectField, TextField } from '../../ui/Fields'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { useBuiltinVoices, useSpeech, useSpeechModels, useVoices } from './audioApi'
import { Player } from './Player'
import type { SpeechRequest } from './types'
import s from './Audio.module.css'

const REF = 'ref:'
const MODEL_KEY = 'sia.audio.speechModel'

function stored(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}

function remember(key: string, value: string): void {
  try {
    localStorage.setItem(key, value)
  } catch {
    /* private mode: the choice just does not last */
  }
}

export function SpeechPage() {
  const { t } = useTranslation()
  const models = useSpeechModels()
  const [modelId, setModelId] = useState(() => stored(MODEL_KEY))
  const available = models.data ?? []
  // The remembered model if it is still on offer, else the first one (the default). No model list: the server's default model.
  const model = available.find((m) => m.id === modelId) ?? available[0]
  const hasBuiltin = model?.builtinVoices ?? true
  const builtin = useBuiltinVoices(hasBuiltin)
  const refs = useVoices()
  const speech = useSpeech()
  const [text, setText] = useState('')
  const [voice, setVoice] = useState('')
  const [description, setDescription] = useState('')
  const [speed, setSpeed] = useState('1')
  const [audioUrl, setAudioUrl] = useState<string | null>(null)

  const presets = hasBuiltin ? (builtin.data ?? []).filter((item) => !item.cloning) : []
  const references = refs.data ?? []
  // Without built-in voices (Drama 3) the model's own id stands for its default voice.
  const options = [
    ...(model && !hasBuiltin ? [model.id] : presets.map((b) => b.id)),
    ...references.map((r) => `${REF}${r.id}`),
  ]
  const chosen = options.includes(voice) ? voice : (options[0] ?? '')

  // Free the previous result when a new one replaces it or the page goes away.
  useEffect(
    () => () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    },
    [audioUrl],
  )

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!text.trim() || !chosen) return
    const req: SpeechRequest = { model: model?.id ?? '', input: text.trim(), voice: chosen, response_format: 'wav' }
    if (chosen === 'qwen3-voice-design') {
      if (!description.trim()) return
      req.instructions = description.trim()
    }
    const speedValue = Number(speed)
    if (model?.speed !== false && speedValue > 0) req.speed = speedValue
    if (chosen.startsWith(REF)) {
      const ref = references.find((r) => `${REF}${r.id}` === chosen)
      if (ref) req.language = ref.language
    } else {
      const b = presets.find((x) => x.id === chosen)
      if (b) req.language = b.language
    }
    speech.mutate(req, {
      onSuccess: (blob) => {
        setAudioUrl(URL.createObjectURL(blob))
      },
    })
  }

  return (
    <Card title={t('audio.speech.title')}>
      <form className={s.form} onSubmit={submit}>
        <p className={s.muted}>{t('audio.speech.intro')}</p>
        {speech.isError && (
          <Notice tone="danger" alert>
            {errorMessage(speech.error, t('audio.speech.failed'))}
          </Notice>
        )}
        <div className={s.fieldBlock}>
          <label htmlFor="speech-text">{t('audio.speech.text')}</label>
          <textarea
            id="speech-text"
            className={s.speechText}
            required
            value={text}
            onChange={(e) => {
              setText(e.target.value)
            }}
          />
        </div>
        <div className={s.formRow}>
          {model && (
            <SelectField
              label={t('audio.speech.model')}
              hint={t('audio.speech.modelHint')}
              value={model.id}
              onChange={(e) => {
                setModelId(e.target.value)
                remember(MODEL_KEY, e.target.value)
              }}
            >
              {available.map((m) => (
                <option key={m.id} value={m.id}>
                  {t(`audio.speech.modelNames.${m.id}`, { defaultValue: m.id })}
                </option>
              ))}
            </SelectField>
          )}
          <SelectField
            label={t('audio.speech.voice')}
            value={chosen}
            onChange={(e) => {
              setVoice(e.target.value)
            }}
          >
            {model && !hasBuiltin ? (
              <option value={model.id}>{t('audio.speech.defaultVoice')}</option>
            ) : (
              <optgroup label={t('audio.speech.builtinVoices')}>
                {presets.map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.id} ({b.language})
                  </option>
                ))}
              </optgroup>
            )}
            {references.length > 0 && (
              <optgroup label={t('audio.speech.referenceVoices')}>
                {references.map((r) => (
                  <option key={r.id} value={`${REF}${r.id}`}>
                    {r.name} ({r.language})
                  </option>
                ))}
              </optgroup>
            )}
          </SelectField>
          {chosen === 'qwen3-voice-design' && (
            <TextField label={t('audio.speech.voiceDescription')} value={description} required maxLength={2000}
              onChange={(e) => setDescription(e.target.value)} />
          )}
          {model?.speed !== false && (
            <TextField
              label={t('audio.speech.speed')}
              type="number"
              min={0.5}
              max={2}
              step={0.1}
              value={speed}
              onChange={(e) => {
                setSpeed(e.target.value)
              }}
            />
          )}
        </div>
        <div>
          <Button variant="primary" type="submit" icon="play" loading={speech.isPending} disabled={!text.trim() || !chosen}>
            {t('audio.speech.generate')}
          </Button>
        </div>
        {audioUrl && (
          <div className={s.progress}>
            <Player src={audioUrl} aria-label={t('audio.speech.result')} />
            <div className={s.exports}>
              <a className={s.exportLink} href={audioUrl} download="speech.wav">
                <Icon name="download" size={16} />
                {t('audio.speech.download')}
              </a>
            </div>
          </div>
        )}
      </form>
    </Card>
  )
}
