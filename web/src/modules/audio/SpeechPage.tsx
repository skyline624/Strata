import { useEffect, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { SelectField, TextField } from '../../ui/Fields'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { useBuiltinVoices, useSpeech, useVoices } from './audioApi'
import { Player } from './Player'
import type { SpeechRequest } from './types'
import s from './Audio.module.css'

const REF = 'ref:'

export function SpeechPage() {
  const { t } = useTranslation()
  const builtin = useBuiltinVoices()
  const refs = useVoices()
  const speech = useSpeech()
  const [text, setText] = useState('')
  const [voice, setVoice] = useState('')
  const [description, setDescription] = useState('')
  const [speed, setSpeed] = useState('1')
  const [audioUrl, setAudioUrl] = useState<string | null>(null)

  const builtins = builtin.data ?? []
  const presets = builtins.filter((item) => !item.cloning)
  const references = refs.data ?? []
  const chosen = voice || presets[0]?.id || (references[0] ? `${REF}${references[0].id}` : '')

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
    const req: SpeechRequest = { model: '', input: text.trim(), voice: chosen, response_format: 'wav' }
    if (chosen === 'qwen3-voice-design') {
      if (!description.trim()) return
      req.instructions = description.trim()
    }
    const speedValue = Number(speed)
    if (speedValue > 0) req.speed = speedValue
    if (chosen.startsWith(REF)) {
      // A reference voice needs a model that clones; fall back to the first model on offer.
      const ref = references.find((r) => `${REF}${r.id}` === chosen)
      req.model = (builtins.find((b) => b.cloning) ?? builtins[0])?.model ?? ''
      if (ref) req.language = ref.language
    } else {
      const b = builtins.find((x) => x.id === chosen)
      req.model = b?.model ?? ''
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
          <SelectField
            label={t('audio.speech.voice')}
            value={chosen}
            onChange={(e) => {
              setVoice(e.target.value)
            }}
          >
            <optgroup label={t('audio.speech.builtinVoices')}>
              {presets.map((b) => (
                <option key={b.id} value={b.id}>
                  {b.id} ({b.language})
                </option>
              ))}
            </optgroup>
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
