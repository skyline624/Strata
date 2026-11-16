import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { EmptyState } from '../../ui/EmptyState'
import { Checkbox, SelectField, TextField } from '../../ui/Fields'
import { formatDateTime } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import { useToast } from '../../ui/Toast'
import { useCreateVoice, useDeleteVoice, useVoices, voiceAudioUrl } from './audioApi'
import { ConfirmDialog, type Confirm } from './ConfirmDialog'
import { Player } from './Player'
import { Recorder } from './Recorder'
import { formatClock } from './util'
import s from './Audio.module.css'

function UploadVoiceCard() {
  const { t } = useTranslation()
  const toast = useToast()
  const create = useCreateVoice()
  const [name, setName] = useState('')
  const [text, setText] = useState('')
  const [language, setLanguage] = useState('fr')
  const [file, setFile] = useState<File | null>(null)
  const [consent, setConsent] = useState(false)
  const [inputKey, setInputKey] = useState(0)

  const ready = name.trim() !== '' && text.trim() !== '' && file !== null && consent

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!ready) return
    create.mutate(
      { name: name.trim(), text: text.trim(), language, file, fileName: file.name },
      {
        onSuccess: () => {
          toast.show(t('audio.voices.added'), 'ok')
          setName('')
          setText('')
          setFile(null)
          setConsent(false)
          setInputKey((k) => k + 1)
        },
      },
    )
  }

  return (
    <Card title={t('audio.voices.addTitle')}>
      <form className={s.form} onSubmit={submit}>
        {create.isError && (
          <Notice tone="danger" alert>
            {errorMessage(create.error, t('common.saveFailed'))}
          </Notice>
        )}
        <div className={s.formRow}>
          <TextField
            label={t('audio.voices.name')}
            required
            value={name}
            onChange={(e) => {
              setName(e.target.value)
            }}
          />
          <SelectField
            label={t('audio.voices.language')}
            value={language}
            onChange={(e) => {
              setLanguage(e.target.value)
            }}
          >
            <option value="fr">{t('audio.languages.fr')}</option>
            <option value="en">{t('audio.languages.en')}</option>
          </SelectField>
        </div>
        <div className={s.fieldBlock}>
          <label htmlFor="voice-text">{t('audio.voices.text')}</label>
          <textarea
            id="voice-text"
            className={s.speechText}
            required
            aria-describedby="voice-text-hint"
            value={text}
            onChange={(e) => {
              setText(e.target.value)
            }}
          />
          <p id="voice-text-hint" className={s.muted}>
            {t('audio.voices.textHint')}
          </p>
        </div>
        <TextField
          key={inputKey}
          label={t('audio.voices.file')}
          hint={t('audio.voices.fileHint')}
          type="file"
          accept="audio/*"
          onChange={(e) => {
            setFile(e.target.files?.[0] ?? null)
          }}
        />
        <div className={s.recorder}>
          <Recorder onRecorded={setFile} disabled={create.isPending} />
          {file && <span role="status">{t('audio.upload.selected', { name: file.name })}</span>}
        </div>
        <Checkbox
          label={t('audio.voices.consent')}
          description={t('audio.voices.consentHelp')}
          checked={consent}
          onChange={(e) => {
            setConsent(e.target.checked)
          }}
        />
        <div>
          <Button variant="primary" type="submit" icon="plus" loading={create.isPending} disabled={!ready}>
            {t('audio.voices.add')}
          </Button>
        </div>
      </form>
    </Card>
  )
}

export function VoicesPage() {
  const { t, i18n } = useTranslation()
  const voices = useVoices()
  const del = useDeleteVoice()
  const toast = useToast()
  const [confirm, setConfirm] = useState<Confirm | null>(null)

  return (
    <>
      <p className={s.muted}>{t('audio.voices.intro')}</p>
      <UploadVoiceCard />

      <Card title={t('audio.voices.title')} flush>
        {voices.isPending ? (
          <SkeletonRows label={t('common.loading')} />
        ) : voices.isError ? (
          <div style={{ padding: 'var(--space-4)' }}>
            <Notice tone="danger" alert>
              {errorMessage(voices.error, t('common.brainUnreachableHelp'))}
            </Notice>
          </div>
        ) : voices.data.length === 0 ? (
          <EmptyState icon="audio" title={t('audio.voices.empty')}>
            {t('audio.voices.emptyHelp')}
          </EmptyState>
        ) : (
          <Table label={t('audio.voices.title')}>
            <thead>
              <tr>
                <th scope="col">{t('audio.voices.name')}</th>
                <th scope="col">{t('audio.voices.language')}</th>
                <th scope="col">{t('audio.voices.duration')}</th>
                <th scope="col">{t('audio.voices.listen')}</th>
                <th scope="col">{t('audio.voices.consentedOn')}</th>
                <th scope="col">
                  <span className="sr-only">{t('common.actions')}</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {voices.data.map((v) => (
                <tr key={v.id}>
                  <th scope="row">{v.name}</th>
                  <td>{v.language}</td>
                  <td>{formatClock(v.durationSeconds)}</td>
                  <td>
                    <Player
                      preload="none"
                      src={voiceAudioUrl(v.id)}
                      aria-label={t('audio.voices.listenAria', { name: v.name })}
                    />
                  </td>
                  <td>{formatDateTime(v.consentAt, i18n.language)}</td>
                  <td>
                    <div className={s.rowActions}>
                      <Button
                        size="sm"
                        variant="danger"
                        icon="trash"
                        aria-label={t('audio.voices.deleteAria', { name: v.name })}
                        onClick={() => {
                          setConfirm({
                            title: t('audio.voices.deleteTitle', { name: v.name }),
                            body: t('audio.voices.deleteHelp'),
                            label: t('common.delete'),
                            run: async () => {
                              await del.mutateAsync(v.id)
                              toast.show(t('audio.voices.deleted'), 'ok')
                            },
                          })
                        }}
                      >
                        {t('common.delete')}
                      </Button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>

      <ConfirmDialog
        target={confirm}
        onClose={() => {
          setConfirm(null)
        }}
      />
    </>
  )
}
