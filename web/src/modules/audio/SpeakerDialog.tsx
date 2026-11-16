import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Dialog } from '../../ui/Dialog'
import { Checkbox, SelectField, TextField } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import { useToast } from '../../ui/Toast'
import { useAssignSpeaker, usePersons } from './audioApi'
import type { AssignSpeakerRequest, Speaker } from './types'
import s from './Audio.module.css'

const NEW = '__new__'

function SpeakerForm({ transcriptionId, speaker, onClose }: { transcriptionId: string; speaker: Speaker; onClose: () => void }) {
  const { t } = useTranslation()
  const toast = useToast()
  const persons = usePersons()
  const assign = useAssignSpeaker(transcriptionId)
  const [choice, setChoice] = useState(speaker.personId ?? NEW)
  const [name, setName] = useState('')
  const [consent, setConsent] = useState(false)
  const [learn, setLearn] = useState(false)

  const creating = choice === NEW
  const addPrint = learn && consent && speaker.canLearn

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (creating && !name.trim()) return
    const body: AssignSpeakerRequest = { addPrint, consent }
    if (creating) body.name = name.trim()
    else if (choice) body.personId = choice
    assign.mutate(
      { label: speaker.label, body },
      {
        onSuccess: () => {
          toast.show(t('audio.assign.done'), 'ok')
          onClose()
        },
      },
    )
  }

  return (
    <Dialog
      open
      onClose={onClose}
      title={t('audio.assign.title', { speaker: speaker.label })}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button
            variant="primary"
            type="submit"
            form="assign-speaker-form"
            loading={assign.isPending}
            disabled={creating && !name.trim()}
          >
            {t('audio.assign.submit')}
          </Button>
        </>
      }
    >
      <form id="assign-speaker-form" className={s.form} onSubmit={submit}>
        {assign.isError && (
          <Notice tone="danger" alert>
            {errorMessage(assign.error, t('common.saveFailed'))}
          </Notice>
        )}
        <SelectField
          label={t('audio.assign.person')}
          value={choice}
          onChange={(e) => {
            setChoice(e.target.value)
          }}
        >
          <option value="">{t('audio.assign.unlink')}</option>
          {persons.data?.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
          <option value={NEW}>{t('audio.assign.newPerson')}</option>
        </SelectField>
        {creating && (
          <TextField
            label={t('audio.assign.newName')}
            required
            autoFocus
            value={name}
            onChange={(e) => {
              setName(e.target.value)
            }}
          />
        )}
        <Checkbox
          label={t('audio.assign.consent')}
          description={t('audio.assign.consentHelp')}
          checked={consent}
          onChange={(e) => {
            setConsent(e.target.checked)
          }}
        />
        <Checkbox
          label={t('audio.assign.learn')}
          description={speaker.canLearn ? t('audio.assign.learnHelp') : t('audio.assign.cannotLearn')}
          disabled={!speaker.canLearn || !consent}
          checked={learn && consent}
          onChange={(e) => {
            setLearn(e.target.checked)
          }}
        />
      </form>
    </Dialog>
  )
}

/** Assign a diarization label to a known person, a new one, or nobody. Mounted per open so the form starts fresh. */
export function SpeakerDialog({
  transcriptionId,
  speaker,
  onClose,
}: {
  transcriptionId: string
  speaker: Speaker | null
  onClose: () => void
}) {
  if (!speaker) return null
  return <SpeakerForm key={speaker.label} transcriptionId={transcriptionId} speaker={speaker} onClose={onClose} />
}
