import { useQueryClient } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { EmptyState } from '../../ui/EmptyState'
import { Checkbox, SelectField, TextField } from '../../ui/Fields'
import { formatDateTime } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import { useToast } from '../../ui/Toast'
import { audioKeys, useDeleteTranscription, useTranscriptions, useUploadTranscription } from './audioApi'
import { ConfirmDialog, type Confirm } from './ConfirmDialog'
import { Recorder } from './Recorder'
import { TaskProgress } from './TaskProgress'
import { formatClock, STATUS_TONES } from './util'
import s from './Audio.module.css'

interface Job {
  transcriptionId: string
  taskId: string
}

function UploadCard({ onStarted }: { onStarted: (job: Job) => void }) {
  const { t } = useTranslation()
  const upload = useUploadTranscription()
  const [file, setFile] = useState<File | null>(null)
  const [language, setLanguage] = useState('')
  const [splitChannels, setSplitChannels] = useState(false)
  const [diarize, setDiarize] = useState(true)
  const [numSpeakers, setNumSpeakers] = useState('')
  const [minSpeakers, setMinSpeakers] = useState('')
  const [maxSpeakers, setMaxSpeakers] = useState('')
  const bounded = minSpeakers !== '' || maxSpeakers !== ''

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!file) return
    upload.mutate({ file, fileName: file.name, language, diarize, splitChannels, numSpeakers, minSpeakers, maxSpeakers }, { onSuccess: onStarted })
  }

  return (
    <Card title={t('audio.upload.title')}>
      <form className={s.form} onSubmit={submit}>
        {upload.isError && (
          <Notice tone="danger" alert>
            {errorMessage(upload.error, t('audio.upload.failed'))}
          </Notice>
        )}
        <TextField
          label={t('audio.upload.file')}
          hint={t('audio.upload.fileHint')}
          type="file"
          accept="audio/*,video/*"
          onChange={(e) => {
            setFile(e.target.files?.[0] ?? null)
          }}
        />
        <div className={s.recorder}>
          <Recorder onRecorded={setFile} disabled={upload.isPending} />
          {file && <span role="status">{t('audio.upload.selected', { name: file.name })}</span>}
        </div>
        <div className={s.formRow}>
          <SelectField
            label={t('audio.upload.language')}
            value={language}
            onChange={(e) => {
              setLanguage(e.target.value)
            }}
          >
            <option value="">{t('audio.upload.languageAuto')}</option>
            <option value="fr">{t('audio.languages.fr')}</option>
            <option value="en">{t('audio.languages.en')}</option>
          </SelectField>
          <TextField
            label={t('audio.upload.minSpeakers')}
            hint={t('audio.upload.speakersHint')}
            type="number"
            min={1}
            max={20}
            disabled={!diarize || numSpeakers !== ''}
            value={minSpeakers}
            onChange={(e) => {
              setMinSpeakers(e.target.value)
            }}
          />
          <TextField
            label={t('audio.upload.maxSpeakers')}
            type="number"
            min={1}
            max={20}
            disabled={!diarize || numSpeakers !== ''}
            value={maxSpeakers}
            onChange={(e) => {
              setMaxSpeakers(e.target.value)
            }}
          />
          <TextField
            label={t('audio.upload.numSpeakers')}
            hint={t('audio.upload.numSpeakersHint')}
            type="number"
            min={1}
            max={20}
            disabled={!diarize || bounded}
            value={numSpeakers}
            onChange={(e) => {
              setNumSpeakers(e.target.value)
            }}
          />
        </div>
        <Checkbox label={t('audio.upload.splitChannels')} checked={splitChannels} onChange={(e) => setSplitChannels(e.target.checked)} />
        <Checkbox
          label={t('audio.upload.diarize')}
          description={t('audio.upload.diarizeHelp')}
          checked={diarize}
          onChange={(e) => {
            setDiarize(e.target.checked)
          }}
        />
        <div>
          <Button variant="primary" type="submit" icon="audio" loading={upload.isPending} disabled={!file}>
            {t('audio.upload.submit')}
          </Button>
        </div>
      </form>
    </Card>
  )
}

export function TranscriptionsPage() {
  const { t, i18n } = useTranslation()
  const qc = useQueryClient()
  const toast = useToast()
  const list = useTranscriptions()
  const del = useDeleteTranscription()
  const [job, setJob] = useState<Job | null>(null)
  const [confirm, setConfirm] = useState<Confirm | null>(null)

  return (
    <>
      <p className={s.muted}>{t('audio.list.intro')}</p>
      <UploadCard onStarted={setJob} />

      {job && (
        <Card
          title={t('audio.progress.title')}
          actions={
            <Link to={`/audio/transcriptions/${job.transcriptionId}`}>{t('audio.progress.open')}</Link>
          }
        >
          <TaskProgress
            taskId={job.taskId}
            label={t('audio.progress.label')}
            onDone={() => {
              void qc.invalidateQueries({ queryKey: audioKeys.transcriptions })
            }}
          />
        </Card>
      )}

      <Card title={t('audio.list.title')} flush>
        {list.isPending ? (
          <SkeletonRows label={t('common.loading')} />
        ) : list.isError ? (
          <div style={{ padding: 'var(--space-4)' }}>
            <Notice tone="danger" alert>
              {errorMessage(list.error, t('common.brainUnreachableHelp'))}
            </Notice>
          </div>
        ) : list.data.length === 0 ? (
          <EmptyState icon="audio" title={t('audio.list.empty')}>
            {t('audio.list.emptyHelp')}
          </EmptyState>
        ) : (
          <Table label={t('audio.list.title')}>
            <thead>
              <tr>
                <th scope="col">{t('audio.list.name')}</th>
                <th scope="col">{t('audio.list.status')}</th>
                <th scope="col">{t('audio.list.language')}</th>
                <th scope="col">{t('audio.list.duration')}</th>
                <th scope="col">{t('audio.list.speakers')}</th>
                <th scope="col">{t('audio.list.date')}</th>
                <th scope="col">
                  <span className="sr-only">{t('common.actions')}</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {list.data.map((x) => (
                <tr key={x.id}>
                  <th scope="row">
                    <Link to={`/audio/transcriptions/${x.id}`}>{x.title}</Link>
                  </th>
                  <td>
                    <Badge tone={STATUS_TONES[x.status]}>{t(`audio.status.${x.status}`)}</Badge>
                  </td>
                  <td>{x.language ?? '—'}</td>
                  <td>{x.durationSeconds === null ? '—' : formatClock(x.durationSeconds)}</td>
                  <td>{x.speakerCount}</td>
                  <td>{formatDateTime(x.createdAt, i18n.language)}</td>
                  <td>
                    <div className={s.rowActions}>
                      <Button
                        size="sm"
                        variant="danger"
                        icon="trash"
                        aria-label={t('audio.list.deleteAria', { name: x.title })}
                        onClick={() => {
                          setConfirm({
                            title: t('audio.list.deleteTitle', { name: x.title }),
                            body: t('audio.list.deleteHelp'),
                            label: t('common.delete'),
                            run: async () => {
                              await del.mutateAsync(x.id)
                              toast.show(t('audio.list.deleted'), 'ok')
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
