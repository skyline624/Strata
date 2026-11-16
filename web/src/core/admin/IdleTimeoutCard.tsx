import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useSchedulerSettings, useSetSchedulerSettings } from '../../api/queries'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { TextField } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import { useToast } from '../../ui/Toast'
import s from './Admin.module.css'

/** How long an engine may sit without a request before the brain unloads it (0 = never). The API counts in seconds. */
export function IdleTimeoutCard() {
  const { t } = useTranslation()
  const settings = useSchedulerSettings()
  const save = useSetSchedulerSettings()
  const toast = useToast()
  const [draft, setDraft] = useState<string | null>(null)

  const current = settings.data ? String(settings.data.idleTimeoutSeconds / 60) : ''
  const value = draft ?? current
  const minutes = Number(value)
  const valid = value.trim() !== '' && Number.isFinite(minutes) && minutes >= 0
  const dirty = draft !== null && draft !== current

  const submit = (e: FormEvent) => {
    e.preventDefault()
    save.mutate(
      { idleTimeoutSeconds: Math.round(minutes * 60) },
      {
        onSuccess: () => {
          setDraft(null)
          toast.show(t('common.saved'), 'ok')
        },
        onError: (err) => {
          toast.show(errorMessage(err, t('common.saveFailed')), 'danger')
        },
      },
    )
  }

  return (
    <Card title={t('profiles.idleTitle')}>
      {settings.isError ? (
        <Notice tone="danger" alert>
          {errorMessage(settings.error, t('common.brainUnreachableHelp'))}
        </Notice>
      ) : (
        <form className={s.form} onSubmit={submit}>
          <p className={s.muted}>{t('profiles.idleIntro')}</p>
          <TextField
            label={t('profiles.idleMinutes')}
            hint={t('profiles.idleHint')}
            type="number"
            inputMode="decimal"
            min={0}
            step="any"
            disabled={settings.isPending}
            value={value}
            onChange={(e) => {
              setDraft(e.target.value)
            }}
          />
          <div className={s.rowActions}>
            <Button variant="primary" type="submit" loading={save.isPending} disabled={!dirty || !valid}>
              {t('common.save')}
            </Button>
          </div>
        </form>
      )}
    </Card>
  )
}
