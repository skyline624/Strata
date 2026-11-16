import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useCreateAdmin, useMe } from '../../api/queries'
import { Notice } from '../../ui/Notice'
import { TextField } from '../../ui/Fields'
import { StepNav } from './StepNav'
import s from './Setup.module.css'

const MIN_PASSWORD = 8

export function StepAdmin({ onNext }: { onNext: () => void }) {
  const { t } = useTranslation()
  const me = useMe().data
  const create = useCreateAdmin()
  const [userName, setUserName] = useState('')
  const [password, setPassword] = useState('')
  const [confirm, setConfirm] = useState('')
  const [touched, setTouched] = useState(false)

  if (me) {
    return (
      <div className={s.stack}>
        <Notice tone="ok" title={t('setup.admin.created')}>
          {t('setup.admin.createdHelp', { name: me.userName })}
        </Notice>
        <StepNav onNext={onNext} />
      </div>
    )
  }

  const nameError = touched && userName.trim().length < 3 ? t('setup.admin.errName') : undefined
  const pwdError = touched && password.length < MIN_PASSWORD ? t('setup.admin.errPassword', { min: MIN_PASSWORD }) : undefined
  const confirmError = touched && confirm !== password ? t('setup.admin.errConfirm') : undefined

  const submit = (e: FormEvent) => {
    e.preventDefault()
    setTouched(true)
    if (userName.trim().length < 3 || password.length < MIN_PASSWORD || confirm !== password) return
    create.mutate({ userName: userName.trim(), password }, { onSuccess: onNext })
  }

  return (
    <form className={s.stack} onSubmit={submit} noValidate>
      <p>{t('setup.admin.intro')}</p>
      {create.isError && (
        <Notice tone="danger" alert>
          {errorMessage(create.error, t('common.brainUnreachable'))}
        </Notice>
      )}
      <div className={s.fields}>
        <TextField
          label={t('auth.userName')}
          autoComplete="username"
          autoFocus
          value={userName}
          error={nameError}
          onChange={(e) => {
            setUserName(e.target.value)
          }}
        />
        <TextField
          label={t('auth.password')}
          type="password"
          autoComplete="new-password"
          hint={t('setup.admin.passwordHint', { min: MIN_PASSWORD })}
          value={password}
          error={pwdError}
          onChange={(e) => {
            setPassword(e.target.value)
          }}
        />
        <TextField
          label={t('setup.admin.confirm')}
          type="password"
          autoComplete="new-password"
          value={confirm}
          error={confirmError}
          onChange={(e) => {
            setConfirm(e.target.value)
          }}
        />
      </div>
      <StepNav submit nextLabel={t('setup.admin.submit')} nextLoading={create.isPending} />
    </form>
  )
}
