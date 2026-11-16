import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Navigate, useLocation, useNavigate } from 'react-router'
import { ApiError } from '../api/client'
import { useLogin, useMe, useSetupState } from '../api/queries'
import { AuthLayout } from '../app/AuthLayout'
import { Button } from '../ui/Button'
import { TextField } from '../ui/Fields'
import { Notice } from '../ui/Notice'
import s from './LoginPage.module.css'

export function LoginPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const location = useLocation()
  const setup = useSetupState()
  const me = useMe()
  const login = useLogin()
  const [userName, setUserName] = useState('')
  const [password, setPassword] = useState('')

  if (setup.data?.needsAdmin) return <Navigate to="/setup" replace />
  if (me.data) return <Navigate to="/" replace />

  const from = (location.state as { from?: string } | null)?.from ?? '/'

  const submit = (e: FormEvent) => {
    e.preventDefault()
    login.mutate(
      { userName: userName.trim(), password },
      {
        onSuccess: () => {
          void navigate(from, { replace: true })
        },
      },
    )
  }

  const error = login.error
  const message =
    error instanceof ApiError && (error.status === 401 || error.status === 400)
      ? t('auth.badCredentials')
      : error
        ? t('common.brainUnreachable')
        : null

  return (
    <AuthLayout>
      <form className={s.form} onSubmit={submit}>
        <div>
          <h1>{t('auth.loginTitle')}</h1>
          <p className={s.sub}>{t('auth.loginIntro')}</p>
        </div>
        {message && (
          <Notice tone="danger" alert>
            {message}
          </Notice>
        )}
        <TextField
          label={t('auth.userName')}
          autoComplete="username"
          autoFocus
          required
          value={userName}
          onChange={(e) => {
            setUserName(e.target.value)
          }}
        />
        <TextField
          label={t('auth.password')}
          type="password"
          autoComplete="current-password"
          required
          value={password}
          onChange={(e) => {
            setPassword(e.target.value)
          }}
        />
        <Button type="submit" variant="primary" loading={login.isPending}>
          {t('auth.login')}
        </Button>
      </form>
    </AuthLayout>
  )
}
