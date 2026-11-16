import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useAccounts, useCreateAccount, useDisableAccount, useMe } from '../../api/queries'
import type { Role } from '../../api/types'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { Dialog } from '../../ui/Dialog'
import { SelectField, TextField } from '../../ui/Fields'
import { formatDateTime } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import { useToast } from '../../ui/Toast'
import s from './Admin.module.css'

function CreateAccountDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useTranslation()
  const create = useCreateAccount()
  const toast = useToast()
  const [userName, setUserName] = useState('')
  const [password, setPassword] = useState('')
  const [role, setRole] = useState<Role>('User')

  const close = () => {
    setUserName('')
    setPassword('')
    setRole('User')
    create.reset()
    onClose()
  }

  const submit = (e: FormEvent) => {
    e.preventDefault()
    create.mutate(
      { userName: userName.trim(), password, role },
      {
        onSuccess: () => {
          toast.show(t('accounts.created', { name: userName.trim() }), 'ok')
          close()
        },
      },
    )
  }

  return (
    <Dialog
      open={open}
      onClose={close}
      title={t('accounts.createTitle')}
      footer={
        <>
          <Button variant="ghost" onClick={close}>
            {t('common.cancel')}
          </Button>
          <Button
            variant="primary"
            type="submit"
            form="create-account-form"
            loading={create.isPending}
            disabled={userName.trim().length < 3 || password.length < 8}
          >
            {t('accounts.create')}
          </Button>
        </>
      }
    >
      <form id="create-account-form" className={s.form} onSubmit={submit}>
        {create.isError && (
          <Notice tone="danger" alert>
            {errorMessage(create.error, t('common.saveFailed'))}
          </Notice>
        )}
        <TextField
          label={t('auth.userName')}
          autoComplete="off"
          autoFocus
          value={userName}
          onChange={(e) => {
            setUserName(e.target.value)
          }}
        />
        <TextField
          label={t('auth.password')}
          type="password"
          autoComplete="new-password"
          hint={t('setup.admin.passwordHint', { min: 8 })}
          value={password}
          onChange={(e) => {
            setPassword(e.target.value)
          }}
        />
        <SelectField
          label={t('accounts.role')}
          value={role}
          onChange={(e) => {
            setRole(e.target.value as Role)
          }}
        >
          <option value="User">{t('accounts.roleUser')}</option>
          <option value="Admin">{t('accounts.roleAdmin')}</option>
        </SelectField>
      </form>
    </Dialog>
  )
}

export function AccountsPage() {
  const { t, i18n } = useTranslation()
  const accounts = useAccounts()
  const me = useMe().data
  const disable = useDisableAccount()
  const toast = useToast()
  const [creating, setCreating] = useState(false)

  return (
    <>
      <div className={s.toolbar}>
        <p className={s.muted}>{t('accounts.intro')}</p>
        <Button
          variant="primary"
          icon="plus"
          onClick={() => {
            setCreating(true)
          }}
        >
          {t('accounts.new')}
        </Button>
      </div>
      <Card title={t('accounts.title')} flush>
        {accounts.isPending ? (
          <SkeletonRows label={t('common.loading')} />
        ) : accounts.isError ? (
          <div style={{ padding: 'var(--space-4)' }}>
            <Notice tone="danger" alert>
              {errorMessage(accounts.error, t('common.brainUnreachableHelp'))}
            </Notice>
          </div>
        ) : (
          <Table label={t('accounts.title')}>
            <thead>
              <tr>
                <th scope="col">{t('auth.userName')}</th>
                <th scope="col">{t('accounts.role')}</th>
                <th scope="col">{t('accounts.createdAt')}</th>
                <th scope="col">
                  <span className="sr-only">{t('common.actions')}</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {accounts.data.map((a) => (
                <tr key={a.id}>
                  <th scope="row">
                    {a.userName}
                    {a.id === me?.id && <span className={s.muted}> ({t('accounts.you')})</span>}
                  </th>
                  <td>
                    <Badge tone={a.role === 'Admin' ? 'accent' : 'neutral'}>
                      {t(a.role === 'Admin' ? 'accounts.roleAdmin' : 'accounts.roleUser')}
                    </Badge>
                  </td>
                  <td>{formatDateTime(a.createdAt, i18n.language)}</td>
                  <td>
                    <div className={s.rowActions}>
                      {a.disabledAt ? (
                        <Badge tone="danger">{t('accounts.disabled')}</Badge>
                      ) : (
                        a.id !== me?.id && (
                          <Button
                            size="sm"
                            variant="danger"
                            aria-label={t('accounts.disableAria', { name: a.userName })}
                            loading={disable.isPending && disable.variables === a.id}
                            onClick={() => {
                              disable.mutate(a.id, {
                                onError: (e) => {
                                  toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
                                },
                              })
                            }}
                          >
                            {t('accounts.disable')}
                          </Button>
                        )
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
      <CreateAccountDialog
        open={creating}
        onClose={() => {
          setCreating(false)
        }}
      />
    </>
  )
}
