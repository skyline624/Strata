import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useApiKeys, useCreateKey, useRevokeKey } from '../../api/queries'
import { ALL_SCOPES, type ApiKeyInfo, type CreatedKey, type Scope } from '../../api/types'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { Dialog } from '../../ui/Dialog'
import { EmptyState } from '../../ui/EmptyState'
import { Checkbox, FieldGroup, TextField } from '../../ui/Fields'
import { formatDateTime } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import { useToast } from '../../ui/Toast'
import s from './Admin.module.css'

function CreateKeyDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useTranslation()
  const create = useCreateKey()
  const toast = useToast()
  const [name, setName] = useState('')
  const [scopes, setScopes] = useState<ReadonlySet<Scope>>(new Set<Scope>(['llm']))
  // The plaintext secret lives only here, in memory, until the dialog closes.
  const [created, setCreated] = useState<CreatedKey | null>(null)

  const reset = () => {
    setName('')
    setScopes(new Set<Scope>(['llm']))
    setCreated(null)
    create.reset()
    onClose()
  }

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!name.trim() || scopes.size === 0) return
    create.mutate({ name: name.trim(), scopes: [...scopes] }, { onSuccess: setCreated })
  }

  const copy = async (secret: string) => {
    try {
      await navigator.clipboard.writeText(secret)
      toast.show(t('keys.copied'), 'ok')
    } catch {
      toast.show(t('keys.copyFailed'), 'danger')
    }
  }

  if (created) {
    return (
      <Dialog
        open={open}
        onClose={reset}
        title={t('keys.secretTitle')}
        footer={
          <Button variant="primary" onClick={reset}>
            {t('keys.secretDone')}
          </Button>
        }
      >
        <Notice tone="warn" title={t('keys.secretOnce')}>
          {t('keys.secretOnceHelp')}
        </Notice>
        <div className={s.secretBox}>
          <code className={s.secret} aria-label={t('keys.secretLabel')}>
            {created.secret}
          </code>
          <Button icon="copy" onClick={() => void copy(created.secret)}>
            {t('keys.copy')}
          </Button>
        </div>
      </Dialog>
    )
  }

  return (
    <Dialog
      open={open}
      onClose={reset}
      title={t('keys.createTitle')}
      footer={
        <>
          <Button variant="ghost" onClick={reset}>
            {t('common.cancel')}
          </Button>
          <Button
            variant="primary"
            type="submit"
            form="create-key-form"
            loading={create.isPending}
            disabled={!name.trim() || scopes.size === 0}
          >
            {t('keys.create')}
          </Button>
        </>
      }
    >
      <form id="create-key-form" className={s.form} onSubmit={submit}>
        {create.isError && (
          <Notice tone="danger" alert>
            {errorMessage(create.error, t('common.saveFailed'))}
          </Notice>
        )}
        <TextField
          label={t('keys.name')}
          hint={t('keys.nameHint')}
          required
          autoFocus
          value={name}
          onChange={(e) => {
            setName(e.target.value)
          }}
        />
        <FieldGroup legend={t('keys.scopes')}>
          <div className={s.scopes}>
            {ALL_SCOPES.map((sc) => (
              <Checkbox
                key={sc}
                label={<span className="mono">{sc}</span>}
                description={t(`keys.scope.${sc}`)}
                checked={scopes.has(sc)}
                onChange={(e) => {
                  const next = new Set(scopes)
                  if (e.target.checked) next.add(sc)
                  else next.delete(sc)
                  setScopes(next)
                }}
              />
            ))}
          </div>
        </FieldGroup>
      </form>
    </Dialog>
  )
}

function RevokeDialog({ target, onClose }: { target: ApiKeyInfo | null; onClose: () => void }) {
  const { t } = useTranslation()
  const revoke = useRevokeKey()
  const toast = useToast()
  return (
    <Dialog
      open={target !== null}
      onClose={onClose}
      title={t('keys.revokeTitle', { name: target?.name ?? '' })}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button
            variant="danger"
            loading={revoke.isPending}
            onClick={() => {
              if (!target) return
              revoke.mutate(target.id, {
                onSuccess: () => {
                  toast.show(t('keys.revoked'), 'ok')
                  onClose()
                },
                onError: (e) => {
                  toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
                },
              })
            }}
          >
            {t('keys.revoke')}
          </Button>
        </>
      }
    >
      <p>{t('keys.revokeHelp')}</p>
    </Dialog>
  )
}

export function KeysPage() {
  const { t, i18n } = useTranslation()
  const keys = useApiKeys()
  const [creating, setCreating] = useState(false)
  const [revoking, setRevoking] = useState<ApiKeyInfo | null>(null)

  return (
    <>
      <div className={s.toolbar}>
        <p className={s.muted}>{t('keys.intro')}</p>
        <Button
          variant="primary"
          icon="plus"
          onClick={() => {
            setCreating(true)
          }}
        >
          {t('keys.new')}
        </Button>
      </div>

      <Card title={t('keys.title')} flush>
        {keys.isPending ? (
          <SkeletonRows label={t('common.loading')} />
        ) : keys.isError ? (
          <div style={{ padding: 'var(--space-4)' }}>
            <Notice tone="danger" alert>
              {errorMessage(keys.error, t('common.brainUnreachableHelp'))}
            </Notice>
          </div>
        ) : keys.data.length === 0 ? (
          <EmptyState icon="key" title={t('keys.empty')}>
            {t('keys.emptyHelp')}
          </EmptyState>
        ) : (
          <Table label={t('keys.title')}>
            <thead>
              <tr>
                <th scope="col">{t('keys.name')}</th>
                <th scope="col">{t('keys.prefix')}</th>
                <th scope="col">{t('keys.scopes')}</th>
                <th scope="col">{t('keys.lastUsed')}</th>
                <th scope="col">
                  <span className="sr-only">{t('common.actions')}</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {keys.data.map((k) => (
                <tr key={k.id}>
                  <th scope="row">{k.name}</th>
                  <td className="mono">{k.prefix}…</td>
                  <td>
                    <span className={s.chips}>
                      {k.scopes.map((sc) => (
                        <Badge key={sc} tone={sc === 'admin' ? 'warn' : 'neutral'}>
                          {sc}
                        </Badge>
                      ))}
                    </span>
                  </td>
                  <td>{k.lastUsedAt ? formatDateTime(k.lastUsedAt, i18n.language) : t('keys.never')}</td>
                  <td>
                    <div className={s.rowActions}>
                      {k.revokedAt ? (
                        <Badge tone="danger">{t('keys.revokedBadge')}</Badge>
                      ) : (
                        <Button
                          size="sm"
                          variant="danger"
                          icon="trash"
                          aria-label={t('keys.revokeAria', { name: k.name })}
                          onClick={() => {
                            setRevoking(k)
                          }}
                        >
                          {t('keys.revoke')}
                        </Button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>

      <CreateKeyDialog
        open={creating}
        onClose={() => {
          setCreating(false)
        }}
      />
      <RevokeDialog
        target={revoking}
        onClose={() => {
          setRevoking(null)
        }}
      />
    </>
  )
}
