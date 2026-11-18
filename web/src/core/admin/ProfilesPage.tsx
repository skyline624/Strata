import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import type { Profile } from '../../api/types'
import { useActivateProfile, useCreateProfile, useDeleteProfile, useProfiles } from '../../api/queries'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { Dialog } from '../../ui/Dialog'
import { TextField } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import { useToast } from '../../ui/Toast'
import { IdleTimeoutCard } from './IdleTimeoutCard'
import s from './Admin.module.css'

/** `any: *` alone is no restriction; otherwise one entry per card. */
function describeAllowed(allowed: Profile['allowedEngines'], unrestricted: string): string {
  const entries = Object.entries(allowed)
  const [first] = entries
  if (entries.length === 1 && first?.[0] === 'any' && first[1].includes('*')) return unrestricted
  return entries
    .map(([gpu, engines]) => `${gpu === 'any' ? '*' : `#${gpu}`}: ${engines.join(', ') || '—'}`)
    .join(' · ')
}

function CreateProfileDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useTranslation()
  const create = useCreateProfile()
  const [name, setName] = useState('')
  const [args, setArgs] = useState('')

  const close = () => {
    setName('')
    setArgs('')
    create.reset()
    onClose()
  }
  const submit = (e: FormEvent) => {
    e.preventDefault()
    const n = name.trim()
    create.mutate({ name: n, engineArgsProfile: args.trim() || n }, { onSuccess: close })
  }

  return (
    <Dialog
      open={open}
      onClose={close}
      title={t('profiles.createTitle')}
      footer={
        <>
          <Button variant="ghost" onClick={close}>
            {t('common.cancel')}
          </Button>
          <Button variant="primary" type="submit" form="create-profile-form" loading={create.isPending} disabled={!name.trim()}>
            {t('profiles.create')}
          </Button>
        </>
      }
    >
      <form id="create-profile-form" className={s.form} onSubmit={submit}>
        {create.isError && (
          <Notice tone="danger" alert>
            {errorMessage(create.error, t('common.saveFailed'))}
          </Notice>
        )}
        <TextField
          label={t('profiles.name')}
          autoFocus
          value={name}
          onChange={(e) => {
            setName(e.target.value)
          }}
        />
        <TextField
          label={t('profiles.argsProfile')}
          hint={t('profiles.argsProfileHint')}
          value={args}
          onChange={(e) => {
            setArgs(e.target.value)
          }}
        />
      </form>
    </Dialog>
  )
}

export function ProfilesPage() {
  const { t } = useTranslation()
  const profiles = useProfiles()
  const activate = useActivateProfile()
  const game = useCreateProfile()
  const del = useDeleteProfile()
  const toast = useToast()
  const [creating, setCreating] = useState(false)

  const fail = (e: unknown) => {
    toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
  }

  return (
    <>
      <div className={s.toolbar}>
        <p className={s.muted}>{t('profiles.intro')}</p>
        {profiles.data && !profiles.data.some(p => p.name === 'jeu') && (
          <Button loading={game.isPending} onClick={() => game.mutate({
            name: 'jeu', engineArgsProfile: 'game', allowedEngines: { any: ['maya', 'strata', 'voice'] },
          }, { onError: fail })}>{t('profiles.addGame')}</Button>
        )}
        <Button
          variant="primary"
          icon="plus"
          onClick={() => {
            setCreating(true)
          }}
        >
          {t('profiles.new')}
        </Button>
      </div>
      <Card title={t('profiles.title')} flush>
        {profiles.isPending ? (
          <SkeletonRows label={t('common.loading')} />
        ) : profiles.isError ? (
          <div style={{ padding: 'var(--space-4)' }}>
            <Notice tone="danger" alert>
              {errorMessage(profiles.error, t('common.brainUnreachableHelp'))}
            </Notice>
          </div>
        ) : (
          <Table label={t('profiles.title')}>
            <thead>
              <tr>
                <th scope="col">{t('profiles.name')}</th>
                <th scope="col">{t('profiles.allowed')}</th>
                <th scope="col">{t('profiles.argsProfile')}</th>
                <th scope="col">
                  <span className="sr-only">{t('common.actions')}</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {profiles.data.map((p) => (
                <tr key={p.name}>
                  <th scope="row">
                    {p.name} {p.active && <Badge tone="ok">{t('profiles.active')}</Badge>}
                  </th>
                  <td>
                    {describeAllowed(p.allowedEngines, t('profiles.anyEngine'))}
                  </td>
                  <td className="mono">{p.engineArgsProfile}</td>
                  <td>
                    <div className={s.rowActions}>
                      {!p.active && (
                        <>
                          <Button
                            size="sm"
                            aria-label={t('profiles.activateAria', { name: p.name })}
                            loading={activate.isPending && activate.variables === p.name}
                            onClick={() => {
                              activate.mutate(p.name, { onError: fail })
                            }}
                          >
                            {t('profiles.activate')}
                          </Button>
                          <Button
                            size="sm"
                            variant="danger"
                            icon="trash"
                            aria-label={t('profiles.deleteAria', { name: p.name })}
                            onClick={() => {
                              del.mutate(p.name, { onError: fail })
                            }}
                          >
                            {t('common.delete')}
                          </Button>
                        </>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
      <IdleTimeoutCard />
      <CreateProfileDialog
        open={creating}
        onClose={() => {
          setCreating(false)
        }}
      />
    </>
  )
}
