import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { Dialog } from '../../ui/Dialog'
import { EmptyState } from '../../ui/EmptyState'
import { SelectField, TextField } from '../../ui/Fields'
import { formatDateTime } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import { useToast } from '../../ui/Toast'
import {
  useCreatePerson,
  useDeletePerson,
  useDeletePrint,
  useMergePerson,
  usePersons,
  useUpdatePerson,
} from './audioApi'
import { ConfirmDialog, type Confirm } from './ConfirmDialog'
import type { Person } from './types'
import { formatClock } from './util'
import s from './Audio.module.css'

const parseAliases = (text: string) =>
  text
    .split(',')
    .map((a) => a.trim())
    .filter(Boolean)

/** Create (person === null) or rename/edit aliases. Mounted per open so the form starts fresh. */
function PersonFormDialog({ person, onClose }: { person: Person | null; onClose: () => void }) {
  const { t } = useTranslation()
  const create = useCreatePerson()
  const update = useUpdatePerson()
  const mutation = person ? update : create
  const [name, setName] = useState(person?.name ?? '')
  const [aliases, setAliases] = useState(person?.aliases.join(', ') ?? '')

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!name.trim()) return
    const body = { name: name.trim(), aliases: parseAliases(aliases) }
    const opts = { onSuccess: onClose }
    if (person) update.mutate({ id: person.id, ...body }, opts)
    else create.mutate(body, opts)
  }

  return (
    <Dialog
      open
      onClose={onClose}
      title={person ? t('audio.persons.editTitle', { name: person.name }) : t('audio.persons.createTitle')}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button variant="primary" type="submit" form="person-form" loading={mutation.isPending} disabled={!name.trim()}>
            {person ? t('common.save') : t('audio.persons.create')}
          </Button>
        </>
      }
    >
      <form id="person-form" className={s.form} onSubmit={submit}>
        {mutation.isError && (
          <Notice tone="danger" alert>
            {errorMessage(mutation.error, t('common.saveFailed'))}
          </Notice>
        )}
        <TextField
          label={t('audio.persons.name')}
          required
          autoFocus
          value={name}
          onChange={(e) => {
            setName(e.target.value)
          }}
        />
        <TextField
          label={t('audio.persons.aliases')}
          hint={t('audio.persons.aliasesHint')}
          value={aliases}
          onChange={(e) => {
            setAliases(e.target.value)
          }}
        />
      </form>
    </Dialog>
  )
}

function MergeDialog({ person, others, onClose }: { person: Person; others: Person[]; onClose: () => void }) {
  const { t } = useTranslation()
  const merge = useMergePerson()
  const toast = useToast()
  const [intoId, setIntoId] = useState(others[0]?.id ?? '')

  return (
    <Dialog
      open
      onClose={onClose}
      title={t('audio.persons.mergeTitle', { name: person.name })}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button
            variant="danger"
            loading={merge.isPending}
            disabled={!intoId}
            onClick={() => {
              merge.mutate(
                { id: person.id, intoId },
                {
                  onSuccess: () => {
                    toast.show(t('audio.persons.merged'), 'ok')
                    onClose()
                  },
                },
              )
            }}
          >
            {t('audio.persons.mergeConfirm')}
          </Button>
        </>
      }
    >
      {merge.isError && (
        <Notice tone="danger" alert>
          {errorMessage(merge.error, t('common.saveFailed'))}
        </Notice>
      )}
      <p>{t('audio.persons.mergeHelp', { name: person.name })}</p>
      <SelectField
        label={t('audio.persons.mergeInto')}
        value={intoId}
        onChange={(e) => {
          setIntoId(e.target.value)
        }}
      >
        {others.map((p) => (
          <option key={p.id} value={p.id}>
            {p.name}
          </option>
        ))}
      </SelectField>
    </Dialog>
  )
}

function PrintsDialog({ person, onDelete, onClose }: { person: Person; onDelete: (c: Confirm) => void; onClose: () => void }) {
  const { t, i18n } = useTranslation()
  const del = useDeletePrint()
  const toast = useToast()

  const ask = (title: string, body: string, printId?: string) => {
    onDelete({
      title,
      body,
      label: t('common.delete'),
      run: async () => {
        await del.mutateAsync(printId ? { personId: person.id, printId } : { personId: person.id })
        toast.show(t('audio.persons.printsDeleted'), 'ok')
      },
    })
  }

  return (
    <Dialog
      open
      onClose={onClose}
      title={t('audio.persons.printsTitle', { name: person.name })}
      footer={
        <>
          {person.prints.length > 0 && (
            <Button
              variant="danger"
              icon="trash"
              onClick={() => {
                ask(
                  t('audio.persons.purgeTitle', { name: person.name }),
                  t('audio.persons.purgeHelp'),
                )
              }}
            >
              {t('audio.persons.purge')}
            </Button>
          )}
          <Button variant="primary" onClick={onClose}>
            {t('audio.persons.close')}
          </Button>
        </>
      }
    >
      {person.prints.length === 0 ? (
        <p className={s.muted}>{t('audio.persons.noPrints')}</p>
      ) : (
        <ul className={s.speakerList}>
          {person.prints.map((p) => (
            <li key={p.id} className={s.speaker}>
              <div>
                <span className={s.speakerName}>{p.source}</span>
                <p className={s.muted}>
                  {t('audio.persons.printMeta', {
                    time: formatClock(p.speechSeconds),
                    date: formatDateTime(p.consentAt, i18n.language),
                  })}
                </p>
              </div>
              <Button
                size="sm"
                variant="danger"
                icon="trash"
                aria-label={t('audio.persons.printDeleteAria', { source: p.source })}
                onClick={() => {
                  ask(t('audio.persons.printDeleteTitle'), t('audio.persons.printDeleteHelp'), p.id)
                }}
              >
                {t('common.delete')}
              </Button>
            </li>
          ))}
        </ul>
      )}
    </Dialog>
  )
}

type Modal =
  | { kind: 'form'; person: Person | null }
  | { kind: 'merge'; person: Person }
  | { kind: 'prints'; person: Person }

export function PersonsPage() {
  const { t } = useTranslation()
  const persons = usePersons()
  const del = useDeletePerson()
  const toast = useToast()
  const [modal, setModal] = useState<Modal | null>(null)
  const [confirm, setConfirm] = useState<Confirm | null>(null)
  const list = persons.data ?? []
  const closeModal = () => {
    setModal(null)
  }
  // Keep the prints dialog in sync with refetched data after a deletion.
  const live = (p: Person) => list.find((x) => x.id === p.id) ?? p

  return (
    <>
      <div className={s.toolbar}>
        <p className={s.muted}>{t('audio.persons.intro')}</p>
        <Button
          variant="primary"
          icon="plus"
          onClick={() => {
            setModal({ kind: 'form', person: null })
          }}
        >
          {t('audio.persons.new')}
        </Button>
      </div>

      <Card title={t('audio.persons.title')} flush>
        {persons.isPending ? (
          <SkeletonRows label={t('common.loading')} />
        ) : persons.isError ? (
          <div style={{ padding: 'var(--space-4)' }}>
            <Notice tone="danger" alert>
              {errorMessage(persons.error, t('common.brainUnreachableHelp'))}
            </Notice>
          </div>
        ) : list.length === 0 ? (
          <EmptyState icon="users" title={t('audio.persons.empty')}>
            {t('audio.persons.emptyHelp')}
          </EmptyState>
        ) : (
          <Table label={t('audio.persons.title')}>
            <thead>
              <tr>
                <th scope="col">{t('audio.persons.name')}</th>
                <th scope="col">{t('audio.persons.aliases')}</th>
                <th scope="col">{t('audio.persons.prints')}</th>
                <th scope="col">
                  <span className="sr-only">{t('common.actions')}</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {list.map((p) => (
                <tr key={p.id}>
                  <th scope="row">{p.name}</th>
                  <td>
                    <span className={s.chips}>
                      {p.aliases.map((a) => (
                        <Badge key={a}>{a}</Badge>
                      ))}
                    </span>
                  </td>
                  <td>{p.prints.length}</td>
                  <td>
                    <div className={s.rowActions}>
                      <Button
                        size="sm"
                        aria-label={t('audio.persons.editAria', { name: p.name })}
                        onClick={() => {
                          setModal({ kind: 'form', person: p })
                        }}
                      >
                        {t('audio.persons.edit')}
                      </Button>
                      <Button
                        size="sm"
                        aria-label={t('audio.persons.printsAria', { name: p.name })}
                        onClick={() => {
                          setModal({ kind: 'prints', person: p })
                        }}
                      >
                        {t('audio.persons.printsButton')}
                      </Button>
                      <Button
                        size="sm"
                        disabled={list.length < 2}
                        aria-label={t('audio.persons.mergeAria', { name: p.name })}
                        onClick={() => {
                          setModal({ kind: 'merge', person: p })
                        }}
                      >
                        {t('audio.persons.merge')}
                      </Button>
                      <Button
                        size="sm"
                        variant="danger"
                        icon="trash"
                        aria-label={t('audio.persons.deleteAria', { name: p.name })}
                        onClick={() => {
                          setConfirm({
                            title: t('audio.persons.deleteTitle', { name: p.name }),
                            body: t('audio.persons.deleteHelp'),
                            label: t('common.delete'),
                            run: async () => {
                              await del.mutateAsync(p.id)
                              toast.show(t('audio.persons.deleted'), 'ok')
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

      {modal?.kind === 'form' && <PersonFormDialog person={modal.person} onClose={closeModal} />}
      {modal?.kind === 'merge' && (
        <MergeDialog
          person={modal.person}
          others={list.filter((p) => p.id !== modal.person.id)}
          onClose={closeModal}
        />
      )}
      {modal?.kind === 'prints' && <PrintsDialog person={live(modal.person)} onDelete={setConfirm} onClose={closeModal} />}
      <ConfirmDialog
        target={confirm}
        onClose={() => {
          setConfirm(null)
        }}
      />
    </>
  )
}
