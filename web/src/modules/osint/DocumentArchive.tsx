import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { api, errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { TextField } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import { ConfirmDialog, type Confirm } from '../audio/ConfirmDialog'
import s from './Osint.module.css'

interface Document { id: string; url: string; text: string; addedAt: string }
const base = '/api/osint/documents'

export function DocumentArchive() {
  const { t, i18n } = useTranslation()
  const qc = useQueryClient()
  const [url, setUrl] = useState('')
  const [draft, setDraft] = useState('')
  const [query, setQuery] = useState('')
  const [confirm, setConfirm] = useState<Confirm | null>(null)
  const key = ['osint', 'documents'] as const
  const documents = useQuery({
    queryKey: [...key, query],
    queryFn: () => api<Document[]>(base + '?' + new URLSearchParams({ q: query })),
  })
  const add = useMutation({
    mutationFn: () => api<Document>(base, { method: 'POST', body: { url: url.trim() } }),
    onSuccess: async () => { setUrl(''); setDraft(''); setQuery(''); await qc.invalidateQueries({ queryKey: key }) },
  })
  const error = add.error ?? documents.error
  return <Card title={t('osint.documents')}>
    <div className={s.stack}>
      <p>{t('osint.docsHelp')}</p>
      <form className={s.form} onSubmit={(e) => { e.preventDefault(); add.mutate() }}>
        <TextField type="url" required maxLength={2048} label={t('osint.url')} value={url} onChange={(e) => { setUrl(e.target.value) }} />
        <div><Button variant="primary" type="submit" loading={add.isPending}>{t('osint.add')}</Button></div>
      </form>
      <form className={s.form} onSubmit={(e) => { e.preventDefault(); setQuery(draft.trim()) }}>
        <TextField type="search" maxLength={200} label={t('osint.query')} value={draft} onChange={(e) => { setDraft(e.target.value) }} />
        <div><Button type="submit">{t('osint.search')}</Button></div>
      </form>
      {error && <Notice tone="danger" alert>{errorMessage(error, t('common.brainUnreachable'))}</Notice>}
      {documents.isPending && <p role="status">{t('common.loading')}</p>}
      {documents.data?.length === 0 && <p>{t('osint.emptyDocs')}</p>}
      <ul className={s.rows}>{documents.data?.map((page) => <li key={page.id}>
        <a href={page.url} target="_blank" rel="noreferrer">{page.url}</a>
        <small>{new Date(page.addedAt).toLocaleString(i18n.language)}</small>
        <details><summary>{t('osint.readDoc')}</summary><p>{page.text}</p></details>
        <div><Button variant="danger" size="sm" onClick={() => {
          setConfirm({ title: t('osint.deleteDoc'), body: t('osint.deleteDocHelp'), label: t('common.delete'), run: async () => {
            await api(base + '/' + page.id, { method: 'DELETE' })
            await qc.invalidateQueries({ queryKey: key })
          } })
        }}>{t('common.delete')}</Button></div>
      </li>)}</ul>
      <ConfirmDialog target={confirm} onClose={() => { setConfirm(null) }} />
    </div>
  </Card>
}
