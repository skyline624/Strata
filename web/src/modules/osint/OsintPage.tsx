import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useSearchParams } from 'react-router'
import { api, errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { TextField, SelectField } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import { PageHeader } from '../../ui/PageHeader'
import { ConfirmDialog, type Confirm } from '../audio/ConfirmDialog'
import { DocumentArchive } from './DocumentArchive'
import s from '../media/Studio.module.css'
import styles from './Osint.module.css'

const base = '/api/osint'
interface Scan { id: string; target: string; purpose: string; state: string; findingCount: number; createdAt: string; error?: string; summary: Record<string, number> }
interface Finding { id: string; type: string; data: string; module: string }
interface Audit { id: string; at: string; action: string; accountName?: string; target?: string }
interface Settings { enabled: boolean; retentionDays: number; scansPerDay: number; maxConcurrentScans: number; maxScanMinutes: number }
const active = (scan: Scan) => ['Starting', 'Running', 'Stopping'].includes(scan.state)
const limits = { retentionDays: [1, 365], scansPerDay: [1, 1000], maxConcurrentScans: [1, 10], maxScanMinutes: [5, 1440] } as const

export function OsintPage() {
  const { t, i18n } = useTranslation()
  const qc = useQueryClient()
  const [params, setParams] = useSearchParams()
  const id = params.get('scan')
  const tab = params.get('tab') ?? 'new'
  const [filter, setFilter] = useState('')
  const [offset, setOffset] = useState(0)
  const [confirm, setConfirm] = useState<Confirm | null>(null)
  const date = (value: string) => new Date(value).toLocaleString(i18n.language)
  const settings = useQuery({ queryKey: ['osint', 'settings'], queryFn: () => api<Settings>(base + '/settings') })
  const scans = useQuery({ queryKey: ['osint', 'scans'], queryFn: () => api<Scan[]>(base + '/scans?limit=100'), refetchInterval: (q) => q.state.data?.some(active) ? 3000 : false })
  const scan = useQuery({ queryKey: ['osint', 'scan', id], queryFn: () => api<Scan>(base + '/scans/' + (id ?? '')), enabled: !!id, refetchInterval: (q) => q.state.data && active(q.state.data) ? 3000 : false })
  const results = useQuery({
    queryKey: ['osint', 'results', id, filter, offset],
    queryFn: () => api<{ total: number; items: Finding[] }>(base + '/scans/' + (id ?? '') + '/results?' + new URLSearchParams({ ...(filter && { type: filter }), limit: '50', offset: String(offset) })),
    enabled: !!scan.data && !active(scan.data),
  })
  const audit = useQuery({ queryKey: ['osint', 'audit'], queryFn: () => api<Audit[]>(base + '/audit?limit=100'), enabled: !id && tab === 'audit' })
  const refresh = () => qc.invalidateQueries({ queryKey: ['osint'] })
  const open = (scanId: string) => { setFilter(''); setOffset(0); setParams({ scan: scanId }) }
  const start = useMutation({
    mutationFn: (body: { target: string; purpose: string }) => api<Scan>(base + '/scans', { method: 'POST', body: { ...body, kind: 'domain', mode: 'passive' } }),
    onSuccess: async (created) => { open(created.id); await refresh() },
  })
  const save = useMutation({ mutationFn: (body: Settings) => api<Settings>(base + '/settings', { method: 'PUT', body }), onSuccess: refresh })
  const submit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const data = new FormData(e.currentTarget)
    const target = data.get('target')
    const purpose = data.get('purpose')
    if (typeof target === 'string' && typeof purpose === 'string') start.mutate({ target: target.trim(), purpose: purpose.trim() })
  }
  const error = id ? scan.error ?? results.error : tab === 'list' ? scans.error : tab === 'audit' ? audit.error : settings.error
  const change = (item: Scan, remove: boolean) => {
    setConfirm({
      title: t(remove ? 'osint.deleteTitle' : 'osint.stopTitle', { target: item.target }),
      body: t(remove ? 'osint.deleteHelp' : 'osint.stopHelp'),
      label: t(remove ? 'common.delete' : 'osint.stop'),
      run: async () => {
        await api(base + '/scans/' + item.id + (remove ? '' : '/stop'), { method: remove ? 'DELETE' : 'POST' })
        if (remove) setParams({ tab: 'list' })
        await refresh()
      },
    })
  }

  return <div className={styles.stack}>
    <PageHeader title={id ? scan.data?.target ?? t('osint.results') : 'OSINT'} description={t('osint.description')} />
    <nav className={s.subnav} aria-label="OSINT">
      {(['new', 'list', 'documents', 'audit', 'settings'] as const).map((key) =>
        <Link key={key} className={s.tab} to={'/osint?tab=' + key} aria-current={!id && tab === key ? 'page' : undefined}>{t('osint.' + key)}</Link>)}
    </nav>
    {error && <Notice tone="danger" alert>{errorMessage(error, t('common.brainUnreachable'))}</Notice>}
    {id ? scan.data ? <Card title={t('osint.results')}>
      <div className={styles.stack}>
        <p>{scan.data.purpose}</p>
        <p role="status">{t('osint.state.' + scan.data.state)} · {t('osint.findings', { count: scan.data.findingCount })}</p>
        {scan.data.error && <Notice tone="danger">{scan.data.error}</Notice>}
        <div className={styles.actions}>
          {active(scan.data) && scan.data.state !== 'Stopping' && <Button onClick={() => { if (scan.data) change(scan.data, false) }}>{t('osint.stop')}</Button>}
          <Button variant="danger" onClick={() => { if (scan.data) change(scan.data, true) }}>{t('common.delete')}</Button>
          {!active(scan.data) && ['csv', 'json'].map((format) => <a key={format} href={base + '/scans/' + id + '/export?format=' + format}>{t('osint.export', { format: format.toUpperCase() })}</a>)}
        </div>
        {!active(scan.data) && <>
          {Object.keys(scan.data.summary).length > 0 && <SelectField label={t('osint.filter')} value={filter} onChange={(e) => { setFilter(e.target.value); setOffset(0) }}>
            <option value="">{t('osint.all')}</option>
            {Object.keys(scan.data.summary).sort().map((type) => <option key={type}>{type}</option>)}
          </SelectField>}
          {results.isPending && <p role="status">{t('common.loading')}</p>}
          {results.data && <><ul className={styles.rows}>
            {results.data.items.map((item) => <li key={item.id}><b>{item.data}</b><small>{item.type} · {item.module}</small></li>)}
          </ul>{results.data.total === 0 && <p>{t('osint.emptyResults')}</p>}
            <div className={styles.actions}>
              {offset > 0 && <Button onClick={() => { setOffset(Math.max(0, offset - 50)) }}>{t('osint.previous')}</Button>}
              {offset + 50 < results.data.total && <Button onClick={() => { setOffset(offset + 50) }}>{t('osint.next')}</Button>}
            </div></>}
        </>}
      </div>
    </Card> : scan.isPending && <p role="status">{t('common.loading')}</p> : tab === 'documents' ? <DocumentArchive /> : tab === 'list' ? <Card title={t('osint.list')}>
      {scans.isPending && <p role="status">{t('common.loading')}</p>}
      {scans.data?.length === 0 && <p>{t('osint.empty')}</p>}
      <ul className={styles.rows}>{scans.data?.map((item) =>
        <li key={item.id}><Link to={'/osint?scan=' + item.id} onClick={() => { setFilter(''); setOffset(0) }}>{item.target}</Link>
          <small>{t('osint.state.' + item.state)} · {t('osint.findings', { count: item.findingCount })} · {date(item.createdAt)}</small></li>)}</ul>
    </Card> : tab === 'audit' ? <Card title={t('osint.audit')}>
      {audit.isPending && <p role="status">{t('common.loading')}</p>}
      {audit.data?.length === 0 && <p>{t('osint.emptyAudit')}</p>}
      <ul className={styles.rows}>{audit.data?.map((entry) =>
        <li key={entry.id}><b>{entry.action}{entry.target ? ' · ' + entry.target : ''}</b><small>{date(entry.at)}{entry.accountName ? ' · ' + entry.accountName : ''}</small></li>)}</ul>
    </Card> : tab === 'settings' ? <Card title={t('osint.settings')}>
      {settings.isPending && <p role="status">{t('common.loading')}</p>}
      {settings.data && <form className={styles.form} key={JSON.stringify(settings.data)} onChange={() => { if (save.isSuccess) save.reset() }} onSubmit={(e) => {
        e.preventDefault()
        const data = new FormData(e.currentTarget)
        save.mutate({ enabled: data.has('enabled'), retentionDays: Number(data.get('retentionDays')), scansPerDay: Number(data.get('scansPerDay')), maxConcurrentScans: Number(data.get('maxConcurrentScans')), maxScanMinutes: Number(data.get('maxScanMinutes')) })
      }}>
        <label><input type="checkbox" name="enabled" defaultChecked={settings.data.enabled} /> {t('osint.enabled')}</label>
        {Object.entries(limits).map(([key, [min, max]]) => <TextField key={key} name={key} label={t('osint.' + key)} type="number" min={min} max={max} required defaultValue={settings.data?.[key as keyof typeof limits]} />)}
        {save.error && <Notice tone="danger" alert>{errorMessage(save.error, t('common.saveFailed'))}</Notice>}
        {save.isSuccess && <Notice tone="ok">{t('osint.saved')}</Notice>}
        <div><Button type="submit" variant="primary" loading={save.isPending}>{t('common.save')}</Button></div>
      </form>}
    </Card> : <Card title={t('osint.new')}>
      {settings.isPending && <p role="status">{t('common.loading')}</p>}
      {settings.data && !settings.data.enabled && <Notice tone="info">{t('osint.disabled')} <Link to="/osint?tab=settings">{t('osint.settings')}</Link></Notice>}
      {settings.data?.enabled && <form className={styles.form} onSubmit={submit}>
        <TextField required name="target" label={t('osint.domain')} placeholder="example.org" maxLength={253} />
        <TextField required name="purpose" label={t('osint.purpose')} hint={t('osint.purposeHint')} minLength={10} maxLength={500} />
        {start.error && <Notice tone="danger" alert>{errorMessage(start.error, t('common.brainUnreachable'))}</Notice>}
        <div><Button type="submit" variant="primary" loading={start.isPending}>{t('osint.start')}</Button></div>
      </form>}
    </Card>}
    <ConfirmDialog target={confirm} onClose={() => { setConfirm(null) }} />
  </div>
}
