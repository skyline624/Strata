import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { api, errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Checkbox, SelectField, TextField } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import { PageHeader } from '../../ui/PageHeader'
import { mediaName, type MediaItem } from './api'

interface Group { id: string; name: string; mediaIds: string[]; revision: number }
const emptyGroup = (): Group => ({ id: crypto.randomUUID(), name: '', mediaIds: [], revision: 0 })

export function GroupsPage() {
  const { t } = useTranslation()
  const cache = useQueryClient()
  const [edit, setEdit] = useState<Group>(emptyGroup)
  const [offset, setOffset] = useState(0)
  const [query, setQuery] = useState('')
  const groups = useQuery({ queryKey: ['media', 'groups'], queryFn: () => api<Group[]>('/api/media/groups') })
  const items = useQuery({
    queryKey: ['media', 'group-page', query, offset],
    queryFn: () => api<MediaItem[]>(`/api/media?offset=${offset}&limit=50&q=${encodeURIComponent(query)}`),
  })
  const save = useMutation({
    mutationFn: () => api<{ revision: number }>(`/api/media/groups/${edit.id}`, { method: 'PUT', body: edit }),
    onSuccess: async result => {
      setEdit(current => ({ ...current, revision: result.revision }))
      await cache.invalidateQueries({ queryKey: ['media', 'groups'] })
    },
  })
  const remove = useMutation({
    mutationFn: () => api(`/api/media/groups/${edit.id}?revision=${edit.revision}`, { method: 'DELETE' }),
    onSuccess: async () => {
      setEdit(emptyGroup())
      await cache.invalidateQueries({ queryKey: ['media', 'groups'] })
    },
  })
  const busy = save.isPending || remove.isPending
  const error = save.error ?? remove.error ?? items.error ?? groups.error
  return <>
    <PageHeader title={t('mediaGroups.title')} />
    <fieldset disabled={busy}>
      <SelectField label={t('mediaGroups.group')} value={edit.revision ? edit.id : ''} onChange={event => {
        setEdit(groups.data?.find(g => g.id === event.target.value) ?? emptyGroup())
        save.reset()
        remove.reset()
      }}>
        <option value="">{t('mediaGroups.new')}</option>
        {groups.data?.map(g => <option key={g.id} value={g.id}>{g.name}</option>)}
      </SelectField>
      <TextField label={t('mediaGroups.name')} value={edit.name} maxLength={120} onChange={e => setEdit({ ...edit, name: e.target.value })} />
      <TextField label={t('studio.library.search')} value={query} onChange={e => { setQuery(e.target.value); setOffset(0) }} />
      {items.data?.map(item => <Checkbox key={item.id} label={mediaName(item)} checked={edit.mediaIds.includes(item.id)} onChange={e => {
        setEdit({ ...edit, mediaIds: e.target.checked ? [...edit.mediaIds, item.id] : edit.mediaIds.filter(id => id !== item.id) })
      }} />)}
      <Button disabled={offset === 0} onClick={() => setOffset(offset - 50)}>{t('mediaGroups.previous')}</Button>
      <Button disabled={items.data?.length !== 50} onClick={() => setOffset(offset + 50)}>{t('mediaGroups.next')}</Button>
      <p>{t('mediaGroups.selected', { count: edit.mediaIds.length })}</p>
      <Button variant="primary" disabled={!edit.name.trim()} onClick={() => save.mutate()}>{t('mediaGroups.save')}</Button>
      {edit.revision > 0 && <Button onClick={() => { if (window.confirm(t('mediaGroups.confirm'))) remove.mutate() }}>{t('mediaGroups.remove')}</Button>}
    </fieldset>
    {error && <Notice tone="danger" alert>{errorMessage(error, t('common.saveFailed'))}</Notice>}
  </>
}
