import { useMutation, useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useSearchParams } from 'react-router'
import { api, errorMessage } from '../../api/client'
import { useTask, useTaskLive } from '../../api/queries'
import { Button } from '../../ui/Button'
import { SelectField } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import { PageHeader } from '../../ui/PageHeader'

function Result({ id }: { id: string }) {
  const { t } = useTranslation()
  const task = useTask(id)
  useTaskLive(id, task.data?.state === 'Running' || task.data?.state === 'Queued')
  if (task.isError) return <Notice tone="danger" alert>{errorMessage(task.error, t('common.brainUnreachable'))}</Notice>
  const data = task.data
  if (!data || data.kind !== 'translation') return null
  const result = data.resultJson ? JSON.parse(data.resultJson) as { translatedText: string } : null
  return <section aria-live="polite">
    <Link to={`/tasks/${id}`}>{t('translation.task')} · {data.state}</Link>
    {data.error && <Notice tone="danger" alert>{data.error}</Notice>}
    {result && <p style={{ whiteSpace: 'pre-wrap' }}>{result.translatedText}</p>}
  </section>
}

export function TranslationPage() {
  const { t, i18n } = useTranslation()
  const [params, setParams] = useSearchParams()
  const [text, setText] = useState('')
  const [source, setSource] = useState('auto')
  const [target, setTarget] = useState('fr')
  const languages = useQuery({ queryKey: ['llm', 'translation-languages'], queryFn: () => api<string[]>('/api/llm/translations/languages') })
  const translate = useMutation({
    mutationFn: () => api<{ taskId: string }>('/api/llm/translations', { method: 'POST', body: { text, source, target } }),
    onSuccess: ({ taskId }) => setParams({ task: taskId }),
  })
  const names = new Intl.DisplayNames([i18n.language], { type: 'language' })
  const options = languages.data?.map(code => <option key={code} value={code}>{names.of(code)}</option>)
  const taskId = params.get('task')
  return <>
    <PageHeader title={t('translation.title')} actions={<Link to="/llm">{t('llm.title')}</Link>} />
    <form onSubmit={event => { event.preventDefault(); translate.mutate() }}>
      <SelectField label={t('translation.source')} value={source} onChange={e => setSource(e.target.value)}>
        <option value="auto">{t('translation.auto')}</option>{options}
      </SelectField>
      <SelectField label={t('translation.target')} value={target} onChange={e => setTarget(e.target.value)}>{options}</SelectField>
      <label>{t('translation.text')}<textarea required rows={8} maxLength={20000} value={text} onChange={e => setText(e.target.value)} /></label>
      <Button type="submit" variant="primary" loading={translate.isPending} disabled={!text.trim() || !languages.data}>{t('translation.submit')}</Button>
    </form>
    {(languages.isError || translate.isError) && <Notice tone="danger" alert>{errorMessage(languages.error ?? translate.error, t('common.brainUnreachable'))}</Notice>}
    {taskId && <Result id={taskId} />}
  </>
}
