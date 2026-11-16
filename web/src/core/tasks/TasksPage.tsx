import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { errorMessage } from '../../api/client'
import { useTasks } from '../../api/queries'
import { Card } from '../../ui/Card'
import { EmptyState } from '../../ui/EmptyState'
import { formatDateTime } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { PageHeader } from '../../ui/PageHeader'
import { Progress } from '../../ui/Progress'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import { TaskStateBadge } from './TaskStateBadge'

export function TasksPage() {
  const { t, i18n } = useTranslation()
  const tasks = useTasks()

  return (
    <>
      <PageHeader title={t('tasks.title')} description={t('tasks.subtitle')} />
      <Card flush>
        {tasks.isPending ? (
          <SkeletonRows count={4} label={t('common.loading')} />
        ) : tasks.isError ? (
          <div style={{ padding: 'var(--space-4)' }}>
            <Notice tone="danger" alert>
              {errorMessage(tasks.error, t('common.brainUnreachableHelp'))}
            </Notice>
          </div>
        ) : tasks.data.length === 0 ? (
          <EmptyState icon="tasks" title={t('tasks.empty')}>
            {t('tasks.emptyHelp')}
          </EmptyState>
        ) : (
          <Table label={t('tasks.title')}>
            <thead>
              <tr>
                <th scope="col">{t('tasks.task')}</th>
                <th scope="col">{t('tasks.module')}</th>
                <th scope="col">{t('tasks.state')}</th>
                <th scope="col">{t('tasks.progress')}</th>
                <th scope="col">{t('tasks.created')}</th>
              </tr>
            </thead>
            <tbody>
              {tasks.data.map((k) => (
                <tr key={k.id}>
                  <th scope="row">
                    <Link to={`/tasks/${k.id}`}>{k.kind}</Link>
                  </th>
                  <td>{t(`modules.${k.module}.name`, { defaultValue: k.module })}</td>
                  <td>
                    <TaskStateBadge state={k.state} />
                  </td>
                  <td style={{ minWidth: '10rem' }}>
                    {k.progressTotal > 0 && (k.state === 'Running' || k.state === 'Queued') ? (
                      <Progress label={t('tasks.progressOf', { kind: k.kind })} value={k.progressDone} max={k.progressTotal} />
                    ) : (
                      '—'
                    )}
                  </td>
                  <td>{formatDateTime(k.createdAt, i18n.language)}</td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
    </>
  )
}
