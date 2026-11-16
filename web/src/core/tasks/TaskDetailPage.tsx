import { useTranslation } from 'react-i18next'
import { Link, useParams } from 'react-router'
import { ApiError, errorMessage } from '../../api/client'
import { useCancelTask, useTask, useTaskLive } from '../../api/queries'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { formatDateTime } from '../../ui/format'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { PageHeader } from '../../ui/PageHeader'
import { Progress } from '../../ui/Progress'
import { Skeleton } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { TaskStateBadge } from './TaskStateBadge'
import s from './Tasks.module.css'

export function TaskDetailPage() {
  const { id = '' } = useParams()
  const { t, i18n } = useTranslation()
  const task = useTask(id)
  const cancel = useCancelTask()
  const toast = useToast()
  const active = task.data?.state === 'Queued' || task.data?.state === 'Running'
  useTaskLive(id, active)

  const back = (
    <Link to="/tasks" className={s.back}>
      <Icon name="back" size={16} /> {t('tasks.backToList')}
    </Link>
  )

  if (task.isPending) {
    return (
      <>
        {back}
        <Skeleton height="2rem" width="40%" />
      </>
    )
  }
  if (task.isError) {
    const notFound = task.error instanceof ApiError && task.error.status === 404
    return (
      <>
        {back}
        <Notice tone="danger" alert title={notFound ? t('tasks.notFound') : t('common.brainUnreachable')}>
          {notFound ? t('tasks.notFoundHelp') : t('common.brainUnreachableHelp')}
        </Notice>
      </>
    )
  }

  const k = task.data
  const locale = i18n.language
  const when = (iso?: string | null) => (iso ? formatDateTime(iso, locale) : '—')

  return (
    <>
      {back}
      <PageHeader
        title={k.kind}
        description={t('tasks.detailSubtitle', { module: t(`modules.${k.module}.name`, { defaultValue: k.module }) })}
        actions={
          <>
            <TaskStateBadge state={k.state} />
            {active && (
              <Button
                variant="danger"
                loading={cancel.isPending}
                onClick={() => {
                  cancel.mutate(k.id, {
                    onError: (e) => {
                      toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
                    },
                  })
                }}
              >
                {t('tasks.cancel')}
              </Button>
            )}
          </>
        }
      />
      <div className={s.detail}>
        <Card title={t('tasks.progress')}>
          <div className={s.progress} aria-live="polite">
            <Progress
              label={t('tasks.progressOf', { kind: k.kind })}
              value={k.progressDone}
              max={Math.max(k.progressTotal, 1)}
              tone={k.state === 'Failed' ? 'danger' : k.state === 'Succeeded' ? 'ok' : 'accent'}
              valueText={
                k.progressTotal > 0
                  ? `${String(k.progressDone)} / ${String(k.progressTotal)}`
                  : t(`tasks.states.${k.state}`)
              }
            />
            {k.stage && <p className={s.stage}>{k.stage}</p>}
          </div>
          {k.error && (
            <Notice tone="danger" alert title={t('tasks.error')}>
              {k.error}
            </Notice>
          )}
        </Card>

        <Card title={t('tasks.info')}>
          <dl className={s.facts}>
            <div>
              <dt>{t('tasks.priority')}</dt>
              <dd>{t(`dashboard.priority.${k.priority}`)}</dd>
            </div>
            <div>
              <dt>{t('tasks.created')}</dt>
              <dd>{when(k.createdAt)}</dd>
            </div>
            <div>
              <dt>{t('tasks.started')}</dt>
              <dd>{when(k.startedAt)}</dd>
            </div>
            <div>
              <dt>{t('tasks.ended')}</dt>
              <dd>{when(k.endedAt)}</dd>
            </div>
            <div>
              <dt>{t('tasks.id')}</dt>
              <dd className="mono">{k.id}</dd>
            </div>
          </dl>
        </Card>

        {k.resultJson && (
          <Card title={t('tasks.result')}>
            <pre className={s.result} tabIndex={0} aria-label={t('tasks.result')}>
              {k.resultJson}
            </pre>
          </Card>
        )}
      </div>
    </>
  )
}
