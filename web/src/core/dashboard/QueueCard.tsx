import type { UseQueryResult } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import type { SchedulerSnapshot } from '../../api/types'
import { Badge } from '../../ui/Badge'
import { Card } from '../../ui/Card'
import { EmptyState } from '../../ui/EmptyState'
import { formatDateTime } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import s from './Dashboard.module.css'

export function QueueCard({ scheduler }: { scheduler: UseQueryResult<SchedulerSnapshot> }) {
  const { t, i18n } = useTranslation()
  const count = scheduler.data?.queue.length ?? 0

  return (
    <Card
      title={t('dashboard.queue')}
      actions={count > 0 ? <Badge tone="accent">{count}</Badge> : undefined}
    >
      {scheduler.isPending ? (
        <SkeletonRows count={2} label={t('common.loading')} />
      ) : scheduler.isError ? (
        <Notice tone="danger" alert>
          {t('common.brainUnreachableHelp')}
        </Notice>
      ) : count === 0 ? (
        <EmptyState icon="layers" title={t('dashboard.queueEmpty')}>
          {t('dashboard.queueEmptyHelp')}
        </EmptyState>
      ) : (
        <ol className={s.queue} aria-live="polite">
          {scheduler.data.queue.map((q, i) => (
            <li key={q.id}>
              <span className={s.queuePos}>{i + 1}</span>
              <div>
                <strong>{t(`modules.${q.module}.name`, { defaultValue: q.module })}</strong>
                {q.engineId && <span className="mono"> {q.engineId}</span>}
                <div className={s.muted}>
                  {t(`dashboard.priority.${q.priority}`)} · {formatDateTime(q.waitingSince, i18n.language)}
                  {q.reason ? ` · ${q.reason}` : ''}
                </div>
              </div>
            </li>
          ))}
        </ol>
      )}
    </Card>
  )
}
