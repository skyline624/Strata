import type { UseQueryResult } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import type { InstanceState, SchedulerSnapshot } from '../../api/types'
import { Badge, type Tone } from '../../ui/Badge'
import { Card } from '../../ui/Card'
import { EmptyState } from '../../ui/EmptyState'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import s from './Dashboard.module.css'

const TONES: Record<InstanceState, Tone> = {
  Starting: 'accent',
  Ready: 'ok',
  Busy: 'accent',
  Stopping: 'warn',
  Failed: 'danger',
  Exited: 'neutral',
}

export function EnginesCard({ scheduler }: { scheduler: UseQueryResult<SchedulerSnapshot> }) {
  const { t } = useTranslation()

  return (
    <Card title={t('dashboard.engines')} flush className={s.engines}>
      {scheduler.isPending ? (
        <SkeletonRows count={2} label={t('common.loading')} />
      ) : scheduler.isError ? (
        <div className={s.pad}>
          <Notice tone="danger" alert>
            {t('common.brainUnreachableHelp')}
          </Notice>
        </div>
      ) : scheduler.data.instances.length === 0 ? (
        <EmptyState icon="cpu" title={t('dashboard.noEngine')}>
          {t('dashboard.noEngineHelp')}
        </EmptyState>
      ) : (
        <Table label={t('dashboard.engines')}>
          <thead>
            <tr>
              <th scope="col">{t('dashboard.engine')}</th>
              <th scope="col">{t('dashboard.state')}</th>
              <th scope="col">{t('dashboard.gpusUsed')}</th>
              <th scope="col">{t('dashboard.log')}</th>
            </tr>
          </thead>
          <tbody>
            {scheduler.data.instances.map((i) => (
              <tr key={i.id}>
                <th scope="row" className="mono">
                  {i.engineId}
                </th>
                <td>
                  <Badge tone={TONES[i.state]}>{t(`dashboard.instance.${i.state}`)}</Badge>
                  {i.state === 'Failed' && typeof i.exitCode === 'number' && (
                    <span className={s.muted}> {t('dashboard.exitCode', { code: i.exitCode })}</span>
                  )}
                </td>
                <td className="mono">{i.gpuIndexes.length > 0 ? i.gpuIndexes.map((g) => `#${String(g)}`).join(' ') : '—'}</td>
                <td>
                  {i.logTail.length > 0 ? (
                    <details className={s.log}>
                      <summary>{t('dashboard.lastLines', { count: Math.min(5, i.logTail.length) })}</summary>
                      <pre tabIndex={0} aria-label={t('dashboard.logOf', { engine: i.engineId })}>
                        {i.logTail.slice(-12).join('\n')}
                      </pre>
                    </details>
                  ) : (
                    <span className={s.muted}>—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
    </Card>
  )
}
