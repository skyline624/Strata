import type { UseQueryResult } from '@tanstack/react-query'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useMe, useStopInstance } from '../../api/queries'
import type { EngineInstanceInfo, InstanceState, SchedulerSnapshot } from '../../api/types'
import { ConfirmDialog, type Confirm } from '../../modules/audio/ConfirmDialog'
import { Badge, type Tone } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { EmptyState } from '../../ui/EmptyState'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import { useToast } from '../../ui/Toast'
import s from './Dashboard.module.css'

const TONES: Record<InstanceState, Tone> = {
  Starting: 'accent',
  Ready: 'ok',
  Busy: 'accent',
  Stopping: 'warn',
  Failed: 'danger',
  Exited: 'neutral',
  Sleeping: 'neutral',
}

export function EnginesCard({ scheduler }: { scheduler: UseQueryResult<SchedulerSnapshot> }) {
  const { t } = useTranslation()
  const isAdmin = useMe().data?.role === 'Admin'
  const stop = useStopInstance()
  const toast = useToast()
  const [confirm, setConfirm] = useState<Confirm | null>(null)

  const unload = (i: EngineInstanceInfo) => {
    setConfirm({
      title: t('dashboard.unloadTitle', { engine: i.engineId }),
      body: t('dashboard.unloadBody'),
      label: t('dashboard.unload'),
      run: async () => {
        await stop.mutateAsync(i.id)
        toast.show(t('dashboard.unloadRequested', { engine: i.engineId }), 'ok')
      },
    })
  }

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
              {isAdmin && (
                <th scope="col">
                  <span className="sr-only">{t('common.actions')}</span>
                </th>
              )}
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
                  {i.state === 'Stopping' && i.stopReason && (
                    <span className={s.muted}> ({t(`dashboard.stopReason.${i.stopReason}`)})</span>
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
                {isAdmin && (
                  <td>
                    {i.state === 'Ready' && (
                      <Button
                        size="sm"
                        aria-label={t('dashboard.unloadAria', { engine: i.engineId })}
                        onClick={() => {
                          unload(i)
                        }}
                      >
                        {t('dashboard.unload')}
                      </Button>
                    )}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </Table>
      )}
      <ConfirmDialog
        target={confirm}
        onClose={() => {
          setConfirm(null)
        }}
      />
    </Card>
  )
}
