import type { UseQueryResult } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import type { HostInfo, SchedulerSnapshot } from '../../api/types'
import { Badge, type Tone } from '../../ui/Badge'
import { Card } from '../../ui/Card'
import { EmptyState } from '../../ui/EmptyState'
import { formatMib } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { SkeletonRows } from '../../ui/Skeleton'
import { HOT_C } from '../setup/diagnostics'
import s from './Dashboard.module.css'

const WARM_C = 75

function tempTone(c: number): Tone {
  return c >= HOT_C ? 'danger' : c >= WARM_C ? 'warn' : 'ok'
}

export function GpuCard({
  host,
  scheduler,
}: {
  host: UseQueryResult<HostInfo>
  scheduler: SchedulerSnapshot | undefined
}) {
  const { t, i18n } = useTranslation()
  const lang = i18n.language

  return (
    <Card title={t('dashboard.gpus')} flush>
      {host.isPending ? (
        <SkeletonRows count={2} label={t('common.loading')} />
      ) : host.isError ? (
        <div className={s.pad}>
          <Notice tone="danger" alert>
            {t('common.brainUnreachableHelp')}
          </Notice>
        </div>
      ) : host.data.gpus.length === 0 ? (
        <EmptyState icon="cpu" title={t('dashboard.noGpu')}>
          {t('dashboard.noGpuHelp')}
        </EmptyState>
      ) : (
        <ul className={s.gpuList}>
          {host.data.gpus.map((g) => {
            const owners = scheduler?.gpus.find((x) => x.index === g.index)?.owners ?? []
            const engines = owners
              .map((id) => scheduler?.instances.find((i) => i.id === id)?.engineId)
              .filter((e): e is string => Boolean(e))
            return (
              <li key={g.uuid} className={s.gpu}>
                <div className={s.gpuId}>
                  <span className={s.gpuIndex}>#{g.index}</span>
                  <span className={s.gpuName}>{g.name}</span>
                </div>
                <div className={s.gpuVram}>
                  <Progress
                    label={t('dashboard.vramOf', { name: g.name })}
                    value={g.vramUsedMib}
                    max={g.vramTotalMib}
                    tone={g.vramUsedMib / g.vramTotalMib > 0.92 ? 'warn' : 'accent'}
                    valueText={`${formatMib(g.vramUsedMib, lang)} / ${formatMib(g.vramTotalMib, lang)}`}
                  />
                </div>
                <div>
                  <Badge tone={tempTone(g.temperatureC)}>
                    {g.temperatureC} °C
                    <span className="sr-only"> {t(`dashboard.temp_${tempTone(g.temperatureC)}`)}</span>
                  </Badge>
                </div>
                <div className={s.gpuOwner}>
                  {engines.length > 0 ? (
                    engines.map((e) => (
                      <Badge key={e} tone="accent">
                        {e}
                      </Badge>
                    ))
                  ) : (
                    <span className={s.muted}>{t('dashboard.free')}</span>
                  )}
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </Card>
  )
}
