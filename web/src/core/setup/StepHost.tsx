import { useTranslation } from 'react-i18next'
import { useHost } from '../../api/queries'
import type { GpuInfo } from '../../api/types'
import { Button } from '../../ui/Button'
import { formatMib } from '../../ui/format'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { SkeletonRows } from '../../ui/Skeleton'
import { diagnoseHost, type Level } from './diagnostics'
import { StepNav } from './StepNav'
import s from './Setup.module.css'

const LEVEL_ICON = { ok: 'check', warn: 'warn', fail: 'x' } as const

export function StepHost({ onBack, onNext }: { onBack: () => void; onNext: () => void }) {
  const { t, i18n } = useTranslation()
  const host = useHost()
  const lang = i18n.language

  if (host.isPending) return <SkeletonRows count={4} label={t('common.loading')} />
  if (host.isError) {
    return (
      <div className={s.stack}>
        <Notice tone="danger" alert title={t('setup.host.failed')}>
          {t('common.brainUnreachableHelp')}
        </Notice>
        <div>
          <Button onClick={() => void host.refetch()}>{t('common.retry')}</Button>
        </div>
        <StepNav onBack={onBack} onNext={onNext} />
      </div>
    )
  }

  const h = host.data
  const diags = diagnoseHost(h)
  const worst: Level = diags.some((d) => d.level === 'fail') ? 'fail' : diags.some((d) => d.level === 'warn') ? 'warn' : 'ok'

  return (
    <div className={s.stack}>
      <p>{t('setup.host.intro')}</p>

      <ul className={s.diags} aria-label={t('setup.host.diagnostics')}>
        {diags.map((d) => (
          <li key={d.id} className={`${s.diag} ${s[`diag_${d.level}`]}`}>
            <Icon name={LEVEL_ICON[d.level]} size={18} />
            <div>
              <strong>{t(`setup.host.diag.${d.id}.${d.level}.title`, d.params)}</strong>
              <p>{t(`setup.host.diag.${d.id}.${d.level}.help`, d.params)}</p>
            </div>
          </li>
        ))}
      </ul>

      <dl className={s.facts}>
        <div>
          <dt>{t('setup.host.os')}</dt>
          <dd>{h.osDescription}</dd>
        </div>
        <div>
          <dt>{t('setup.host.cpu')}</dt>
          <dd>{t('setup.host.cores', { count: h.cpuCores })}</dd>
        </div>
        <div>
          <dt>{t('setup.host.ram')}</dt>
          <dd>
            <Progress
              label={t('setup.host.ram')}
              value={h.ramTotalMib - h.ramAvailableMib}
              max={h.ramTotalMib}
              valueText={t('setup.host.ramUse', {
                used: formatMib(h.ramTotalMib - h.ramAvailableMib, lang),
                total: formatMib(h.ramTotalMib, lang),
              })}
            />
          </dd>
        </div>
      </dl>

      {h.gpus.length > 0 && (
        <div>
          <h3 className={s.sub}>{t('setup.host.gpus')}</h3>
          <ul className={s.gpus}>
            {h.gpus.map((g: GpuInfo) => (
              <li key={g.uuid}>
                <span className={s.gpuName}>
                  <span className="mono">#{g.index}</span> {g.name}
                </span>
                <span className={s.gpuMeta}>
                  {formatMib(g.vramTotalMib, lang)} · {g.temperatureC} °C · CC {g.computeCapability}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div>
        <Button
          icon="refresh"
          loading={host.isFetching}
          onClick={() => void host.refetch()}
        >
          {t('setup.host.rescan')}
        </Button>
      </div>

      {worst === 'fail' && <Notice tone="warn">{t('setup.host.continueAnyway')}</Notice>}
      <StepNav onBack={onBack} onNext={onNext} />
    </div>
  )
}
