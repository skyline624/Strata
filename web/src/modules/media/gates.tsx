import { useTranslation } from 'react-i18next'
import { useEngines, useScheduler } from '../../api/queries'
import { formatMib } from '../../ui/format'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'

/** "GPUs free: start now" or "N tasks ahead of you", from the scheduler snapshot. */
export function GpuNote({ engineId }: { engineId: string | undefined }) {
  const { t, i18n } = useTranslation()
  const scheduler = useScheduler()
  const engine = useEngines().data?.find((e) => e.id === engineId)
  if (!scheduler.data) return null
  const ahead = scheduler.data.queue.length
  if (ahead > 0) {
    return (
      <Notice tone="warn" title={t('studio.gpu.ahead', { count: ahead })}>
        {t('studio.gpu.aheadHelp')}
      </Notice>
    )
  }
  const need = engine
    ? t('studio.gpu.need', { count: engine.requirements.gpus.min, vram: formatMib(engine.requirements.vramMibPerGpu, i18n.language) })
    : ''
  return (
    <Notice tone="ok" title={t('studio.gpu.free')}>
      <Icon name="cpu" size={14} /> {need} {t('studio.gpu.startNow')}
    </Notice>
  )
}
