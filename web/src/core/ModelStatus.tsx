import { useTranslation } from 'react-i18next'
import { modelEventsUrl, useModelPatch } from '../api/queries'
import { useEventStream } from '../api/sse'
import type { ModelInfo, ModelState } from '../api/types'
import { Badge, type Tone } from '../ui/Badge'
import { formatBytes } from '../ui/format'
import { Progress } from '../ui/Progress'
import { isBusy } from './modelState'

const TONES: Record<ModelState, Tone> = {
  None: 'neutral',
  Pending: 'accent',
  Downloading: 'accent',
  Verifying: 'accent',
  Ready: 'ok',
  Failed: 'danger',
}

/** State badge; while a download runs, a progress bar fed by the SSE stream. */
export function ModelStatus({ model }: { model: ModelInfo }) {
  const { t, i18n } = useTranslation()
  const patch = useModelPatch()
  useEventStream<ModelInfo>(isBusy(model.state) ? modelEventsUrl(model) : null, patch)

  if (isBusy(model.state) && model.state !== 'Pending') {
    return (
      <div style={{ flex: '1 1 14rem', minWidth: '12rem' }}>
      <Progress
        label={t('models.progressLabel', { id: model.modelId })}
        tone={model.state === 'Verifying' ? 'neutral' : 'accent'}
        value={model.downloadedBytes}
        max={model.bytes}
        valueText={`${t(`models.state.${model.state}`)} · ${formatBytes(model.downloadedBytes, i18n.language)} / ${formatBytes(model.bytes, i18n.language)}`}
      />
      </div>
    )
  }
  return <Badge tone={TONES[model.state]}>{t(`models.state.${model.state}`)}</Badge>
}
