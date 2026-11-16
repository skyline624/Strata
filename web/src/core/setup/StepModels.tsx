import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useAcceptLicense, useDownloadModel, useModels, useModules } from '../../api/queries'
import type { ModelInfo } from '../../api/types'
import { Button } from '../../ui/Button'
import { Checkbox } from '../../ui/Fields'
import { formatBytes } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { ModelStatus } from '../ModelStatus'
import { isBusy } from '../modelState'
import { StepNav } from './StepNav'
import s from './Setup.module.css'

function ModelRow({ model }: { model: ModelInfo }) {
  const { t, i18n } = useTranslation()
  const accept = useAcceptLicense()
  const download = useDownloadModel()
  const name = `${model.engineId} / ${model.modelId}`
  const failure = accept.error ?? download.error

  return (
    <li className={s.model}>
      <div className={s.modelHead}>
        <div>
          <strong className="mono">{name}</strong>
          <span className={s.muted}> · {formatBytes(model.bytes, i18n.language)}</span>
        </div>
        <ModelStatus model={model} />
      </div>

      <Checkbox
        label={
          model.licenseUrl ? (
            <>
              {t('setup.models.accept')}{' '}
              <a href={model.licenseUrl} target="_blank" rel="noreferrer">
                {model.licenseId}
                <span className="sr-only"> {t('common.newTab')}</span>
              </a>
            </>
          ) : (
            t('setup.models.acceptNamed', { license: model.licenseId })
          )
        }
        checked={model.licenseAccepted || accept.isPending}
        disabled={model.licenseAccepted || accept.isPending}
        onChange={() => {
          accept.mutate(model)
        }}
      />

      {model.state === 'Failed' && model.error && (
        <Notice tone="danger" alert title={t('models.failed')}>
          {model.error}
        </Notice>
      )}
      {failure && (
        <Notice tone="danger" alert>
          {errorMessage(failure, t('common.saveFailed'))}
        </Notice>
      )}

      {(model.state === 'None' || model.state === 'Failed') && (
        <div>
          <Button
            icon="download"
            variant={model.state === 'Failed' ? 'secondary' : 'primary'}
            disabled={!model.licenseAccepted}
            loading={download.isPending}
            onClick={() => {
              download.mutate(model)
            }}
          >
            {model.state === 'Failed' ? t('common.retry') : t('setup.models.download')}
          </Button>
        </div>
      )}
    </li>
  )
}

export function StepModels({ onBack, onNext }: { onBack: () => void; onNext: () => void }) {
  const { t } = useTranslation()
  const models = useModels()
  const modules = useModules()

  if (models.isPending || modules.isPending) return <SkeletonRows count={3} label={t('common.loading')} />
  if (models.isError || modules.isError) {
    return (
      <div className={s.stack}>
        <Notice tone="danger" alert>
          {t('common.brainUnreachableHelp')}
        </Notice>
        <StepNav onBack={onBack} />
      </div>
    )
  }

  const enabled = new Set(modules.data.filter((m) => m.enabled).map((m) => m.id))
  const items = models.data.items.filter((m) => enabled.has(m.module))
  const ready = items.filter((m) => m.state === 'Ready').length
  const busy = items.some((m) => isBusy(m.state))
  const allReady = ready === items.length

  return (
    <div className={s.stack}>
      <p>{t('setup.models.intro')}</p>
      {items.length === 0 ? (
        <Notice tone="info">{t('setup.models.empty')}</Notice>
      ) : (
        <ul className={s.models}>
          {items.map((m) => (
            <ModelRow key={`${m.engineId}/${m.modelId}`} model={m} />
          ))}
        </ul>
      )}
      <p className={s.muted} aria-live="polite">
        {t('setup.models.summary', { ready, total: items.length })}
      </p>
      {!allReady && !busy && items.length > 0 && <Notice tone="warn">{t('setup.models.notAllReady')}</Notice>}
      <StepNav onBack={onBack} onNext={onNext} nextDisabled={busy} />
    </div>
  )
}
