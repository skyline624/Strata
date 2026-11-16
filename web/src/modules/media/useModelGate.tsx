import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { errorMessage } from '../../api/client'
import { useAcceptLicense, useModels } from '../../api/queries'
import type { ModelInfo } from '../../api/types'
import { Checkbox } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import s from './Studio.module.css'

/**
 * What stands between the user and "Generate" for one model: its licence (accepted once per account,
 * through the existing models API) and its weights (downloaded from the admin console).
 */
export function useModelGate(engineId: string | undefined, modelId: string | undefined): { blocked: boolean; node: ReactNode } {
  const { t } = useTranslation()
  const models = useModels()
  const accept = useAcceptLicense()
  const model: ModelInfo | undefined = models.data?.items.find((m) => m.engineId === engineId && m.modelId === modelId)
  if (!model) return { blocked: false, node: null }

  const needLicense = !model.licenseAccepted
  const needWeights = model.state !== 'Ready'
  const node = (
    <>
      {needWeights && (
        <Notice tone="warn" title={t('studio.gate.weightsTitle')}>
          {t('studio.gate.weights')} <Link to="/admin/models">{t('studio.gate.weightsLink')}</Link>
        </Notice>
      )}
      {needLicense && (
        <div className={s.stack}>
          <Checkbox
            label={t('studio.gate.accept', { license: model.licenseId })}
            description={
              <>
                {t('studio.gate.acceptHint')}{' '}
                {model.licenseUrl && (
                  <a href={model.licenseUrl} target="_blank" rel="noreferrer">
                    {t('studio.gate.read')}
                    <span className="sr-only"> {t('common.newTab')}</span>
                  </a>
                )}
              </>
            }
            checked={accept.isPending}
            disabled={accept.isPending}
            onChange={() => {
              accept.mutate({ engineId: model.engineId, modelId: model.modelId })
            }}
          />
          {accept.isError && (
            <Notice tone="danger" alert>
              {errorMessage(accept.error, t('common.saveFailed'))}
            </Notice>
          )}
        </div>
      )}
    </>
  )
  return { blocked: needLicense || needWeights, node: needLicense || needWeights ? node : null }
}
