import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useModels } from '../../api/queries'
import { Card } from '../../ui/Card'
import { EmptyState } from '../../ui/EmptyState'
import { formatBytes } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { SkeletonRows } from '../../ui/Skeleton'
import { Table } from '../../ui/Table'
import { ModelStatus } from '../ModelStatus'
import s from './Admin.module.css'

export function ModelsAdminPage() {
  const { t, i18n } = useTranslation()
  const models = useModels()
  const lang = i18n.language

  if (models.isPending) return <SkeletonRows count={3} label={t('common.loading')} />
  if (models.isError) {
    return (
      <Notice tone="danger" alert>
        {errorMessage(models.error, t('common.brainUnreachableHelp'))}
      </Notice>
    )
  }
  const { items, disk } = models.data

  return (
    <>
      <Card title={t('modelsAdmin.disk')}>
        <div className={s.disk}>
          <Progress
            label={t('modelsAdmin.disk')}
            value={disk.usedBytes}
            max={disk.usedBytes + disk.freeBytes}
            tone={disk.freeBytes < disk.totalBytes * 0.1 ? 'warn' : 'accent'}
            valueText={t('modelsAdmin.diskUse', {
              used: formatBytes(disk.usedBytes, lang),
              free: formatBytes(disk.freeBytes, lang),
            })}
          />
          <span className={`${s.muted} mono`}>{disk.modelsDir}</span>
        </div>
      </Card>

      <Card title={t('modelsAdmin.title')} flush>
        {items.length === 0 ? (
          <EmptyState icon="disk" title={t('modelsAdmin.empty')}>
            {t('modelsAdmin.emptyHelp')}
          </EmptyState>
        ) : (
          <Table label={t('modelsAdmin.title')}>
            <thead>
              <tr>
                <th scope="col">{t('modelsAdmin.model')}</th>
                <th scope="col">{t('modelsAdmin.module')}</th>
                <th scope="col" data-num>
                  {t('modelsAdmin.size')}
                </th>
                <th scope="col">{t('modelsAdmin.state')}</th>
              </tr>
            </thead>
            <tbody>
              {items.map((m) => (
                <tr key={`${m.engineId}/${m.modelId}`}>
                  <th scope="row" className="mono">
                    {m.engineId} / {m.modelId}
                  </th>
                  <td>{t(`modules.${m.module}.name`, { defaultValue: m.module })}</td>
                  <td data-num>{formatBytes(m.bytes, lang)}</td>
                  <td>
                    <ModelStatus model={m} />
                  </td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
    </>
  )
}
