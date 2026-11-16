import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { useModules } from '../api/queries'
import { Card } from '../ui/Card'
import { EmptyState } from '../ui/EmptyState'
import type { IconName } from '../ui/Icon'
import { PageHeader } from '../ui/PageHeader'

/** Page of a module whose real screens arrive in a later phase. */
export function ModulePlaceholder({ id, icon }: { id: string; icon: IconName }) {
  const { t } = useTranslation()
  const modules = useModules()
  const enabled = modules.data?.find((m) => m.id === id)?.enabled
  const name = t(`modules.${id}.name`)
  return (
    <>
      <PageHeader title={name} description={t(`modules.${id}.desc`)} />
      <Card>
        <EmptyState icon={icon} title={t('placeholder.title', { name })}>
          {t('placeholder.body')}
          {enabled === false && (
            <>
              {' '}
              <Link to="/admin/modules">{t('placeholder.enable')}</Link>
            </>
          )}
        </EmptyState>
      </Card>
    </>
  )
}
