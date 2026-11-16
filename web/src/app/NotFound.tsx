import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { EmptyState } from '../ui/EmptyState'

export function NotFound() {
  const { t } = useTranslation()
  return (
    <EmptyState icon="info" title={t('common.notFound')} action={<Link to="/">{t('common.backHome')}</Link>}>
      {t('common.notFoundHelp')}
    </EmptyState>
  )
}
