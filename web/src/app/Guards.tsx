import { useTranslation } from 'react-i18next'
import { Navigate, Outlet, useLocation } from 'react-router'
import { useMe, useSetupState } from '../api/queries'
import { Skeleton } from '../ui/Skeleton'
import { Notice } from '../ui/Notice'
import { Button } from '../ui/Button'

function Loading() {
  const { t } = useTranslation()
  return (
    <div role="status" aria-label={t('common.loading')} style={{ padding: 'var(--space-6)', display: 'grid', gap: 'var(--space-3)' }}>
      <Skeleton height="2rem" width="40%" />
      <Skeleton height="8rem" />
    </div>
  )
}

/** Signed-in users only. A fresh install is sent to the setup wizard. */
export function RequireAuth() {
  const { t } = useTranslation()
  const location = useLocation()
  const setup = useSetupState()
  const me = useMe()

  if (setup.isPending || me.isPending) return <Loading />
  if (setup.isError || me.isError) {
    return (
      <div style={{ padding: 'var(--space-6)', display: 'grid', gap: 'var(--space-3)', maxWidth: '32rem' }}>
        <Notice tone="danger" alert title={t('common.brainUnreachable')}>
          {t('common.brainUnreachableHelp')}
        </Notice>
        <div>
          <Button
            onClick={() => {
              void setup.refetch()
              void me.refetch()
            }}
          >
            {t('common.retry')}
          </Button>
        </div>
      </div>
    )
  }
  if (setup.data.needsAdmin) return <Navigate to="/setup" replace />
  if (!me.data) return <Navigate to="/login" replace state={{ from: location.pathname }} />
  return <Outlet />
}

export function RequireAdmin() {
  const { t } = useTranslation()
  const me = useMe()
  if (me.data?.role !== 'Admin') {
    return <Notice tone="warn" title={t('admin.forbiddenTitle')}>{t('admin.forbidden')}</Notice>
  }
  return <Outlet />
}
