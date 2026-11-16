import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { useActivateProfile, useHost, useProfiles, useScheduler, useSchedulerLive } from '../../api/queries'
import { useToast } from '../../ui/Toast'
import { errorMessage } from '../../api/client'
import { Notice } from '../../ui/Notice'
import { PageHeader } from '../../ui/PageHeader'
import { hasUnfinishedSetup } from '../setup/progress'
import { EnginesCard } from './EnginesCard'
import { GpuCard } from './GpuCard'
import { QueueCard } from './QueueCard'
import s from './Dashboard.module.css'

function ProfileSwitch() {
  const { t } = useTranslation()
  const profiles = useProfiles()
  const activate = useActivateProfile()
  const toast = useToast()

  if (!profiles.data || profiles.data.length === 0) return null
  return (
    <div className={s.profile}>
      <span id="profile-label" className={s.profileLabel}>
        {t('dashboard.profile')}
      </span>
      <div className={s.seg} role="radiogroup" aria-labelledby="profile-label">
        {profiles.data.map((p) => (
          <button
            key={p.name}
            type="button"
            role="radio"
            aria-checked={p.active}
            className={s.segBtn}
            disabled={activate.isPending}
            onClick={() => {
              if (!p.active)
                activate.mutate(p.name, {
                  onSuccess: () => {
                    toast.show(t('dashboard.profileActivated', { name: p.name }), 'ok')
                  },
                  onError: (e) => {
                    toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
                  },
                })
            }}
          >
            {p.name}
          </button>
        ))}
      </div>
    </div>
  )
}

export function DashboardPage() {
  const { t } = useTranslation()
  const host = useHost(5000)
  const scheduler = useScheduler()
  const live = useSchedulerLive()

  return (
    <>
      <PageHeader
        title={t('dashboard.title')}
        description={t('dashboard.subtitle')}
        actions={
          <>
            <span className={s.live} data-status={live}>
              <span className={s.liveDot} aria-hidden="true" />
              {t(`dashboard.live_${live}`)}
            </span>
            <ProfileSwitch />
          </>
        }
      />

      {hasUnfinishedSetup() && (
        <div className={s.banner}>
          <Notice tone="info" title={t('dashboard.setupUnfinished')}>
            <Link to="/setup">{t('dashboard.setupResume')}</Link>
          </Notice>
        </div>
      )}

      <div className={s.grid}>
        <div className={s.full}>
          <GpuCard host={host} scheduler={scheduler.data} />
        </div>
        <EnginesCard scheduler={scheduler} />
        <QueueCard scheduler={scheduler} />
      </div>
    </>
  )
}
