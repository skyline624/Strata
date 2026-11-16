import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Navigate, useNavigate } from 'react-router'
import { useMe, useSetupState } from '../../api/queries'
import { AuthLayout } from '../../app/AuthLayout'
import { Icon } from '../../ui/Icon'
import { Skeleton } from '../../ui/Skeleton'
import { getStoredStep, markSetupDone, storeStep } from './progress'
import { StepAdmin } from './StepAdmin'
import { StepHost } from './StepHost'
import { StepModels } from './StepModels'
import { StepModules } from './StepModules'
import { StepTest } from './StepTest'
import s from './Setup.module.css'

const STEPS = ['admin', 'host', 'modules', 'models', 'test'] as const
type StepId = (typeof STEPS)[number]

export function SetupPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const setup = useSetupState()
  const me = useMe()
  const [stored, setStored] = useState(getStoredStep)

  if (setup.isPending || me.isPending) {
    return (
      <AuthLayout wide>
        <Skeleton height="20rem" />
      </AuthLayout>
    )
  }
  // The wizard is public only until the first admin exists.
  if (!setup.data?.needsAdmin && !me.data) return <Navigate to="/login" replace />

  // Without an account the only possible step is the first one; with one, resume where the user left.
  const hasAdmin = !setup.data?.needsAdmin || Boolean(me.data)
  const index = !hasAdmin ? 0 : Math.min(Math.max(stored, 0), STEPS.length - 1)
  const current: StepId = STEPS[index] ?? 'admin'

  const go = (i: number) => {
    const next = Math.min(Math.max(i, 0), STEPS.length - 1)
    storeStep(next)
    setStored(next)
  }

  const finish = () => {
    markSetupDone()
    void navigate('/', { replace: true })
  }

  return (
    <AuthLayout wide>
      <div className={s.layout}>
        <div className={s.intro}>
          <h1>{t('setup.title')}</h1>
          <p>{t('setup.subtitle')}</p>
        </div>

        <nav aria-label={t('setup.stepsLabel')} className={s.steps}>
          <p className={s.stepCount} aria-hidden="true">
            {t('setup.stepOf', { current: index + 1, total: STEPS.length })}
          </p>
          <ol>
            {STEPS.map((id, i) => {
              const state = i < index ? 'done' : i === index ? 'current' : 'todo'
              // Going back is free; going forward only through the Next buttons.
              const canJump = i < index && hasAdmin && i > 0
              const label = t(`setup.steps.${id}`)
              return (
                <li key={id} className={s[`step_${state}`]} aria-current={state === 'current' ? 'step' : undefined}>
                  {canJump ? (
                    <button
                      type="button"
                      className={s.stepBtn}
                      onClick={() => {
                        go(i)
                      }}
                    >
                      <span className={s.stepMark}>
                        <Icon name="check" size={14} />
                      </span>
                      {label}
                    </button>
                  ) : (
                    <span className={s.stepBtn}>
                      <span className={s.stepMark}>
                        {state === 'done' ? <Icon name="check" size={14} /> : i + 1}
                      </span>
                      {label}
                    </span>
                  )}
                </li>
              )
            })}
          </ol>
        </nav>

        <section className={s.panel} aria-labelledby="step-title">
          <h2 id="step-title" tabIndex={-1} key={current}>
            {t(`setup.steps.${current}`)}
          </h2>
          {current === 'admin' && <StepAdmin onNext={() => { go(1) }} />}
          {current === 'host' && <StepHost onBack={() => { go(0) }} onNext={() => { go(2) }} />}
          {current === 'modules' && <StepModules onBack={() => { go(1) }} onNext={() => { go(3) }} />}
          {current === 'models' && <StepModels onBack={() => { go(2) }} onNext={() => { go(4) }} />}
          {current === 'test' && <StepTest onBack={() => { go(3) }} onFinish={finish} />}
        </section>
      </div>
    </AuthLayout>
  )
}
