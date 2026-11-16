import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import s from './Setup.module.css'

interface StepNavProps {
  onBack?: (() => void) | undefined
  onNext?: (() => void) | undefined
  nextLabel?: string
  nextDisabled?: boolean
  nextLoading?: boolean
  /** Submit the surrounding form instead of calling onNext. */
  submit?: boolean
}

export function StepNav({ onBack, onNext, nextLabel, nextDisabled, nextLoading, submit }: StepNavProps) {
  const { t } = useTranslation()
  return (
    <div className={s.nav}>
      {onBack ? (
        <Button variant="ghost" icon="back" onClick={onBack}>
          {t('setup.back')}
        </Button>
      ) : (
        <span />
      )}
      <Button
        variant="primary"
        type={submit ? 'submit' : 'button'}
        {...(onNext ? { onClick: onNext } : {})}
        disabled={nextDisabled === true}
        loading={nextLoading === true}
      >
        {nextLabel ?? t('setup.next')}
      </Button>
    </div>
  )
}
