import { useEffect, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import { hhmm } from './util'
import { KeyValue } from './kit'
import s from './Studio.module.css'

interface Props {
  /** `id` of the form the Generate buttons submit. */
  formId: string
  frame: { w: number; h: number; label: string; sub: string }
  rows: [string, ReactNode][]
  /** Estimate, shown big ("≈ 5 min") and as a finishing time. */
  estimate: { text: string; minutes: number }
  gpuNote: ReactNode
  gate: ReactNode
  cta: string
  disabled: boolean
  hint: string
  savedAt: Date | null
}

/** Current time, refreshed every 30 s (the "ready around" estimate moves with it). */
function useNow(): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const id = setInterval(() => { setNow(Date.now()) }, 30_000)
    return () => { clearInterval(id) }
  }, [])
  return now
}

/** Sticky summary at the right of the form (a fixed bar on phones) with the Generate button. */
export function LaunchCard({ formId, frame, rows, estimate, gpuNote, gate, cta, disabled, hint, savedAt }: Props) {
  const { t, i18n } = useTranslation()
  const now = useNow()
  const end = new Date(now + estimate.minutes * 60_000)
  return (
    <>
      <aside className={`${s.card} ${s.launch}`} aria-labelledby="launch-title">
        <h2 id="launch-title">{t('studio.summary.title')}</h2>
        <div className={s.frame}>
          <div className={s.frameBox} style={{ aspectRatio: `${String(frame.w)}/${String(frame.h)}` }} />
          <div>
            <b>{frame.label}</b>
            <p className={s.hint}>{frame.sub}</p>
          </div>
        </div>
        <KeyValue rows={rows} />
        <div className={s.est}>
          <div>
            <span className={s.muted} style={{ fontSize: 'var(--text-sm)' }}>
              {t('studio.summary.estimate')}
            </span>
            <small>{t('studio.summary.readyAt', { time: hhmm(end, i18n.language) })}</small>
          </div>
          <span className={s.estBig}>{estimate.text}</span>
        </div>
        {gpuNote}
        {gate}
        <div className={s.goDesktop}>
          <Button type="submit" form={formId} variant="primary" size="lg" block icon="sparkle" disabled={disabled}>
            {cta}
          </Button>
        </div>
        {hint && <p className={`${s.hint} ${s.goDesktop}`}>{hint}</p>}
        {savedAt && (
          <p className={s.saved}>
            <Icon name="check" size={14} />
            {t('studio.summary.saved', { time: hhmm(savedAt, i18n.language) })}
          </p>
        )}
      </aside>
      <div className={s.mbarSpacer} />
      <div className={s.mbar}>
        <div className={s.mbarText}>
          <span className={s.muted}>{t('studio.summary.estimate')}</span>
          <b>{estimate.text}</b>
        </div>
        <Button type="submit" form={formId} variant="primary" size="lg" icon="sparkle" disabled={disabled}>
          {t('studio.summary.go')}
        </Button>
      </div>
    </>
  )
}
