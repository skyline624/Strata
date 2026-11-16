import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ApiError } from '../../api/client'
import { useModules, useSelftest } from '../../api/queries'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { StepNav } from './StepNav'
import s from './Setup.module.css'

type Outcome = { ok: boolean; detail: string }

export function StepTest({ onBack, onFinish }: { onBack: () => void; onFinish: () => void }) {
  const { t } = useTranslation()
  const modules = useModules()
  const selftest = useSelftest()
  const [results, setResults] = useState<Record<string, Outcome>>({})
  const [running, setRunning] = useState<string | null>(null)

  if (modules.isPending) return <SkeletonRows count={2} label={t('common.loading')} />
  if (modules.isError) return <Notice tone="danger" alert>{t('common.brainUnreachableHelp')}</Notice>

  const enabled = modules.data.filter((m) => m.enabled)

  const run = async (id: string) => {
    setRunning(id)
    let outcome: Outcome
    try {
      const r = await selftest.mutateAsync(id)
      outcome = { ok: r.ok, detail: r.detail ?? '' }
    } catch (e) {
      outcome = { ok: false, detail: e instanceof ApiError ? e.message : t('common.brainUnreachable') }
    }
    setResults((prev) => ({ ...prev, [id]: outcome }))
    setRunning(null)
  }

  const runAll = async () => {
    for (const m of enabled) await run(m.id)
  }

  const allOk = enabled.length > 0 && enabled.every((m) => results[m.id]?.ok)

  return (
    <div className={s.stack}>
      <p>{t('setup.test.intro')}</p>
      <ul className={s.tests}>
        {enabled.map((m) => {
          const r = results[m.id]
          const name = t(`modules.${m.id}.name`, { defaultValue: m.id })
          return (
            <li key={m.id} className={s.test}>
              <span className={`${s.testMark} ${r ? (r.ok ? s.markOk : s.markFail) : ''}`}>
                {r ? <Icon name={r.ok ? 'check' : 'x'} size={18} /> : <Icon name="clock" size={18} />}
              </span>
              <div className={s.testBody}>
                <strong>{name}</strong>
                <span className={s.muted}>{t(`modules.${m.id}.test`, { defaultValue: t('setup.test.generic') })}</span>
                {r && (
                  <span role="status">
                    <Badge tone={r.ok ? 'ok' : 'danger'}>{r.ok ? t('setup.test.ok') : t('setup.test.fail')}</Badge>
                    {r.detail && <span className={s.detail}> {r.detail}</span>}
                  </span>
                )}
              </div>
              <Button
                size="sm"
                loading={running === m.id}
                disabled={running !== null && running !== m.id}
                onClick={() => void run(m.id)}
              >
                {r ? t('setup.test.rerun') : t('setup.test.run')}
              </Button>
            </li>
          )
        })}
      </ul>
      <div>
        <Button
          icon="play"
          disabled={running !== null}
          onClick={() => void runAll()}
        >
          {t('setup.test.runAll')}
        </Button>
      </div>
      {allOk ? (
        <Notice tone="ok" title={t('setup.test.allOkTitle')}>{t('setup.test.allOk')}</Notice>
      ) : (
        Object.values(results).some((r) => !r.ok) && <Notice tone="warn">{t('setup.test.someFail')}</Notice>
      )}
      <StepNav onBack={onBack} onNext={onFinish} nextLabel={t('setup.finish')} />
    </div>
  )
}
