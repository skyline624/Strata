import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useEngines, useHost, useModules, useSetModules } from '../../api/queries'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { ModulePicker } from '../ModulePicker'
import { StepNav } from './StepNav'
import s from './Setup.module.css'

export function StepModules({ onBack, onNext }: { onBack: () => void; onNext: () => void }) {
  const { t } = useTranslation()
  const modules = useModules()
  const engines = useEngines()
  const host = useHost()
  const save = useSetModules()
  // null until the user touches a box: until then, show what the server has.
  const [picked, setPicked] = useState<ReadonlySet<string> | null>(null)

  if (modules.isPending || engines.isPending) return <SkeletonRows count={3} label={t('common.loading')} />
  if (modules.isError || engines.isError) {
    return (
      <div className={s.stack}>
        <Notice tone="danger" alert>
          {t('common.brainUnreachableHelp')}
        </Notice>
        <StepNav onBack={onBack} />
      </div>
    )
  }

  const selected = picked ?? new Set(modules.data.filter((m) => m.enabled).map((m) => m.id))

  const toggle = (id: string, on: boolean) => {
    const next = new Set(selected)
    if (on) next.add(id)
    else next.delete(id)
    setPicked(next)
  }

  return (
    <div className={s.stack}>
      <p>{t('setup.modules.intro')}</p>
      <ModulePicker
        modules={modules.data}
        engines={engines.data}
        host={host.data}
        selected={selected}
        onToggle={toggle}
      />
      {save.isError && (
        <Notice tone="danger" alert>
          {errorMessage(save.error, t('common.saveFailed'))}
        </Notice>
      )}
      {selected.size === 0 && <Notice tone="warn">{t('setup.modules.none')}</Notice>}
      <StepNav
        onBack={onBack}
        nextDisabled={selected.size === 0}
        nextLoading={save.isPending}
        onNext={() => {
          save.mutate([...selected], { onSuccess: onNext })
        }}
      />
    </div>
  )
}
