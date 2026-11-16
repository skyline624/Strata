import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useEngines, useHost, useModules, useSetModules } from '../../api/queries'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { ModulePicker } from '../ModulePicker'
import s from './Admin.module.css'

export function ModulesPage() {
  const { t } = useTranslation()
  const modules = useModules()
  const engines = useEngines()
  const host = useHost()
  const save = useSetModules()
  const toast = useToast()
  const [picked, setPicked] = useState<ReadonlySet<string> | null>(null)

  if (modules.isPending || engines.isPending) return <SkeletonRows count={3} label={t('common.loading')} />
  if (modules.isError || engines.isError) {
    return (
      <Notice tone="danger" alert>
        {t('common.brainUnreachableHelp')}
      </Notice>
    )
  }

  const current = new Set(modules.data.filter((m) => m.enabled).map((m) => m.id))
  const selected = picked ?? current
  const dirty = picked !== null && (picked.size !== current.size || [...picked].some((id) => !current.has(id)))

  return (
    <>
      <p className={s.muted}>{t('modulesAdmin.intro')}</p>
      <Card title={t('modulesAdmin.title')}>
        <ModulePicker
          modules={modules.data}
          engines={engines.data}
          host={host.data}
          selected={selected}
          onToggle={(id, on) => {
            const next = new Set(selected)
            if (on) next.add(id)
            else next.delete(id)
            setPicked(next)
          }}
        />
      </Card>
      <div className={s.rowActions}>
        <Button
          variant="primary"
          disabled={!dirty}
          loading={save.isPending}
          onClick={() => {
            save.mutate([...selected], {
              onSuccess: () => {
                setPicked(null)
                toast.show(t('common.saved'), 'ok')
              },
              onError: (e) => {
                toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
              },
            })
          }}
        >
          {t('common.save')}
        </Button>
      </div>
    </>
  )
}
