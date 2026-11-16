import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useEngines, useHost, useInstallEngine, useInstallTask, useModules, useSetModules } from '../../api/queries'
import type { EngineManifestInfo } from '../../api/types'
import { Button } from '../../ui/Button'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { SkeletonRows } from '../../ui/Skeleton'
import { ModulePicker } from '../ModulePicker'
import { StepNav } from './StepNav'
import s from './Setup.module.css'

/** An engine that ships as a manifest only: one button installs it from the release artifact. */
function InstallRow({ engine }: { engine: EngineManifestInfo }) {
  const { t } = useTranslation()
  const install = useInstallEngine()
  const task = useInstallTask(install.data?.taskId)
  const state = task.data?.state
  const running = install.isPending || state === 'Queued' || state === 'Running'
  const failure = state === 'Failed' ? (task.data?.error ?? '') : install.isError ? errorMessage(install.error, t('common.saveFailed')) : null

  return (
    <li className={s.model}>
      <div className={s.modelHead}>
        <strong className="mono">{engine.id}</strong>
        <span className={s.muted}> · {engine.version}</span>
      </div>
      {running && task.data ? (
        <Progress
          label={t('setup.modules.installing', { id: engine.id })}
          tone="accent"
          value={task.data.progressDone}
          max={task.data.progressTotal}
          valueText={task.data.stage ?? t('setup.modules.installing', { id: engine.id })}
        />
      ) : (
        <Button icon="download" loading={install.isPending} onClick={() => { install.mutate(engine.id) }}>
          {failure === null ? t('setup.modules.install') : t('common.retry')}
        </Button>
      )}
      {failure !== null && (
        <Notice tone="danger" alert>
          {failure}
        </Notice>
      )}
    </li>
  )
}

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

  const toInstall = engines.data.filter((e) => !e.installed && selected.has(e.module))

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
      {toInstall.length > 0 && (
        <>
          <Notice tone="info">{t('setup.modules.installIntro')}</Notice>
          <ul className={s.models}>
            {toInstall.map((e) => (
              <InstallRow key={e.id} engine={e} />
            ))}
          </ul>
        </>
      )}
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
