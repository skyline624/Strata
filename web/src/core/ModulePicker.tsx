import { useTranslation } from 'react-i18next'
import type { EngineManifestInfo, HostInfo, ModuleInfo } from '../api/types'
import { Badge } from '../ui/Badge'
import { Checkbox } from '../ui/Fields'
import { formatMib } from '../ui/format'
import { Notice } from '../ui/Notice'
import { fitModule, type FitIssue } from './setup/diagnostics'
import s from './ModulePicker.module.css'

interface ModulePickerProps {
  modules: ModuleInfo[]
  engines: EngineManifestInfo[]
  host: HostInfo | undefined
  selected: ReadonlySet<string>
  onToggle: (id: string, on: boolean) => void
}

/** Module choice with what each one asks of the host, and a warning when the host falls short. */
export function ModulePicker({ modules, engines, host, selected, onToggle }: ModulePickerProps) {
  const { t, i18n } = useTranslation()
  const lang = i18n.language

  return (
    <ul className={s.list}>
      {modules.map((m) => {
        const own = engines.filter((e) => e.module === m.id)
        const fit = host ? fitModule(host, own) : null
        const name = t(`modules.${m.id}.name`, { defaultValue: m.id })
        const checked = selected.has(m.id)
        const descId = `module-${m.id}-desc`
        return (
          <li key={m.id} className={s.item} data-selected={checked}>
            <Checkbox
              label={name}
              description={<span id={descId}>{t(`modules.${m.id}.desc`, { defaultValue: '' })}</span>}
              checked={checked}
              onChange={(e) => {
                onToggle(m.id, e.target.checked)
              }}
            />
            {own.length === 0 ? (
              <p className={s.none}>{t('modules.noEngine')}</p>
            ) : (
              <table className={s.req}>
                <caption className="sr-only">{t('modules.requirements', { name })}</caption>
                <thead>
                  <tr>
                    <th scope="col">{t('modules.engine')}</th>
                    <th scope="col">{t('modules.gpus')}</th>
                    <th scope="col">{t('modules.vram')}</th>
                    <th scope="col">{t('modules.ram')}</th>
                    <th scope="col">
                      <span className="sr-only">{t('modules.fit')}</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {own.map((e, idx) => {
                    const r = e.requirements
                    const issues = fit?.engines[idx]?.issues ?? []
                    return (
                      <tr key={e.id}>
                        <th scope="row" className="mono">
                          {e.id}
                        </th>
                        <td>{r.gpus.min === r.gpus.max ? r.gpus.min : `${String(r.gpus.min)}–${String(r.gpus.max)}`}</td>
                        <td>{r.vramMibPerGpu > 0 ? formatMib(r.vramMibPerGpu, lang) : '—'}</td>
                        <td>{formatMib(r.hostRamMib, lang)}</td>
                        <td>
                          {fit &&
                            (issues.length === 0 ? (
                              <Badge tone="ok">{t('modules.fits')}</Badge>
                            ) : (
                              <Badge tone="warn">{t('modules.tooSmall')}</Badge>
                            ))}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            )}
            {fit && fit.status !== 'ok' && fit.status !== 'unknown' && (
              <Notice tone="warn" title={t(`modules.fit_${fit.status}`)}>
                {Array.from(new Set(fit.engines.flatMap((f) => f.issues)))
                  .map((i: FitIssue) => t(`modules.issue_${i}`))
                  .join(' ')}
              </Notice>
            )}
          </li>
        )
      })}
    </ul>
  )
}
