import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Navigate } from 'react-router'
import { errorMessage } from '../../api/client'
import { useMe } from '../../api/queries'
import { Button } from '../../ui/Button'
import { Icon, type IconName } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Skeleton } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { ConfirmDialog, type Confirm } from '../audio/ConfirmDialog'
import { Switch } from '../media/kit'
import s from '../media/Studio.module.css'
import {
  browserState,
  failedEngines,
  llmState,
  searxState,
  torState,
  useSaveSearchSettings,
  useSearchHealth,
  useSearchSettings,
  useTestHealth,
  type SearchHealth,
  type SearchSettings,
} from './api'
import { Pill } from './bits'
import { SearchHeader } from './SearchHeader'
import r from './Search.module.css'

type NumberKey = 'requestsPerMinute' | 'hostIntervalMs'
/** Range and step as the reader types them; `scale` turns the typed value into the stored one (seconds -> milliseconds). */
const FIELDS: Record<NumberKey, { min: number; max: number; step: number; scale: number }> = {
  requestsPerMinute: { min: 1, max: 6000, step: 1, scale: 1 },
  hostIntervalMs: { min: 0, max: 60, step: 0.5, scale: 1000 },
}
const RETENTION = [7, 30, 90, 365, 0]

const shown = (d: SearchSettings, k: NumberKey) => d[k] / FIELDS[k].scale
const validNumber = (d: SearchSettings, k: NumberKey) => {
  const { min, max } = FIELDS[k]
  const v = shown(d, k)
  return Number.isFinite(v) && v >= min && v <= max
}
const hhmm = (d: Date, locale: string) => d.toLocaleTimeString(locale, { hour: '2-digit', minute: '2-digit' })

/** Companion services, how politely the server reads sites, usage limits and retention. Administrators only. */
export function SettingsPage() {
  const { t } = useTranslation()
  const me = useMe()
  const toast = useToast()
  const admin = me.data?.role === 'Admin'
  const settings = useSearchSettings(admin)
  const health = useSearchHealth().data

  useEffect(() => {
    if (me.data && !admin) toast.show(t('search.settings.adminOnly'))
  }, [me.data, admin, toast, t])

  if (me.data && !admin) return <Navigate to="/search/ask" replace />
  return (
    <>
      <SearchHeader title={t('search.settings.title')} lead={t('search.settings.lead')} />
      {settings.data && health ? (
        <SettingsForm saved={settings.data.settings} engines={settings.data.engines} health={health} />
      ) : settings.isError ? (
        <Notice tone="danger" alert title={t('common.brainUnreachable')}>
          {errorMessage(settings.error, t('common.brainUnreachableHelp'))}
        </Notice>
      ) : (
        <div role="status" aria-label={t('common.loading')} style={{ display: 'grid', gap: 'var(--space-3)' }}>
          <Skeleton height="9rem" />
          <Skeleton height="14rem" />
        </div>
      )}
    </>
  )
}

interface Test {
  busy: boolean
  at?: string
  message?: string
}

function ServiceRow({ id, icon, title, tone, label, detail, test, onTest }: { id: string; icon: IconName; title: string; tone: 'ok' | 'warn' | 'danger'; label: string; detail: string; test: Test | undefined; onTest: () => void }) {
  const { t } = useTranslation()
  return (
    <li className={r.svc}>
      <span className={r.svi}>
        <Icon name={icon} />
      </span>
      <div className={r.svd}>
        <b>{title}</b>
        <span>{detail}</span>
        <small id={`search-test-${id}`} role="status">
          {test?.busy ? t('search.settings.testing') : test?.message ? t('search.settings.tested', { at: test.at ?? '', message: test.message }) : ''}
        </small>
      </div>
      <div className={r.sva}>
        <Pill tone={tone} dot>
          {label}
        </Pill>
        <Button size="sm" loading={test?.busy ?? false} aria-describedby={`search-test-${id}`} onClick={onTest}>
          {t('search.settings.test')}
        </Button>
      </div>
    </li>
  )
}

function Services({ health }: { health: SearchHealth }) {
  const { t, i18n } = useTranslation()
  const [tests, setTests] = useState<Record<string, Test>>({})
  const test = useTestHealth()
  const sx = searxState(health)
  const llm = llmState(health)
  const br = browserState(health)
  const tor = torState(health)
  const engines = health.searxng.engines.length
  const failed = failedEngines(health)

  // A test asks the brain for its health again and says what it found for this service.
  const run = (id: 'searxng' | 'browser' | 'llm' | 'tor') => {
    setTests((x) => ({ ...x, [id]: { busy: true } }))
    const done = (message: string) => {
      setTests((x) => ({ ...x, [id]: { busy: false, at: hhmm(new Date(), i18n.language), message } }))
    }
    test.mutate(undefined, {
      onSuccess: (h) => {
        done(
          id === 'searxng'
            ? t(`search.settings.testResult.searxng.${searxState(h)}`, { count: h.searxng.engines.length, failed: failedEngines(h).join(', '), error: h.searxng.error ?? '' })
            : id === 'browser'
              ? t(`search.settings.testResult.browser.${browserState(h)}`)
              : id === 'tor'
                ? t(`search.settings.testResult.tor.${torState(h)}`, { error: h.tor?.error ?? '' })
                : t(`search.settings.testResult.llm.${llmState(h)}`, { model: h.llm.model ?? '' }),
        )
      },
      onError: (e) => {
        done(errorMessage(e, t('common.brainUnreachable')))
      },
    })
  }

  return (
    <section className={s.card} aria-labelledby="search-services-h">
      <header className={r.svcHead}>
        <h2 id="search-services-h">{t('search.settings.services')}</h2>
        <p className={s.sub} style={{ marginLeft: 0 }}>
          {t('search.settings.servicesSub')}
        </p>
      </header>
      <ul className={r.svcList}>
        <ServiceRow
          id="searxng"
          icon="server"
          title={t('search.settings.svc.searxng')}
          tone={sx === 'ok' ? 'ok' : sx === 'degraded' ? 'warn' : 'danger'}
          label={t(`search.settings.badge.searxng.${sx}`)}
          detail={t(`search.settings.detail.searxng.${sx}`, { count: engines, failed: failed.join(', '), error: health.searxng.error ?? '' })}
          test={tests['searxng']}
          onTest={() => {
            run('searxng')
          }}
        />
        <ServiceRow
          id="browser"
          icon="browser"
          title={t('search.settings.svc.browser')}
          tone={br === 'ok' ? 'ok' : 'warn'}
          label={t(`search.settings.badge.browser.${br}`)}
          detail={t(`search.settings.detail.browser.${br}`)}
          test={tests['browser']}
          onTest={() => {
            run('browser')
          }}
        />
        <ServiceRow
          id="llm"
          icon="cpu"
          title={t('search.settings.svc.llm')}
          tone={llm === 'ready' ? 'ok' : llm === 'down' ? 'danger' : 'warn'}
          label={t(`search.settings.badge.llm.${llm}`)}
          detail={t(`search.settings.detail.llm.${llm}`, { model: health.llm.model ?? '' })}
          test={tests['llm']}
          onTest={() => {
            run('llm')
          }}
        />
        <ServiceRow
          id="tor"
          icon="globe"
          title={t('search.settings.svc.tor')}
          tone={tor === 'ok' ? 'ok' : 'warn'}
          label={t(`search.settings.badge.tor.${tor}`)}
          detail={t(`search.settings.detail.tor.${tor}`, { error: health.tor?.error ?? '' })}
          test={tests['tor']}
          onTest={() => {
            run('tor')
          }}
        />
      </ul>
    </section>
  )
}

function NumberField({ k, label, unit, hint, draft, onChange }: { k: NumberKey; label: string; unit?: string; hint?: string; draft: SearchSettings; onChange: (v: number) => void }) {
  const { t } = useTranslation()
  const { min, max, step } = FIELDS[k]
  const ok = validNumber(draft, k)
  const id = `search-set-${k}`
  const value = shown(draft, k)
  return (
    <div className={s.field}>
      <label htmlFor={id}>
        {label}
        {unit && <span className={s.muted}> ({unit})</span>}
      </label>
      <input
        id={id}
        className={s.input}
        type="number"
        inputMode="decimal"
        min={min}
        max={max}
        step={step}
        value={Number.isNaN(value) ? '' : value}
        aria-invalid={ok ? undefined : true}
        aria-describedby={`${id}-err${hint ? ` ${id}-hint` : ''}`}
        onChange={(e) => {
          onChange(e.target.value === '' ? NaN : Number(e.target.value))
        }}
      />
      {hint && (
        <p id={`${id}-hint`} className={s.hint}>
          {hint}
        </p>
      )}
      <p id={`${id}-err`} className={s.err} role="alert" hidden={ok}>
        <Icon name="warn" size={14} />
        {t('search.settings.range', { min, max })}
      </p>
    </div>
  )
}

function SettingsForm({ saved, engines, health }: { saved: SearchSettings; engines: string[]; health: SearchHealth }) {
  const { t, i18n } = useTranslation()
  const toast = useToast()
  const save = useSaveSearchSettings()
  const [draft, setDraft] = useState(saved)
  const [savedAt, setSavedAt] = useState<string | null>(null)
  const [confirm, setConfirm] = useState<Confirm | null>(null)
  const dirty = JSON.stringify(draft) !== JSON.stringify(saved)
  const invalid = (Object.keys(FIELDS) as NumberKey[]).some((k) => !validNumber(draft, k))
  const patch = (p: Partial<SearchSettings>) => {
    setDraft((d) => ({ ...d, ...p }))
  }
  const failed = failedEngines(health).map((x) => x.toLowerCase())
  const retention = RETENTION.includes(draft.retentionDays) ? RETENTION : [...RETENTION, draft.retentionDays].sort((a, b) => (a === 0 ? 1 : b === 0 ? -1 : a - b))

  const commit = async () => {
    const result = await save.mutateAsync({ ...draft, hostIntervalMs: Math.round(draft.hostIntervalMs) })
    setDraft(result)
    setSavedAt(hhmm(new Date(), i18n.language))
    toast.show(t('search.settings.saveDone'), 'ok')
  }
  const onSave = () => {
    if (invalid) return
    if (!draft.respectRobots && saved.respectRobots) {
      setConfirm({ title: t('search.settings.robotsConfirm.title'), body: t('search.settings.robotsConfirm.body'), label: t('search.settings.robotsConfirm.label'), run: commit })
    } else {
      commit().catch((e: unknown) => {
        toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
      })
    }
  }

  return (
    <div className={r.stack}>
      <Services health={health} />
      <form
        className={`${s.card} ${s.form}`}
        noValidate
        aria-label={t('search.settings.formLabel')}
        onSubmit={(e) => {
          e.preventDefault()
          onSave()
        }}
      >
        <section className={`${s.sec} ${s.nonum}`}>
          <header>
            <h2>{t('search.settings.reading')}</h2>
            <p className={s.sub}>{t('search.settings.readingSub')}</p>
          </header>
          <Switch
            checked={draft.respectRobots}
            onChange={(respectRobots) => {
              patch({ respectRobots })
            }}
            label={t('search.settings.robots')}
            hint={t('search.settings.robotsHint')}
          />
          {!draft.respectRobots && (
            <Notice tone="warn" title={t('search.settings.robotsOff.title')}>
              {t('search.settings.robotsOff.text')}
            </Notice>
          )}
          <Switch
            checked={draft.browserEnabled}
            onChange={(browserEnabled) => {
              patch({ browserEnabled })
            }}
            label={t('search.settings.browser')}
            hint={t('search.settings.browserHint')}
          />
          <div className={r.setgrid}>
            <NumberField
              k="hostIntervalMs"
              label={t('search.settings.delay')}
              unit={t('search.settings.unit.seconds')}
              hint={t('search.settings.delayHint')}
              draft={draft}
              onChange={(v) => {
                patch({ hostIntervalMs: v * FIELDS.hostIntervalMs.scale })
              }}
            />
          </div>
        </section>

        <section className={`${s.sec} ${s.nonum}`}>
          <header>
            <h2>{t('search.settings.limits')}</h2>
            <p className={s.sub}>{t('search.settings.limitsSub')}</p>
          </header>
          <div className={r.setgrid}>
            <NumberField
              k="requestsPerMinute"
              label={t('search.settings.rpm')}
              unit={t('search.settings.unit.perMinute')}
              hint={t('search.settings.rpmHint')}
              draft={draft}
              onChange={(v) => {
                patch({ requestsPerMinute: v })
              }}
            />
          </div>
        </section>

        <section className={`${s.sec} ${s.nonum}`}>
          <header>
            <h2>{t('search.settings.retention')}</h2>
            <p className={s.sub}>{t('search.settings.retentionSub')}</p>
          </header>
          <div className={r.setgrid}>
            <div className={s.field}>
              <label htmlFor="search-set-retention">{t('search.settings.keep')}</label>
              <select
                id="search-set-retention"
                className={s.input}
                value={draft.retentionDays}
                onChange={(e) => {
                  patch({ retentionDays: Number(e.target.value) })
                }}
              >
                {retention.map((d) => (
                  <option key={d} value={d}>
                    {d === 0 ? t('search.settings.keepForever') : d === 365 ? t('search.settings.keepYear') : t('search.settings.keepDays', { count: d })}
                  </option>
                ))}
              </select>
              <p className={s.hint}>{t('search.settings.keepHint')}</p>
            </div>
          </div>
        </section>

        <section className={`${s.sec} ${s.nonum}`}>
          <header>
            <h2>{t('search.settings.engines')}</h2>
            <p className={s.sub}>{t('search.settings.enginesSub')}</p>
          </header>
          <ul className={r.engs} aria-label={t('search.settings.enginesLabel')}>
            {engines.map((name) => {
              const down = failed.includes(name.toLowerCase())
              return (
                <li key={name}>
                  <Pill tone={down ? 'danger' : 'ok'} dot>
                    {name}
                    <span className="sr-only"> : {down ? t('search.settings.engineDown') : t('search.settings.engineUp')}</span>
                  </Pill>
                </li>
              )
            })}
          </ul>
        </section>
      </form>

      {dirty ? (
        <div className={r.savebar} role="region" aria-label={t('search.settings.unsaved')}>
          <span>
            <b>{t('search.settings.unsaved')}</b>
            {invalid && <span className={s.muted}> · {t('search.settings.fixErrors')}</span>}
          </span>
          <div className={s.row}>
            <Button
              onClick={() => {
                setDraft(saved)
              }}
            >
              {t('common.cancel')}
            </Button>
            <Button variant="primary" icon="check" loading={save.isPending} disabled={invalid} onClick={onSave}>
              {t('common.save')}
            </Button>
          </div>
        </div>
      ) : (
        <p className={s.saved}>
          <Icon name="check" size={14} />
          {savedAt ? t('search.settings.savedAt', { at: savedAt }) : t('search.settings.upToDate')}
        </p>
      )}
      <ConfirmDialog
        target={confirm}
        onClose={() => {
          setConfirm(null)
        }}
      />
    </div>
  )
}
