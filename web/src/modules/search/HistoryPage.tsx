import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { useMe } from '../../api/queries'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Skeleton } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { ConfirmDialog, type Confirm } from '../audio/ConfirmDialog'
import s from '../media/Studio.module.css'
import { durationSeconds, isActive, unsourcedCount, useDeleteResearch, useResearches, useSearchSettings, type Research, type ResearchState } from './api'
import { LinkButton, Pill } from './bits'
import { dayGroup, dur, norm, whenText, type DayGroup } from './format'
import { SearchHeader } from './SearchHeader'
import r from './Search.module.css'

type StateFilter = 'all' | 'Succeeded' | 'Running' | 'Cancelled' | 'Failed'
const FILTERS: StateFilter[] = ['all', 'Succeeded', 'Running', 'Cancelled', 'Failed']
const TONE = { Queued: 'neutral', Running: 'accent', Succeeded: 'ok', Failed: 'danger', Cancelled: 'neutral' } as const satisfies Record<ResearchState, string>

const matches = (x: Research, filter: StateFilter) => filter === 'all' || (filter === 'Running' ? isActive(x.state) : x.state === filter)

/** Every research of the account, newest first, grouped by day. */
export function HistoryPage() {
  const { t, i18n } = useTranslation()
  const list = useResearches()
  const admin = useMe().data?.role === 'Admin'
  const retention = useSearchSettings(admin).data?.settings.retentionDays
  const del = useDeleteResearch()
  const toast = useToast()
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<StateFilter>('all')
  const [confirm, setConfirm] = useState<Confirm | null>(null)

  const all = list.data ?? []
  const needle = norm(query.trim())
  const shown = all.filter((x) => matches(x, filter) && (needle === '' || norm(x.question).includes(needle)))
  const groups = new Map<DayGroup, Research[]>()
  for (const x of shown) groups.set(dayGroup(x.createdAt), [...(groups.get(dayGroup(x.createdAt)) ?? []), x])

  const askDelete = (x: Research) => {
    setConfirm({
      title: t('search.delete.title'),
      body: `${t('search.session.delete', { question: x.question })}${isActive(x.state) ? ` ${t('search.delete.running')}` : ''}`,
      label: t('common.delete'),
      run: async () => {
        await del.mutateAsync(x.id)
        toast.show(t('search.delete.done'), 'ok')
      },
    })
  }

  return (
    <>
      <SearchHeader title={t('search.history.title')} lead={t('search.history.lead')} />
      <div className={s.toolbar}>
        <div className={`${s.search} ${r.searchWide}`}>
          <label className="sr-only" htmlFor="search-history-q">
            {t('search.history.search')}
          </label>
          <Icon name="search" />
          <input
            id="search-history-q"
            type="search"
            className={s.input}
            placeholder={t('search.history.searchPlaceholder')}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value)
            }}
          />
        </div>
        <div className={`${s.field} ${r.filter}`}>
          <label className="sr-only" htmlFor="search-history-state">
            {t('search.history.filter')}
          </label>
          <select
            id="search-history-state"
            className={s.input}
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value as StateFilter)
            }}
          >
            {FILTERS.map((f) => (
              <option key={f} value={f}>
                {t(`search.history.filters.${f}`)}
              </option>
            ))}
          </select>
        </div>
        {retention !== undefined && (
          <span className={`${s.spacer} ${r.keep}`}>
            {retention > 0 ? t('search.history.keptDays', { count: retention }) : t('search.history.keptForever')}
          </span>
        )}
      </div>

      <div aria-live="polite">
        {list.isPending ? (
          <div role="status" aria-label={t('common.loading')} style={{ display: 'grid', gap: 'var(--space-2)' }}>
            <Skeleton height="4.5rem" />
            <Skeleton height="4.5rem" />
          </div>
        ) : list.isError ? (
          <Notice tone="danger" alert title={t('common.brainUnreachable')}>
            {errorMessage(list.error, t('common.brainUnreachableHelp'))}
          </Notice>
        ) : all.length === 0 ? (
          <div className={s.card}>
            <EmptyState
              icon="history"
              title={t('search.history.empty')}
              action={
                <LinkButton to="/search/ask" variant="primary" size="md" icon="search">
                  {t('search.history.emptyAction')}
                </LinkButton>
              }
            >
              {t('search.history.emptyHelp')}
            </EmptyState>
          </div>
        ) : shown.length === 0 ? (
          <div className={s.card}>
            <EmptyState
              icon="search"
              title={t('search.history.noMatch')}
              action={
                <Button
                  onClick={() => {
                    setQuery('')
                    setFilter('all')
                  }}
                >
                  {t('search.history.reset')}
                </Button>
              }
            >
              {t('search.history.noMatchHelp')}
            </EmptyState>
          </div>
        ) : (
          <>
            <p className={s.hint} style={{ marginBottom: 'var(--space-2)' }}>
              {t('search.history.count', { count: shown.length })}
            </p>
            {[...groups].map(([group, items]) => (
              <section key={group} aria-labelledby={`search-day-${group}`}>
                <h2 id={`search-day-${group}`} className={r.dayh}>
                  {t(`search.history.day.${group}`)}
                </h2>
                <ul className={r.hist}>
                  {items.map((x) => (
                    <li key={x.id} className={`${s.card} ${r.hrow}`}>
                      <div>
                        <h3>
                          <Link to={`/search/ask/${x.id}`}>{x.question}</Link>
                        </h3>
                        <div className={r.hm}>
                          <Pill tone={TONE[x.state]} dot={!isActive(x.state)} spin={isActive(x.state)}>
                            {t(`search.state.${x.state}`)}
                          </Pill>
                          <span>{t(`search.modes.${x.mode}.name`)}</span>
                          <span aria-hidden="true">·</span>
                          <span>{whenText(x.createdAt, i18n.language)}</span>
                          <span aria-hidden="true">·</span>
                          <span aria-hidden="true">·</span>
                          <span>
                            {x.state === 'Succeeded'
                              ? t('search.answer.citedCount', { count: x.references.filter((y) => y.cited).length })
                              : t('search.history.pagesRead', { count: x.trace.pages.filter((p) => p.status === 'read').length })}
                          </span>
                          {durationSeconds(x) ? (
                            <>
                              <span aria-hidden="true">·</span>
                              <span>{dur(durationSeconds(x) ?? 0)}</span>
                            </>
                          ) : null}
                          {x.state === 'Succeeded' && unsourcedCount(x) > 0 && (
                            <Pill tone="warn" icon="warn">
                              {t('search.answer.unsourced', { count: unsourcedCount(x) })}
                            </Pill>
                          )}
                        </div>
                      </div>
                      <div className={r.ha}>
                        <LinkButton to={`/search/ask/${x.id}`}>{t('search.history.open')}</LinkButton>
                        <button
                          type="button"
                          className={s.iconbtn}
                          aria-label={t('search.history.delete', { question: x.question })}
                          onClick={() => {
                            askDelete(x)
                          }}
                        >
                          <Icon name="trash" size={18} />
                        </button>
                      </div>
                    </li>
                  ))}
                </ul>
              </section>
            ))}
          </>
        )}
      </div>
      <ConfirmDialog
        target={confirm}
        onClose={() => {
          setConfirm(null)
        }}
      />
    </>
  )
}
