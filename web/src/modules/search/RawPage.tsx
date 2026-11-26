import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Chip } from '../media/kit'
import s from '../media/Studio.module.css'
import { searxState, SOURCE_KINDS, useRawSearch, useSearchHealth, type RawQueryRequest, type SourceKind } from './api'
import { Fav, Pill, Spin } from './bits'
import { useSearchContext } from './context'
import { useCopy } from './copy'
import { hostOf, KIND_ICON } from './format'
import { ServiceNotices } from './Notices'
import { SearchHeader } from './SearchHeader'
import r from './Search.module.css'

const STEP = 5
/** One call brings enough results to show them ten at a time, then five more at a time. */
const FETCHED = 30
const request = (query: string, categories: SourceKind[]): RawQueryRequest => ({ query, categories, maxResults: FETCHED })

/** The engine's results as they are: no page read, no answer written. */
export function RawPage() {
  const { t, i18n } = useTranslation()
  const { raw, setRaw, setAsk, setRead } = useSearchContext()
  const navigate = useNavigate()
  const copy = useCopy()
  const health = useSearchHealth().data
  const down = health ? searxState(health) === 'down' : false
  const result = useRawSearch(raw.sent)
  const [needQuery, setNeedQuery] = useState(false)

  const submit = () => {
    if (down) return
    const query = raw.q.trim()
    if (query.length < 2) {
      setNeedQuery(true)
      document.getElementById('search-raw-q')?.focus()
      return
    }
    if (raw.sources.length === 0) return
    setNeedQuery(false)
    const next = request(query, raw.sources)
    const same = raw.sent?.query === query && raw.sent.categories.join() === raw.sources.join()
    setRaw({ sent: next, shown: 10 })
    if (same) void result.refetch()
  }

  // The sources are part of the search: changing them runs the same search again.
  const toggle = (k: SourceKind) => {
    const sources = raw.sources.includes(k) ? raw.sources.filter((x) => x !== k) : [...raw.sources, k]
    setRaw({ sources, ...(raw.sent && sources.length > 0 && { sent: request(raw.sent.query, sources), shown: 10 }) })
  }

  const data = result.data
  const results = data?.results ?? []
  const visible = results.slice(0, raw.shown)
  const meta = data?.meta

  return (
    <>
      <SearchHeader title={t('search.raw.title')} lead={t('search.raw.lead')} />
      <ServiceNotices where="raw" />
      <form
        className={`${s.card} ${r.cardPad}`}
        noValidate
        aria-label={t('search.raw.formLabel')}
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        <div className={s.field}>
          <label htmlFor="search-raw-q" className={s.lbl}>
            {t('search.raw.query')}
          </label>
          <div className={s.row}>
            <div className={`${s.search} ${r.wide}`}>
              <Icon name="search" />
              <input
                id="search-raw-q"
                type="search"
                className={s.input}
                value={raw.q}
                placeholder={t('search.raw.placeholder')}
                aria-describedby="search-raw-err"
                aria-invalid={needQuery ? true : undefined}
                onChange={(e) => {
                  setRaw({ q: e.target.value })
                  setNeedQuery(false)
                }}
              />
            </div>
            <Button type="submit" variant="primary" disabled={down} loading={result.isFetching}>
              {t('search.raw.go')}
            </Button>
          </div>
          <p id="search-raw-err" className={s.err} role="alert" hidden={!needQuery}>
            <Icon name="warn" size={14} />
            {t('search.raw.tooShort')}
          </p>
        </div>
        <fieldset className={r.tg}>
          <legend>{t('search.ask.sources')}</legend>
          <div className={s.chips}>
            {SOURCE_KINDS.map((k) => (
              <Chip
                key={k}
                pressed={raw.sources.includes(k)}
                onClick={() => {
                  toggle(k)
                }}
              >
                <Icon name={KIND_ICON[k]} size={14} />
                {t(`search.sources.${k}.name`)}
              </Chip>
            ))}
          </div>
        </fieldset>
      </form>

      <div style={{ marginTop: 'var(--space-4)' }}>
        {raw.sources.length === 0 ? (
          <div className={s.card}>
            <EmptyState icon="search" title={t('search.raw.noSourceTitle')}>
              {t('search.raw.noSource')}
            </EmptyState>
          </div>
        ) : result.isFetching ? (
          <div className={`${s.card} ${r.loadbox}`} role="status">
            <Spin />
            {t('search.raw.loading')}
          </div>
        ) : result.isError ? (
          <Notice tone="danger" alert title={t('search.raw.failed')}>
            {errorMessage(result.error, t('common.brainUnreachableHelp'))}
          </Notice>
        ) : !data ? (
          <div className={s.card}>
            <EmptyState icon="list" title={t('search.raw.empty')}>
              {t('search.raw.emptyHelp')}
            </EmptyState>
          </div>
        ) : results.length === 0 ? (
          <div className={s.card}>
            <EmptyState icon="search" title={t('search.raw.none', { query: raw.sent?.query ?? '' })}>
              {t('search.raw.noneHelp')}
            </EmptyState>
          </div>
        ) : (
          <>
            <div className={r.resbar}>
              <p className={s.muted} role="status">
                {t('search.raw.summary', { count: results.length, seconds: new Intl.NumberFormat(i18n.language, { maximumFractionDigits: 1 }).format(data.elapsedMs / 1000) })}
                {typeof meta?.numberOfResults === 'number' && <> · {t('search.raw.totalFound', { count: meta.numberOfResults })}</>}
                {typeof meta?.queryDurationMs === 'number' && <> · {t('search.raw.searxngTime', { ms: meta.queryDurationMs })}</>}
                {data.unresponsiveEngines.length > 0 && (
                  <>
                    {' '}
                    <Pill tone="warn" icon="warn" title={t('search.raw.unresponsiveHelp')}>
                      {t('search.raw.unresponsive', { names: data.unresponsiveEngines.join(', ') })}
                    </Pill>
                  </>
                )}
              </p>
              <Button
                size="sm"
                icon="sparkle"
                onClick={() => {
                  setAsk({ q: raw.q })
                  void navigate('/search/ask')
                }}
              >
                {t('search.raw.toResearch')}
              </Button>
            </div>
            {(meta?.corrections || (meta?.suggestions?.length ?? 0) > 0) && (
              <div className={r.meta} role="group" aria-label={t('search.raw.feedback')}>
                {meta?.corrections && (
                  <p className={s.muted}>
                    <Icon name="sparkle" size={14} /> {t('search.raw.corrections', { corrections: meta.corrections })}
                  </p>
                )}
                {meta?.suggestions?.map((x) => (
                  <Button
                    key={x}
                    size="sm"
                    icon="search"
                    onClick={() => {
                      setRaw({ q: x, sent: request(x, raw.sources), shown: 10 })
                    }}
                  >
                    {x}
                  </Button>
                ))}
              </div>
            )}
            <ul className={r.rawlist}>
              {visible.map((x) => (
                <li key={x.url} className={`${s.card} ${r.rres}`}>
                  <div className={r.url}>
                    <Fav domain={hostOf(x.url)} />
                    <span className={r.dom}>{x.url.replace(/^https?:\/\//, '')}</span>
                  </div>
                  <h3>
                    <a href={x.url} target="_blank" rel="noopener noreferrer">
                      {x.title}
                      <span className="sr-only"> {t('common.newTab')}</span>
                    </a>
                  </h3>
                  <p>{x.snippet}</p>
                  <div className={r.rf}>
                    <div className={r.eng}>
                      {/\.pdf($|[?#])/i.test(x.url) && <Pill>PDF</Pill>}
                      {x.engine && <Pill title={t('search.raw.engine')}>{x.engine}</Pill>}
                      {x.publishedDate && !Number.isNaN(Date.parse(x.publishedDate)) && <Pill>{new Date(x.publishedDate).toLocaleDateString(i18n.language)}</Pill>}
                    </div>
                    <div className={r.acts}>
                      <Button
                        size="sm"
                        icon="file"
                        onClick={() => {
                          setRead({ url: x.url, sent: { url: x.url, render: false } })
                          void navigate('/search/read')
                        }}
                      >
                        {t('search.raw.read')}
                      </Button>
                      <button
                        type="button"
                        className={s.iconbtn}
                        aria-label={t('search.raw.copyLink', { title: x.title })}
                        onClick={() => {
                          copy(x.url, t('search.answer.linkCopied'))
                        }}
                      >
                        <Icon name="copy" size={16} />
                      </button>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
            {results.length > visible.length && (
              <div className={r.center}>
                <Button
                  onClick={() => {
                    setRaw({ shown: raw.shown + STEP })
                  }}
                >
                  {t('search.raw.more', { count: Math.min(STEP, results.length - visible.length) })}
                </Button>
              </div>
            )}
          </>
        )}
      </div>
    </>
  )
}
