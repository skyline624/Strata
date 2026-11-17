import { useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useMe } from '../../api/queries'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { formatBytes } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { Segmented, Switch } from '../media/kit'
import s from '../media/Studio.module.css'
import { fetchFailure, useFetchedPage } from './api'
import { ExternalButton, Fav, LinkButton, Pill, Spin } from './bits'
import { useSearchContext } from './context'
import { useCopy } from './copy'
import { hostOf, normalizeUrl } from './format'
import { parseMarkdown } from './markdown'
import { MarkdownView } from './MarkdownView'
import { ServiceNotices } from './Notices'
import { SearchHeader } from './SearchHeader'
import r from './Search.module.css'

/** Where an administrator can change something about it. */
const SETTINGS_FIX: readonly string[] = ['robots', 'tooBig']

/** The clean text of a public page. */
export function ReadPage() {
  const { t, i18n } = useTranslation()
  const { read, setRead } = useSearchContext()
  const admin = useMe().data?.role === 'Admin'
  const copy = useCopy()
  const page = useFetchedPage(read.sent)
  const input = useRef<HTMLInputElement>(null)
  const [urlError, setUrlError] = useState<string | null>(null)
  const data = page.data

  const doc = useMemo(() => (data ? parseMarkdown(data.markdown, new Set(), { plain: true }) : null), [data])

  const submit = () => {
    const text = read.url.trim()
    if (text === '') {
      setUrlError(t('search.read.urlRequired'))
      input.current?.focus()
      return
    }
    const url = normalizeUrl(text)
    if (!url) {
      setUrlError(t('search.read.urlInvalid'))
      input.current?.focus()
      return
    }
    setUrlError(null)
    const same = read.sent?.url === url && read.sent.render === read.render
    setRead({ sent: { url, render: read.render } })
    if (same) void page.refetch()
  }

  const words = data ? data.markdown.trim().split(/\s+/).filter(Boolean).length : 0
  const failure = page.isError ? fetchFailure(page.error) : null
  const seconds = (ms: number) => `${new Intl.NumberFormat(i18n.language, { maximumFractionDigits: 1 }).format(ms / 1000)} s`

  return (
    <>
      <SearchHeader title={t('search.read.title')} lead={t('search.read.lead')} />
      <ServiceNotices where="read" />
      <form
        className={`${s.card} ${r.cardPad}`}
        noValidate
        aria-label={t('search.read.formLabel')}
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        <div className={s.field}>
          <label htmlFor="search-read-url" className={s.lbl}>
            {t('search.read.address')}
          </label>
          <div className={s.row}>
            <input
              id="search-read-url"
              ref={input}
              className={`${s.input} ${r.wide}`}
              type="text"
              inputMode="url"
              autoComplete="off"
              spellCheck={false}
              placeholder="https://example.org/article"
              value={read.url}
              aria-describedby="search-read-err"
              aria-invalid={urlError ? true : undefined}
              onChange={(e) => {
                setRead({ url: e.target.value })
                setUrlError(null)
              }}
            />
            <Button type="submit" variant="primary" icon="file" loading={page.isFetching}>
              {t('search.read.go')}
            </Button>
          </div>
          <p id="search-read-err" className={s.err} role="alert" hidden={!urlError}>
            {urlError && <Icon name="warn" size={14} />}
            {urlError}
          </p>
        </div>
        <Switch
          checked={read.render}
          onChange={(render) => {
            setRead({ render })
          }}
          label={t('search.read.force')}
          hint={t('search.read.forceHint')}
        />
      </form>

      <div style={{ marginTop: 'var(--space-4)' }}>
        {page.isFetching ? (
          <div className={`${s.card} ${r.loadbox}`} role="status">
            <Spin />
            {read.sent?.render ? t('search.read.loadingJs') : t('search.read.loading')}
          </div>
        ) : failure ? (
          <Notice tone="danger" alert title={t(`search.read.errors.${failure}.title`)}>
            <span>{t(`search.read.errors.${failure}.text`)}</span>
            {(failure === 'refused' || failure === 'other') && <span style={{ display: 'block' }}>{errorMessage(page.error, '')}</span>}
            {t(`search.read.errors.${failure}.tip`) !== '' && <span style={{ display: 'block' }}>{t(`search.read.errors.${failure}.tip`)}</span>}
            <span className="mono" style={{ display: 'block', overflowWrap: 'anywhere', color: 'var(--text-muted)' }}>
              {read.sent?.url}
            </span>
            <div className={r.noteActions}>
              <Button
                size="sm"
                onClick={() => {
                  setRead({ sent: null })
                  input.current?.focus()
                  input.current?.select()
                }}
              >
                {t('search.read.another')}
              </Button>
              {admin && SETTINGS_FIX.includes(failure) && <LinkButton to="/search/settings">{t('search.tabs.settings')}</LinkButton>}
            </div>
          </Notice>
        ) : !data || !doc ? (
          <div className={s.card}>
            <EmptyState icon="file" title={t('search.read.empty')}>
              {t('search.read.emptyHelp')}
            </EmptyState>
          </div>
        ) : (
          <section className={s.card} aria-labelledby="search-read-title">
            <div className={r.rdHead}>
              <div className={r.ti}>
                <div className={r.u}>
                  <Fav domain={hostOf(data.finalUrl)} large />
                  <span className={r.dom}>{data.finalUrl.replace(/^https?:\/\//, '')}</span>
                </div>
                <h2 id="search-read-title">{data.title}</h2>
                <div className={r.meta} style={{ margin: 'var(--space-1) 0 0' }}>
                  <Pill>{/pdf/i.test(data.contentType) ? t('search.read.kindPdf') : t('search.read.kindHtml')}</Pill>
                  {data.rendered && <Pill tone="accent">{t('search.read.js')}</Pill>}
                  <Pill tone={data.robots === 'allowed' ? 'ok' : 'warn'}>{data.robots === 'allowed' ? t('search.read.robotsOn') : t('search.read.robotsOff')}</Pill>
                  {data.truncated && (
                    <Pill tone="warn" icon="warn" title={t('search.read.truncatedHelp')}>
                      {t('search.read.truncated')}
                    </Pill>
                  )}
                </div>
              </div>
              <div className={r.acts}>
                <Button
                  size="sm"
                  icon="copy"
                  onClick={() => {
                    copy(data.markdown, t('search.read.copied'))
                  }}
                >
                  {t('search.read.copy')}
                </Button>
                <ExternalButton href={data.finalUrl} icon="external">
                  {t('search.read.open')}
                </ExternalButton>
              </div>
            </div>
            <dl className={r.rdStats}>
              <div>
                <dt>{t('search.read.method')}</dt>
                <dd>{data.pages ? t('search.read.pdfPages', { count: data.pages }) : data.rendered ? t('search.read.methodJs') : t('search.read.methodDirect')}</dd>
              </div>
              <div>
                <dt>{t('search.read.downloaded')}</dt>
                <dd>{formatBytes(data.bytes, i18n.language)}</dd>
              </div>
              <div>
                <dt>{t('search.read.type')}</dt>
                <dd>{data.contentType.split(';')[0]}</dd>
              </div>
              <div>
                <dt>{t('search.read.extracted')}</dt>
                <dd>{t('search.read.words', { count: words })}</dd>
              </div>
              <div>
                <dt>{t('search.read.duration')}</dt>
                <dd>{seconds(data.elapsedMs)}</dd>
              </div>
              {data.author && (
                <div>
                  <dt>{t('search.read.author')}</dt>
                  <dd>{data.author}</dd>
                </div>
              )}
              {data.published && !Number.isNaN(Date.parse(data.published)) && (
                <div>
                  <dt>{t('search.read.published')}</dt>
                  <dd>{new Date(data.published).toLocaleDateString(i18n.language)}</dd>
                </div>
              )}
            </dl>
            <div className={r.rdTools}>
              <Segmented
                name="search-read-view"
                label={t('search.read.view')}
                value={read.view}
                options={[
                  { value: 'text', label: t('search.read.viewText') },
                  { value: 'md', label: t('search.read.viewMd') },
                ]}
                onChange={(view) => {
                  setRead({ view })
                }}
              />
            </div>
            <div className={r.readbox} tabIndex={0} role="region" aria-label={t('search.read.extractedLabel')}>
              {read.view === 'text' ? (
                <div className={r.md}>
                  <MarkdownView parsed={doc} />
                </div>
              ) : (
                <pre className={r.rawmd}>{data.markdown}</pre>
              )}
            </div>
          </section>
        )}
      </div>
    </>
  )
}
