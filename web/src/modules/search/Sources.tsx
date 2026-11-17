import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import s from '../media/Studio.module.css'
import type { ResearchSource } from './api'
import { Fav, Pill } from './bits'
import { hostOf } from './format'
import r from './Search.module.css'

const isPdf = (url: string) => /\.pdf($|[?#])/i.test(url)

interface CardProps {
  source: ResearchSource
  /** Citations of this source in the answer. */
  count: number
  on: boolean
  peek: boolean
  onToggle: () => void
  onCopy: () => void
}

function SourceCard({ source, count, on, peek, onToggle, onCopy }: CardProps) {
  const { t } = useTranslation()
  const domain = hostOf(source.url)
  return (
    <li id={`src-${String(source.index)}`} className={`${r.src} ${on ? r.srcOn : peek ? r.srcPeek : ''}`} data-title={source.title}>
      <div className={r.srcTop}>
        <span className={r.num} aria-hidden="true">
          {source.index}
        </span>
        <Fav domain={domain} />
        <span className={r.dom}>{domain}</span>
        {isPdf(source.url) && <Pill>PDF</Pill>}
      </div>
      <h3>
        <a href={source.url} target="_blank" rel="noopener noreferrer">
          <span className="sr-only">{t('search.answer.sourceN', { n: source.index })}</span>
          {source.title}
          <Icon name="external" />
          <span className="sr-only"> {t('common.newTab')}</span>
        </a>
      </h3>
      {source.snippet !== '' && <p className={r.snip}>« {source.snippet} »</p>}
      <div className={r.srcFoot}>
        <Button variant="ghost" size="sm" aria-pressed={on} onClick={onToggle}>
          {t('search.answer.showCites', { count })}
        </Button>
        <button type="button" className={s.iconbtn} aria-label={t('search.answer.copyLink', { n: source.index })} onClick={onCopy}>
          <Icon name="copy" size={16} />
        </button>
      </div>
    </li>
  )
}

interface Props {
  /** The cited sources by index, sorted, with the number of citations of each. */
  cited: { source: ResearchSource; count: number }[]
  /** Pages the answer was written from but does not cite. */
  others: ResearchSource[]
  running: boolean
  active: number | null
  peek: number | null
  onToggle: (n: number) => void
  onCopyLink: (url: string) => void
}

/** The sources the answer cites (a click on a citation lands here) and the other pages it was written from. */
export function SourcePanel({ cited, others, running, active, peek, onToggle, onCopyLink }: Props) {
  const { t } = useTranslation()
  return (
    <aside className={`${s.card} ${r.srcpanel}`} aria-labelledby="search-sources-h">
      <header>
        <h2 id="search-sources-h">
          {t('search.answer.sources')} <span className={s.count}>{cited.length}</span>
        </h2>
        <p className={s.hint}>{t('search.answer.sourcesHint')}</p>
      </header>
      {cited.length > 0 ? (
        <ol className={r.srclist} aria-labelledby="search-sources-h">
          {cited.map(({ source, count }) => (
            <SourceCard
              key={source.index}
              source={source}
              count={count}
              on={active === source.index}
              peek={peek === source.index}
              onToggle={() => {
                onToggle(source.index)
              }}
              onCopy={() => {
                onCopyLink(source.url)
              }}
            />
          ))}
        </ol>
      ) : (
        <p className={r.nosrcs}>{running ? t('search.answer.sourcesWaiting') : t('search.answer.noSources')}</p>
      )}
      {!running && others.length > 0 && (
        <details className={`${s.plain} ${r.othersBox}`}>
          <summary>{t('search.answer.others', { count: others.length })}</summary>
          <div className={r.others}>
            {others.map((o) => (
              <div key={o.index} className={r.pg}>
                <Fav domain={hostOf(o.url)} />
                <div className={r.pt}>
                  <a href={o.url} target="_blank" rel="noopener noreferrer" title={o.title}>
                    <b>{o.title}</b>
                    <span className="sr-only"> {t('common.newTab')}</span>
                  </a>
                  <span className={r.dom}>{hostOf(o.url)}</span>
                </div>
              </div>
            ))}
          </div>
        </details>
      )}
    </aside>
  )
}
