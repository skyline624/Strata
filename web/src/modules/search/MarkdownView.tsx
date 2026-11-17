import { Fragment, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Icon } from '../../ui/Icon'
import type { Block, Inline, Parsed } from './markdown'
import r from './Search.module.css'

export interface CiteApi {
  /** Domain of each citable source, for the screen readers. */
  domains: ReadonlyMap<number, string>
  active: number | null
  onCite: (n: number) => void
  onPeek: (n: number | null) => void
}

function Inlines({ inl, cites }: { inl: Inline[]; cites: CiteApi | undefined }) {
  const { t } = useTranslation()
  return inl.map((x, i) => {
    switch (x.t) {
      case 'text':
        return <Fragment key={i}>{x.s}</Fragment>
      case 'code':
        return <code key={i}>{x.s}</code>
      case 'strong':
        return <strong key={i}>{x.s}</strong>
      case 'cite':
        return (
          <button
            key={i}
            type="button"
            className={`${r.cite} ${cites?.active === x.n ? r.citeOn : ''}`}
            data-cite={x.n}
            aria-controls={`src-${String(x.n)}`}
            aria-label={t('search.answer.cite', { n: x.n, domain: cites?.domains.get(x.n) ?? '' })}
            onClick={() => {
              cites?.onCite(x.n)
            }}
            onMouseEnter={() => {
              cites?.onPeek(x.n)
            }}
            onMouseLeave={() => {
              cites?.onPeek(null)
            }}
            onFocus={() => {
              cites?.onPeek(x.n)
            }}
            onBlur={() => {
              cites?.onPeek(null)
            }}
          >
            {x.n}
          </button>
        )
    }
  })
}

/** The answer (or the plain text of a page) as markdown, with its citations as buttons. */
export function MarkdownView({ parsed, caret = false, cites }: { parsed: Parsed; caret?: boolean; cites?: CiteApi }) {
  const { t } = useTranslation()
  const tail: ReactNode = caret ? <span className={r.caret} aria-hidden="true" /> : null
  const lastBlock = parsed.blocks.length - 1

  const flag = (unsourced: boolean) =>
    unsourced && (
      <span className={r.nosrc} role="note" title={t('search.answer.noSourceHelp')}>
        <Icon name="warn" />
        {t('search.answer.noSource')}
      </span>
    )

  const render = (b: Block, bi: number) => {
    const end = (ii: number) => (bi === lastBlock && ii === b.items.length - 1 ? tail : null)
    if (b.kind === 'h') {
      const item = b.items[0]
      return (
        <h3 key={bi}>
          {item && <Inlines inl={item.inl} cites={cites} />}
          {end(0)}
        </h3>
      )
    }
    if (b.kind === 'p') {
      const item = b.items[0]
      if (!item) return null
      return (
        <p key={bi} className={item.unsourced ? r.unsrc : undefined}>
          <Inlines inl={item.inl} cites={cites} />
          {flag(item.unsourced)}
          {end(0)}
        </p>
      )
    }
    const List = b.kind
    return (
      <List key={bi}>
        {b.items.map((item, ii) => (
          <li key={ii}>
            <Inlines inl={item.inl} cites={cites} />
            {flag(item.unsourced)}
            {end(ii)}
          </li>
        ))}
      </List>
    )
  }

  return <>{parsed.blocks.map(render)}</>
}
