import { useRef, useState, type KeyboardEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate } from 'react-router'
import { ApiError, errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Icon, type IconName } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { useToast } from '../../ui/Toast'
import { Section } from '../media/kit'
import { LANGUAGES, MODES, llmState, searxState, SOURCE_KINDS, useCreateResearch, useResearches, useSearchHealth, type SearchLanguage, type SearchMode, type SourceKind } from './api'
import { ChoiceCards, Pill } from './bits'
import { dayGroup, guessLanguage, KIND_ICON, whenText } from './format'
import { ServiceNotices } from './Notices'
import { useSearchContext } from './context'
import { SearchHeader } from './SearchHeader'
import s from '../media/Studio.module.css'
import r from './Search.module.css'

const MODE_ICON: Record<SearchMode, IconName> = { speed: 'bolt', balanced: 'layers', quality: 'book' }
const EXAMPLES = ['ex1', 'ex2', 'ex3'] as const
const cap = (x: string) => x.charAt(0).toUpperCase() + x.slice(1)

/** Ask a question: mode, sources, then the research starts and the answer page takes over. */
export function AskPage() {
  const { t, i18n } = useTranslation()
  const { ask, setAsk } = useSearchContext()
  const navigate = useNavigate()
  const toast = useToast()
  const health = useSearchHealth().data
  const recent = useResearches().data?.slice(0, 5) ?? []
  const create = useCreateResearch()
  const question = useRef<HTMLTextAreaElement>(null)
  const [needQuestion, setNeedQuestion] = useState(false)
  const [needSource, setNeedSource] = useState(false)
  const [failure, setFailure] = useState<string | null>(null)
  // Folded unless a setting was changed earlier; the reader's own opening is left alone.
  const [optionsOpen] = useState(() => ask.lang !== 'auto' || ask.instr !== '')
  const down = health ? searxState(health) === 'down' || llmState(health) === 'down' : false

  const detected = ask.lang === 'auto' ? guessLanguage(ask.q) : ask.lang
  const language = detected ? t(`search.lang.${detected}`) : '—'

  const submit = () => {
    if (down || create.isPending) return
    const q = ask.q.trim()
    if (q === '') {
      setNeedQuestion(true)
      question.current?.focus()
      return
    }
    if (ask.sources.length === 0) {
      setNeedSource(true)
      return
    }
    setFailure(null)
    create.mutate(
      { question: q, mode: ask.mode, sources: ask.sources, ...(ask.lang !== 'auto' && { language: ask.lang }), ...(ask.instr.trim() !== '' && { instructions: ask.instr.trim() }) },
      {
        onSuccess: (accepted) => {
          setAsk({ q: '' })
          void navigate(`/search/ask/${accepted.id}`)
        },
        onError: (e) => {
          if (e instanceof ApiError && e.status === 429) toast.show(t('search.ask.tooMany'), 'danger')
          else setFailure(errorMessage(e, t('search.ask.failed')))
        },
      },
    )
  }

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault()
      submit()
    }
  }

  return (
    <>
      <SearchHeader title={t('search.ask.title')} lead={t('search.ask.lead')} />
      <ServiceNotices where="ask" />
      <div className={s.createGrid}>
        <form
          className={`${s.card} ${s.form}`}
          noValidate
          aria-label={t('search.ask.formLabel')}
          onSubmit={(e) => {
            e.preventDefault()
            submit()
          }}
        >
          <Section title={t('search.ask.question')} sub={t('search.ask.questionSub')}>
            <label htmlFor="search-q" className="sr-only">
              {t('search.ask.question')}
            </label>
            <textarea
              id="search-q"
              ref={question}
              className={`${s.input} ${r.q}`}
              rows={3}
              value={ask.q}
              placeholder={t('search.ask.placeholder')}
              aria-describedby="search-q-help search-q-err"
              aria-invalid={needQuestion ? true : undefined}
              onKeyDown={onKey}
              onChange={(e) => {
                setAsk({ q: e.target.value })
                setNeedQuestion(false)
              }}
            />
            <p id="search-q-err" className={s.err} role="alert" hidden={!needQuestion}>
              <Icon name="warn" size={14} />
              {t('search.ask.questionRequired')}
            </p>
            <p id="search-q-help" className={s.hint}>
              {t('search.ask.questionHelp', { language })}
            </p>
            <div className={r.exs}>
              <span>{t('search.ask.examples')}</span>
              {EXAMPLES.map((k) => (
                <button
                  key={k}
                  type="button"
                  className={r.exChip}
                  onClick={() => {
                    setAsk({ q: t(`search.ask.${k}`) })
                    setNeedQuestion(false)
                    question.current?.focus()
                  }}
                >
                  {t(`search.ask.${k}`)}
                </button>
              ))}
            </div>
          </Section>

          <Section title={<span id="search-mode">{t('search.ask.mode')}</span>} sub={t('search.ask.modeSub')}>
            <ChoiceCards
              type="radio"
              name="search-mode"
              labelledBy="search-mode"
              value={[ask.mode]}
              onChange={([mode]) => {
                if (mode) setAsk({ mode })
              }}
              options={MODES.map((m) => ({
                value: m,
                title: t(`search.modes.${m}.name`),
                icon: MODE_ICON[m],
                description: t(`search.modes.${m}.desc`),
                meta: (
                  <>
                    <Pill>{t(`search.modes.${m}.time`)}</Pill>
                    <Pill>{t(`search.modes.${m}.pages`)}</Pill>
                  </>
                ),
              }))}
            />
          </Section>

          <Section title={<span id="search-sources">{t('search.ask.sources')}</span>} sub={t('search.ask.sourcesSub')}>
            <ChoiceCards<SourceKind>
              type="checkbox"
              name="search-sources"
              labelledBy="search-sources"
              value={ask.sources}
              onChange={(sources) => {
                setAsk({ sources })
                setNeedSource(sources.length === 0)
              }}
              options={SOURCE_KINDS.map((k) => ({
                value: k,
                title: t(`search.sources.${k}.name`),
                icon: KIND_ICON[k],
                description: t(`search.sources.${k}.desc`),
              }))}
            />
            <p className={s.err} role="alert" hidden={!needSource}>
              <Icon name="warn" size={14} />
              {t('search.ask.sourceRequired')}
            </p>
          </Section>

          <Section numbered={false}>
            <details className={r.adv} open={optionsOpen}>
              <summary>
                <Icon name="chevron" />
                {t('search.ask.options')}
                <small>{t('search.ask.optionsSummary')}</small>
              </summary>
              <div className={r.advGrid}>
                <div className={s.two}>
                  <div className={s.field}>
                    <label htmlFor="search-lang">{t('search.ask.language')}</label>
                    <select
                      id="search-lang"
                      className={s.input}
                      value={ask.lang}
                      onChange={(e) => {
                        setAsk({ lang: e.target.value as SearchLanguage })
                      }}
                    >
                      {LANGUAGES.map((l) => (
                        <option key={l} value={l}>
                          {l === 'auto' ? t('search.lang.optionAuto') : cap(t(`search.lang.${l}`))}
                        </option>
                      ))}
                    </select>
                    <p className={s.hint}>{t('search.ask.languageHint')}</p>
                  </div>
                  <div className={s.field}>
                    <label htmlFor="search-instr">{t('search.ask.instructions')}</label>
                    <input
                      id="search-instr"
                      className={s.input}
                      value={ask.instr}
                      placeholder={t('search.ask.instructionsPlaceholder')}
                      onChange={(e) => {
                        setAsk({ instr: e.target.value })
                      }}
                    />
                    <p className={s.hint}>{t('search.ask.instructionsHint')}</p>
                  </div>
                </div>
              </div>
            </details>
          </Section>

          {failure && (
            <div className={r.cardPad}>
              <Notice tone="danger" alert>
                {failure}
              </Notice>
            </div>
          )}

          <div className={r.askFoot}>
            <div className={r.est}>
              <span>
                {t('search.ask.estimate')} <b>{t(`search.modes.${ask.mode}.time`)}</b> · <span>{t(`search.modes.${ask.mode}.pages`)}</span>{' '}
                {t('search.ask.estimateRead')}
              </span>
              <span className={s.hint}>{t('search.ask.estimateNote')}</span>
            </div>
            <Button type="submit" variant="primary" size="lg" icon="search" loading={create.isPending} disabled={down}>
              {t('search.ask.go')}
            </Button>
          </div>
        </form>

        <aside className={s.card} aria-labelledby="search-recent">
          <div className={r.sideH}>
            <h2 id="search-recent">{t('search.ask.recent')}</h2>
            <Link to="/search/history">{t('search.ask.allHistory')}</Link>
          </div>
          {recent.length > 0 ? (
            <ul className={r.recent}>
              {recent.map((x) => (
                <li key={x.id}>
                  <Link to={`/search/ask/${x.id}`}>
                    <span className={r.rq}>{x.question}</span>
                    <span className={r.rm}>
                      {t(`search.modes.${x.mode}.name`)} · {t(`search.state.${x.state}`).toLowerCase()} ·{' '}
                      {dayGroup(x.createdAt) === 'today'
                        ? t('search.ask.todayAt', { time: new Date(x.createdAt).toLocaleTimeString(i18n.language, { hour: '2-digit', minute: '2-digit' }) })
                        : whenText(x.createdAt, i18n.language)}
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          ) : (
            <p className={r.sidenote}>{t('search.ask.recentEmpty')}</p>
          )}
        </aside>
      </div>
    </>
  )
}
