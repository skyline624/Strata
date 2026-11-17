import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate, useParams } from 'react-router'
import { ApiError, errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { Skeleton } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { ConfirmDialog, type Confirm } from '../audio/ConfirmDialog'
import { isEnded, useTaskRun } from '../media/run'
import s from '../media/Studio.module.css'
import {
  citesNothing,
  durationSeconds,
  isActive,
  removedCount,
  searchKeys,
  sourcesOf,
  unsourcedCount,
  useCancelResearch,
  useContinueInChat,
  useCreateResearch,
  useDeleteResearch,
  useResearch,
  type Research,
} from './api'
import { LinkButton, Pill } from './bits'
import { useSearchContext } from './context'
import { useCopy } from './copy'
import { dur, hostOf, whenText } from './format'
import { citedText, parseMarkdown } from './markdown'
import { MarkdownView } from './MarkdownView'
import { RunPanel, type RunProgress } from './RunPanel'
import { SearchHeader } from './SearchHeader'
import { SourcePanel } from './Sources'
import { STAGES, parseStage } from './stage'
import r from './Search.module.css'

const ESTIMATE_SECONDS = { speed: 60, balanced: 180, quality: 300 }
const prefersReducedMotion = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches

/** Seconds since `since` while `on`, refreshed every second. */
function useElapsed(since: string, on: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!on) return
    const timer = setInterval(() => {
      setNow(Date.now())
    }, 1000)
    return () => {
      clearInterval(timer)
    }
  }, [on])
  return Math.max(0, (now - new Date(since).getTime()) / 1000)
}

/** One research: its progress while it runs, then the answer with its citations and the sources panel. */
export function ResearchPage() {
  const { t } = useTranslation()
  const { id = '' } = useParams()
  const research = useResearch(id)

  if (research.data) return <ResearchView research={research.data} />
  const missing = research.error instanceof ApiError && research.error.status === 404
  return (
    <>
      <SearchHeader title={t('search.answer.eyebrow')} />
      {research.isPending ? (
        <div role="status" aria-label={t('common.loading')} style={{ display: 'grid', gap: 'var(--space-3)' }}>
          <Skeleton height="3rem" />
          <Skeleton height="12rem" />
        </div>
      ) : (
        <div className={s.card}>
          <EmptyState
            icon="search"
            title={missing ? t('search.answer.missing') : t('search.answer.loadFailed')}
            action={<LinkButton to="/search/ask">{t('search.answer.new')}</LinkButton>}
          >
            {missing ? t('search.answer.missingHelp') : errorMessage(research.error, t('common.brainUnreachable'))}
          </EmptyState>
        </div>
      )}
    </>
  )
}

function ResearchView({ research }: { research: Research }) {
  const { t, i18n } = useTranslation()
  const navigate = useNavigate()
  const toast = useToast()
  const qc = useQueryClient()
  const copy = useCopy()
  const { setAsk } = useSearchContext()
  const cancel = useCancelResearch()
  const create = useCreateResearch()
  const del = useDeleteResearch()
  const chat = useContinueInChat()
  const run = useTaskRun(research.taskId, STAGES, ESTIMATE_SECONDS[research.mode])
  const running = isActive(research.state)
  const elapsed = useElapsed(research.createdAt, running)
  const [active, setActive] = useState<number | null>(null)
  const [peek, setPeek] = useState<number | null>(null)
  const [live, setLive] = useState('')
  const [confirm, setConfirm] = useState<Confirm | null>(null)

  // The stream tells at once that the task ended; the research is fetched again to show its final state.
  useEffect(() => {
    if (isEnded(run.state) && isActive(research.state)) void qc.invalidateQueries({ queryKey: searchKeys.one(research.id) })
  }, [run.state, research.state, research.id, qc])

  // A research that ends while it is on screen is announced.
  const before = useRef(research.state)
  useEffect(() => {
    if (isActive(before.current) && !isActive(research.state)) {
      setLive(research.state === 'Succeeded' ? t('search.live.done') : research.state === 'Cancelled' ? t('search.live.cancelled') : t('search.live.failed'))
    }
    before.current = research.state
  }, [research.state, t])

  const stage = parseStage(run.task?.stage)
  const progress: RunProgress = {
    index: research.state === 'Queued' ? -1 : stage ? STAGES.indexOf(stage.key) : research.answer ? 3 : 0,
    n: stage?.n ?? null,
    total: stage?.total ?? null,
    pct: run.pct,
  }

  const sources = useMemo(() => sourcesOf(research), [research])
  const bySource = useMemo(() => new Map(sources.map((x) => [x.index, x])), [sources])
  // The answer is final at the end; while it is written the server sends what exists so far.
  const text = research.answer ?? research.partialAnswer ?? ''
  const writing = running && !research.answer && text !== ''
  const parsed = useMemo(() => parseMarkdown(text, new Set(bySource.keys()), { streaming: writing }), [text, bySource, writing])
  const cited = [...parsed.cites.entries()]
    .sort(([a], [b]) => a - b)
    .flatMap(([n, count]) => {
      const source = bySource.get(n)
      return source ? [{ source, count }] : []
    })
  const others = research.trace.pages.filter((p) => p.status === 'read' && !(typeof p.index === 'number' && parsed.cites.has(p.index)))
  const readPages = research.trace.pages.filter((p) => p.status === 'read').length

  const pick = (n: number) => {
    setActive(n)
    const card = document.getElementById(`src-${String(n)}`)
    card?.scrollIntoView?.({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' })
    setLive(t('search.answer.picked', { n, title: card?.dataset['title'] ?? '' }))
  }
  const toggle = (n: number) => {
    const next = active === n ? null : n
    setActive(next)
    if (next !== null) document.querySelector(`[data-cite="${String(n)}"]`)?.scrollIntoView?.({ block: 'center', behavior: prefersReducedMotion() ? 'auto' : 'smooth' })
  }

  const asText = () =>
    `# ${research.question}\n\n${citedText(text, new Set(bySource.keys()))}\n\n${t('search.answer.sourcesList')}\n${cited.map(({ source }) => `[${String(source.index)}] ${source.title} — ${source.url}`).join('\n')}`

  const again = (mode = research.mode) => {
    create.mutate(
      { question: research.question, mode, sources: research.sources, ...(research.instructions && { instructions: research.instructions }) },
      {
        onSuccess: (started) => {
          void navigate(`/search/ask/${started.id}`)
        },
        onError: (e) => {
          toast.show(e instanceof ApiError && e.status === 429 ? t('search.ask.tooMany') : errorMessage(e, t('search.ask.failed')), 'danger')
        },
      },
    )
  }
  const edit = () => {
    setAsk({ q: research.question, mode: research.mode, sources: research.sources, lang: 'auto', instr: research.instructions ?? '' })
    void navigate('/search/ask')
  }
  const askDelete = () => {
    setConfirm({
      title: t('search.delete.title'),
      body: `${t('search.delete.body', { question: research.question })}${running ? ` ${t('search.delete.running')}` : ''}`,
      label: t('common.delete'),
      run: async () => {
        await del.mutateAsync(research.id)
        toast.show(t('search.delete.done'), 'ok')
        void navigate('/search/ask', { replace: true })
      },
    })
  }

  const hasText = parsed.blocks.length > 0
  const done = research.state === 'Succeeded'
  const stateTone = { Queued: 'neutral', Running: 'accent', Succeeded: 'ok', Failed: 'danger', Cancelled: 'neutral' } as const
  const language = research.language ? (new Intl.DisplayNames([i18n.language], { type: 'language' }).of(research.language) ?? research.language) : t('search.lang.auto')
  const seconds = durationSeconds(research)
  const unsourced = unsourcedCount(research)
  const removed = removedCount(research)

  return (
    <>
      <SearchHeader title={research.question} answer />
      <div className={r.meta}>
        <Pill tone={stateTone[research.state]} dot={!running} spin={running}>
          {t(`search.state.${research.state}`)}
        </Pill>
        <Pill icon={research.mode === 'speed' ? 'bolt' : research.mode === 'balanced' ? 'layers' : 'book'}>{t(`search.modes.${research.mode}.name`)}</Pill>
        <Pill>{research.sources.map((k) => t(`search.sources.${k}.name`)).join(', ')}</Pill>
        <Pill>{t('search.answer.language', { language })}</Pill>
        <span className={r.mt}>
          {research.trace.pages.length > 0 ? t('search.answer.pagesRead', { count: readPages, total: research.trace.pages.length }) : t('search.answer.noPage')}
          {cited.length > 0 && ` · ${t('search.answer.citedCount', { count: cited.length })}`}
          {seconds ? ` · ${dur(seconds)}` : ''} · {whenText(research.createdAt, i18n.language)}
        </span>
        {done && unsourced > 0 && (
          <Pill tone="warn" icon="warn" title={t('search.answer.unsourcedHelp')}>
            {t('search.answer.unsourced', { count: unsourced })}
          </Pill>
        )}
        {done && citesNothing(research) && (
          <Pill tone="warn" icon="warn">
            {t('search.answer.citesNothing')}
          </Pill>
        )}
        {done && removed > 0 && <Pill title={t('search.answer.removedHelp')}>{t('search.answer.removed', { count: removed })}</Pill>}
      </div>

      <RunPanel
        research={research}
        progress={progress}
        elapsed={elapsed}
        onCancel={() => {
          cancel.mutate(research.taskId, {
            onSuccess: () => {
              toast.show(t('search.run.cancelledToast'))
            },
          })
        }}
        cancelling={cancel.isPending}
        onAgain={() => {
          again()
        }}
        onEdit={edit}
        againPending={create.isPending}
      />

      <div className={r.rgrid}>
        <section className={s.card} aria-labelledby="search-answer-h">
          <header className={r.answerHead}>
            <div className={r.ah}>
              <h2 id="search-answer-h">{t('search.answer.title')}</h2>
              <span>
                {running
                  ? writing
                    ? t('search.answer.writing')
                    : t('search.answer.waitingSources')
                  : done
                    ? t('search.answer.citedCount', { count: cited.length })
                    : hasText
                      ? t('search.answer.incomplete')
                      : ''}
              </span>
            </div>
            {!running && (
              <div className={r.acts}>
                {hasText && (
                  <Button
                    size="sm"
                    icon="copy"
                    onClick={() => {
                      copy(asText(), t('search.answer.copied'))
                    }}
                  >
                    {t('search.answer.copy')}
                  </Button>
                )}
                {hasText && done && (
                  <>
                    <Button
                      variant="primary"
                      size="sm"
                      icon="chat"
                      loading={chat.isPending}
                      onClick={() => {
                        chat.mutate(
                          { question: research.question, answer: asText() },
                          {
                            onSuccess: (conversation) => {
                              void navigate(`/llm?c=${encodeURIComponent(conversation)}`)
                            },
                            onError: (e) => {
                              toast.show(errorMessage(e, t('search.answer.chatFailed')), 'danger')
                            },
                          },
                        )
                      }}
                    >
                      {t('search.answer.chat')}
                    </Button>
                    {research.mode === 'quality' ? (
                      <Button
                        size="sm"
                        icon="refresh"
                        loading={create.isPending}
                        onClick={() => {
                          again()
                        }}
                      >
                        {t('search.run.again')}
                      </Button>
                    ) : (
                      <Button
                        size="sm"
                        icon="layers"
                        loading={create.isPending}
                        onClick={() => {
                          again('quality')
                        }}
                      >
                        {t('search.answer.deeper')}
                      </Button>
                    )}
                  </>
                )}
                <Button variant="danger" size="sm" icon="trash" onClick={askDelete}>
                  {t('common.delete')}
                </Button>
              </div>
            )}
          </header>
          <div className={r.md} aria-busy={writing}>
            {hasText ? (
              <MarkdownView
                parsed={parsed}
                caret={writing}
                cites={{
                  domains: new Map(sources.map((x) => [x.index, hostOf(x.url)])),
                  active,
                  onCite: pick,
                  onPeek: setPeek,
                }}
              />
            ) : (
              <p className={r.mutedText}>{running ? t('search.answer.emptyRunning') : t('search.answer.emptyStopped')}</p>
            )}
          </div>
        </section>
        <SourcePanel
          cited={cited}
          others={others}
          running={running}
          active={active}
          peek={peek}
          onToggle={toggle}
          onCopyLink={(url) => {
            copy(url, t('search.answer.linkCopied'))
          }}
        />
      </div>

      <div className="sr-only" role="status" aria-live="polite">
        {live}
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
