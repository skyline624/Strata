import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useSearchParams } from 'react-router'
import { api, errorMessage } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { useToast } from '../../ui/Toast'
import { GpuNote } from '../media/gates'
import { useDraft } from '../media/draft'
import { KeyValue, Section, TextArea } from '../media/kit'
import s from '../media/Studio.module.css'
import { useTaskRun } from '../media/run'
import { hhmm } from '../media/util'
import { MobileBar } from './Bits'
import { abcExample } from './abc'
import { LyricsEditor, FlagRow } from './LyricsEditor'
import {
  analyze,
  autoTitle,
  cfgFor,
  draftFromSong,
  estimateOfSong,
  estimateSeconds,
  hasTag,
  humanSeconds,
  initialDraft,
  lyricsText,
  presetOf,
  songTitle,
  TAG_GROUPS,
  toggleTag,
  type SongDraft,
} from './lyrics'
import { MusicHeader } from './MusicHeader'
import { ScoreEditor } from './ScoreEditor'
import { PlaylistDialog, ScoreDialog } from './SongDialogs'
import { LicenceLink, SongGate } from './SongGate'
import { SongLibrary } from './SongLibrary'
import { SongRun, type RunRef } from './SongRun'
import { SongSettings } from './SongSettings'
import type { SongHandlers } from './SongActions'
import {
  LIMITS,
  SONG_STAGES,
  useDeleteSong,
  useMusicModels,
  useSong,
  useSongs,
  useStartScore,
  useSongModels,
  useStartSong,
  useVarySong,
  type ScoreBody,
  type Song,
  type SongBody,
  undoDelay,
} from './songs-api'
import c from './Songs.module.css'

const FORM_ID = 'song-form'
const INITIAL = initialDraft()
const NO_RUN: { run: RunRef | null } = { run: null }

/** The body that would make this song again. */
const bodyOf = (x: Song): SongBody => ({
  model: x.modelId,
  lyrics: x.lyrics,
  style: x.style,
  chainOfThought: x.chainOfThought,
  steps: x.steps,
  ...(x.cfg !== null && { cfg: x.cfg }),
  ...(x.seed !== null && { seed: x.seed }),
  ...(x.abcScore && { abcScore: x.abcScore }),
})

/** `/music/create`: the licence gate, then the form (style, lyrics, score, quality), the run, the result and the library. */
export function SongCreatePage() {
  const { t, i18n } = useTranslation()
  const toast = useToast()
  const [params, setParams] = useSearchParams()
  const [d, setDraft, savedAt] = useDraft('sia.music.song', INITIAL)
  const [runs, setRuns] = useDraft('sia.music.song.run', NO_RUN)
  const run = runs.run
  const view = useTaskRun(run?.taskId ?? null, run?.kind === 'score' ? ['abc'] : SONG_STAGES, run?.estimate ?? 0)
  const models = useMusicModels()
  const model = models.data?.[0]
  const gate = useSongModels(model?.engineId)
  const songs = useSongs()
  const start = useStartSong()
  const score = useStartScore()
  const vary = useVarySong()
  const del = useDeleteSong()
  const [playlistFor, setPlaylistFor] = useState<Song | null>(null)
  const [scoreFor, setScoreFor] = useState<Song | null>(null)
  const [hidden, setHidden] = useState<ReadonlySet<string>>(() => new Set())
  const timers = useRef(new Map<string, ReturnType<typeof setTimeout>>())

  const A = analyze(d)
  const busy = run !== null && view.active
  const sections = Array.isArray(d.sections) ? d.sections : []

  const patch = useCallback(
    (p: Partial<SongDraft>) => {
      setDraft((prev) => {
        const next = { ...prev, ...p }
        if (next.cfgAuto) next.cfg = cfgFor(next.abcOn)
        return next
      })
    },
    [setDraft],
  )
  const setRun = useCallback(
    (r: RunRef | null) => {
      setRuns({ run: r })
    },
    [setRuns],
  )
  const toForm = () => {
    document.getElementById(FORM_ID)?.scrollIntoView?.({ block: 'start' })
  }

  // ?song=<id>: the form takes the settings of that song.
  const songParam = params.get('song')
  const fromUrl = useSong(songParam)
  useEffect(() => {
    if (!songParam || !fromUrl.data) return
    setDraft(draftFromSong(fromUrl.data))
    setParams({}, { replace: true })
    toast.show(t('music.song.reused', { title: songTitle(fromUrl.data, t('music.song.untitled')) }), 'ok')
  }, [songParam, fromUrl.data, setDraft, setParams, toast, t])
  useEffect(() => {
    if (songParam && fromUrl.isError) setParams({}, { replace: true })
  }, [songParam, fromUrl.isError, setParams])

  // A deletion not yet sent leaves with the page: leaving confirms it.
  useEffect(() => {
    const pending = timers.current
    return () => {
      for (const [id, timer] of pending) {
        clearTimeout(timer)
        void api<void>(`/api/music/songs/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => undefined)
      }
      pending.clear()
    }
  }, [])

  const secs = Math.max(30, A.seconds)
  const estimate = estimateSeconds(secs, { steps: d.steps, cot: d.cot, cfg: d.cfg, abcOn: d.abcOn })
  const blocker = busy ? 'busy' : (A.blockers[0] ?? null)
  const weightsMissing = gate.loaded && gate.needWeights

  const launch = (body: SongBody, seconds = estimate) => {
    start.mutate(body, {
      onSuccess: (x) => {
        setRun({ kind: 'song', taskId: x.taskId, songId: x.id, body, estimate: seconds, abcGiven: Boolean(body.abcScore) })
      },
    })
  }
  const launchScore = (body: ScoreBody, seconds = Math.round(estimate * 0.12)) => {
    score.mutate(body, {
      onSuccess: (x) => {
        setRun({ kind: 'score', taskId: x.taskId, songId: null, body, estimate: seconds, abcGiven: false })
      },
    })
  }

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (blocker || weightsMissing || gate.needLicense.length > 0) return
    launch({
      ...(model && { model: model.id }),
      lyrics: lyricsText(sections),
      style: d.style.trim(),
      chainOfThought: d.cot,
      steps: d.steps,
      cfg: d.cfg,
      seed: d.seed,
      ...(d.abcOn && d.abc.trim() && { abcScore: d.abc }),
    })
  }

  const scoreOnly = () => {
    if (A.blockers.includes('noStyle') || busy) {
      toast.show(t('music.song.abc.needStyle'), 'danger')
      return
    }
    if (d.cot === 'off') {
      toast.show(t('music.song.block.abcNeedsCot'), 'danger')
      return
    }
    launchScore({
      ...(model && { model: model.id }),
      ...(A.chars > 0 && sections.some((x) => x.x.trim()) && { lyrics: lyricsText(sections) }),
      style: d.style.trim(),
      chainOfThought: d.cot,
      seed: d.seed,
    })
  }

  const handlers: SongHandlers = {
    busy: busy || vary.isPending,
    reuse: (x) => {
      setDraft(draftFromSong(x))
      toast.show(t('music.song.reused', { title: songTitle(x, t('music.song.untitled')) }), 'ok')
      toForm()
    },
    vary: (x) => {
      vary.mutate(
        { id: x.id },
        {
          onSuccess: (next) => {
            setRun({ kind: 'song', taskId: next.taskId, songId: next.id, body: bodyOf(next), estimate: estimateOfSong(next), abcGiven: next.abcScore !== null })
            toast.show(t('music.song.varied'), 'ok')
          },
          onError: (e) => {
            toast.show(errorMessage(e, t('music.song.startFailed')), 'danger')
          },
        },
      )
    },
    toPlaylist: setPlaylistFor,
    showScore: setScoreFor,
    remove: (x) => {
      const title = songTitle(x, t('music.song.untitled'))
      const show = (on: boolean) => {
        setHidden((h) => {
          const next = new Set(h)
          if (on) next.add(x.id)
          else next.delete(x.id)
          return next
        })
      }
      show(true)
      timers.current.set(
        x.id,
        setTimeout(() => {
          timers.current.delete(x.id)
          del.mutate(x.id, {
            onSuccess: () => {
              if (run?.songId === x.id) setRun(null)
              show(false)
            },
            onError: (e) => {
              show(false)
              toast.show(errorMessage(e, t('music.song.del.failed')), 'danger')
            },
          })
        }, undoDelay.ms),
      )
      toast.show(t('music.song.del.done', { title }), 'neutral', {
        label: t('music.undo'),
        run: () => {
          clearTimeout(timers.current.get(x.id))
          timers.current.delete(x.id)
          show(false)
        },
      })
    },
  }

  const visible = songs.data?.filter((x) => !hidden.has(x.id))

  const takeScore = (abc: string) => {
    patch({ abcOn: true, abc, abcGen: false })
    setScoreFor(null)
    toast.show(t('music.song.abc.taken'), 'ok')
    queueMicrotask(() => document.getElementById('song-abc')?.scrollIntoView?.({ block: 'center' }))
  }

  const head = <MusicHeader title={t('music.song.title')} lead={t('music.song.lead')} />

  if (models.isError || (models.isSuccess && models.data.length === 0)) {
    return (
      <>
        {head}
        <Notice tone="danger" alert title={t('music.song.noModel')}>
          {models.isError ? errorMessage(models.error, t('music.song.noModelHelp')) : t('music.song.noModelHelp')}
        </Notice>
      </>
    )
  }

  if (gate.loaded && gate.needLicense.length > 0) {
    return (
      <>
        {head}
        <SongGate pending={gate.needLicense} installed={gate.list} />
      </>
    )
  }

  const preset = presetOf(d)
  const why = blocker ? t(`music.song.block.${blocker}`) : ''
  const go = (
    <Button type="submit" form={FORM_ID} variant="primary" size="lg" icon="sparkle" disabled={blocker !== null || weightsMissing || start.isPending}>
      {t('music.song.go')}
    </Button>
  )
  const estText = A.seconds ? `≈ ${humanSeconds(estimate)}` : '—'

  return (
    <>
      {head}
      <div className={c.licbar}>
        <Icon name="lock" size={16} />
        <span className={c.licText}>
          <b>{t('music.song.licence')}</b> {t('music.song.licBar.text')}
        </span>
        <LicenceLink>{t('music.song.licBar.link')}</LicenceLink>
      </div>
      {run && (
        <SongRun
          run={run}
          view={view}
          handlers={handlers}
          retrying={start.isPending || score.isPending}
          onClose={() => {
            setRun(null)
          }}
          onRetry={() => {
            if (run.kind === 'score') launchScore(run.body as ScoreBody, run.estimate)
            else launch(run.body as SongBody, run.estimate)
          }}
          onRetryDraft={() => {
            const body = run.body as SongBody
            const { abcScore: _dropped, ...rest } = body
            patch({ steps: 12, cot: 'off', abcOn: false, cfgAuto: true })
            launch(
              { ...rest, steps: 12, chainOfThought: 'off', cfg: cfgFor(false) },
              estimateSeconds(secs, { steps: 12, cot: 'off', cfg: cfgFor(false), abcOn: false }),
            )
          }}
          onFixLyrics={() => {
            setRun(null)
            const el = document.getElementById('song-lyrics-h')
            el?.scrollIntoView?.({ block: 'start' })
            el?.closest('section')?.querySelector<HTMLElement>('textarea, select, button')?.focus({ preventScroll: true })
          }}
          onScore={(abc) => {
            patch({ abcOn: true, abc, abcGen: true })
            toast.show(t('music.song.abc.ready'), 'ok')
            queueMicrotask(() => document.getElementById('song-abc')?.scrollIntoView?.({ block: 'center' }))
          }}
        />
      )}
      <div className={s.createGrid}>
        <form id={FORM_ID} className={`${s.card} ${s.form}`} noValidate autoComplete="off" aria-label={t('music.song.formAria')} onSubmit={submit}>
          <Section
            title={t('music.song.style.title')}
            tag={t('music.song.style.tag')}
            right={`${new Intl.NumberFormat(i18n.language).format(d.style.length)} / ${new Intl.NumberFormat(i18n.language).format(LIMITS.style)}`}
            sub={t('music.song.style.sub')}
          >
            <TextArea
              label={t('music.song.style.label')}
              rows={2}
              maxLength={LIMITS.style}
              spellCheck={false}
              value={d.style}
              aria-describedby={'song-style-w'}
              onChange={(e) => {
                patch({ style: e.target.value })
              }}
            />
            <div id={'song-style-w'} className={c.fwarn}>
              {A.styleFlags.map((f) => (
                <FlagRow key={f.id} flag={f} />
              ))}
            </div>
            <div className={c.tagpick}>
              {TAG_GROUPS.map((g) => (
                <fieldset key={g.id} className={c.tg}>
                  <legend>{t(`music.song.tags.${g.id}`)}</legend>
                  <div className={s.chips}>
                    {g.tags.map((tag) => (
                      <button
                        key={tag}
                        type="button"
                        className={`${s.chip} ${c.chipS}`}
                        aria-pressed={hasTag(d.style, tag)}
                        onClick={() => {
                          patch({ style: toggleTag(d.style, tag) })
                        }}
                      >
                        {tag}
                      </button>
                    ))}
                  </div>
                </fieldset>
              ))}
            </div>
          </Section>

          <section className={s.sec} aria-labelledby="song-lyrics-h">
            <header>
              <h2 id="song-lyrics-h">
                {t('music.song.lyrics.title')}
                <span className={s.tag}>{t('music.song.lyrics.tag')}</span>
                <span className={s.right}>
                  {t('music.song.lyrics.count', { sections: sections.length, chars: new Intl.NumberFormat(i18n.language).format(A.chars), max: new Intl.NumberFormat(i18n.language).format(LIMITS.lyrics) })}
                </span>
              </h2>
              <p className={s.sub}>{t('music.song.lyrics.sub')}</p>
            </header>
            <LyricsEditor
              sections={sections}
              analysis={A}
              onChange={(next) => {
                setDraft((prev) => ({ ...prev, sections: typeof next === 'function' ? next(prev.sections) : next }))
              }}
            />
          </section>

          <Section title={t('music.song.abc.title')} tag={t('music.optional')} sub={t('music.song.abc.sub')}>
            <ScoreEditor
              on={d.abcOn}
              abc={d.abc}
              generated={d.abcGen}
              busy={busy || score.isPending}
              onToggle={(on) => {
                patch({ abcOn: on })
              }}
              onEdit={(abc) => {
                patch({ abc, abcGen: false })
              }}
              onExample={() => {
                patch({ abc: abcExample(autoTitle(sections, t('music.song.untitled'))), abcGen: false })
              }}
              onScoreOnly={scoreOnly}
            />
            {score.isError && (
              <Notice tone="danger" alert>
                {errorMessage(score.error, t('music.song.startFailed'))}
              </Notice>
            )}
          </Section>

          <SongSettings draft={d} songSecs={A.seconds} patch={patch} />
        </form>

        <aside className={`${s.card} ${s.launch}`} aria-labelledby="song-sum-h">
          <h2 id="song-sum-h">{t('music.summary')}</h2>
          <KeyValue
            rows={[
              [
                t('music.song.sum.style'),
                d.style.trim() ? (
                  <span key="v" className={c.trunc}>
                    {d.style.trim()}
                  </span>
                ) : (
                  <span key="v" className={s.muted}>
                    {t('music.song.sum.toWrite')}
                  </span>
                ),
              ],
              [t('music.song.sum.lyrics'), t('music.song.sum.sections', { count: sections.length })],
              [t('music.song.sum.score'), d.abcOn ? (d.abc.trim() ? t('music.song.sum.scoreGiven') : t('music.song.sum.toWrite')) : t('music.song.sum.scoreModel')],
              [t('music.song.sum.setting'), preset ? t(`music.song.preset.${preset}.name`) : t('music.song.custom')],
              [t('music.song.sum.seed'), String(d.seed)],
              [t('music.song.sum.duration'), A.seconds ? `≈ ${humanSeconds(A.seconds)}` : '—'],
            ]}
          />
          <div className={s.est}>
            <div>
              <span className={s.muted} style={{ fontSize: 'var(--text-sm)' }}>
                {t('music.estimate')}
              </span>
              <small>{t('music.song.sum.perMinute', { time: humanSeconds(estimateSeconds(60, { steps: d.steps, cot: d.cot, cfg: d.cfg, abcOn: d.abcOn })) })}</small>
            </div>
            <span className={s.estBig}>{estText}</span>
          </div>
          <GpuNote engineId={model?.engineId} />
          {weightsMissing && (
            <Notice tone="warn" title={t('studio.gate.weightsTitle')}>
              {t('studio.gate.weights')} <Link to="/admin/models">{t('studio.gate.weightsLink')}</Link>
            </Notice>
          )}
          <Badge tone="warn">
            <Icon name="lock" size={12} /> {t('music.song.licence')}
          </Badge>
          <div className={s.goDesktop}>
            <Button type="submit" form={FORM_ID} variant="primary" size="lg" block icon="sparkle" loading={start.isPending} disabled={blocker !== null || weightsMissing}>
              {t('music.song.go')}
            </Button>
          </div>
          <p className={`${s.hint} ${s.goDesktop}`} role="status">
            {weightsMissing && !blocker ? t('studio.gate.weights') : why}
          </p>
          {savedAt && (
            <p className={s.saved}>
              <Icon name="check" size={14} />
              {t('studio.summary.saved', { time: hhmm(savedAt, i18n.language) })}
            </p>
          )}
        </aside>
      </div>
      {start.isError && (
        <Notice tone="danger" alert title={t('music.song.startFailed')}>
          {errorMessage(start.error, t('common.saveFailed'))}
        </Notice>
      )}
      <MobileBar label={blocker ? why : t('music.estimate')} value={blocker ? '' : estText}>
        {go}
      </MobileBar>

      <SongLibrary songs={visible} pending={songs.isPending} error={songs.error} handlers={handlers} fresh={run?.songId ?? null} />

      <PlaylistDialog
        song={playlistFor}
        title={playlistFor ? songTitle(playlistFor, t('music.song.untitled')) : ''}
        onClose={() => {
          setPlaylistFor(null)
        }}
      />
      <ScoreDialog
        song={scoreFor}
        title={scoreFor ? songTitle(scoreFor, t('music.song.untitled')) : ''}
        onClose={() => {
          setScoreFor(null)
        }}
        onUse={takeScore}
      />
    </>
  )
}
