import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router'
import { ApiError, errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Dialog } from '../../ui/Dialog'
import { EmptyState } from '../../ui/EmptyState'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { ConfirmDialog, type Confirm } from '../audio/ConfirmDialog'
import s from '../media/Studio.module.css'
import {
  useAssemble,
  useDeletePlaylist,
  usePatchPlaylist,
  usePlaylist,
  useRenderVideo,
  useStartDraft,
  useTakeInfo,
  type PlaylistDetail,
} from './api'
import { ComposeStep } from './ComposeStep'
import { DraftStatus } from './DraftStatus'
import { JobCard } from './JobCard'
import { LinkButton } from './LinkButton'
import { MusicHeader } from './MusicHeader'
import m from './Music.module.css'
import { PublishStep } from './PublishStep'
import { TracksStep } from './TracksStep'
import { length, progressOf, sourceTitle, STEPS, type StepKey } from './util'
import { totalSeconds } from './chapters'

function Stepper({ playlist, current, info }: { playlist: PlaylistDetail; current: StepKey; info: ReturnType<typeof useTakeInfo> }) {
  const { t } = useTranslation()
  const p = progressOf(playlist)
  const a = playlist.assembly
  const kept = playlist.tracks.filter((x) => x.retainedTakeMediaId)
  const seconds = totalSeconds(
    kept.map((x) => info.get(x.retainedTakeMediaId ?? '')?.durationSeconds ?? 0),
    a.fadeSeconds,
  )
  const sub = [
    playlist.trackCount > 0 ? t('music.stepper.kept', { k: playlist.retainedCount, n: playlist.trackCount }) : t('music.stepper.noTrack'),
    a.mediaId ? `${a.format.toUpperCase()}${seconds > 0 ? ` · ${length(seconds)}` : ''}` : p.done[0] ? t('music.stepper.todo') : t('music.stepper.waitTakes'),
    p.done[2] ? t('music.stepper.videoReady') : a.mediaId ? t('music.stepper.toPrepare') : t('music.stepper.afterCompose'),
  ]
  return (
    <ol className={m.stepper} aria-label={t('music.stepper.label')}>
      {STEPS.map((k, i) => {
        const locked = i === 2 && !a.mediaId
        const done = p.done[i] ?? false
        return (
          <li key={k} className={`${m.st} ${done ? m.stDone : ''} ${locked ? m.stLocked : ''}`}>
            <Link to={`/music/playlists/${playlist.id}?step=${k}`} aria-current={k === current ? 'step' : undefined}>
              <span className={m.dn} aria-hidden="true">
                {done ? <Icon name="check" /> : locked ? <Icon name="lock" /> : i + 1}
              </span>
              <span className={m.tt}>{t(`music.steps.${k}`)}</span>
              <span className={m.ss}>
                {sub[i]}
                {done && <span className="sr-only"> : {t('music.stepper.done')}</span>}
                {locked && <span className="sr-only"> : {t('music.stepper.locked')}</span>}
              </span>
            </Link>
          </li>
        )
      })}
    </ol>
  )
}

function RenameDialog({ playlist, open, onClose }: { playlist: PlaylistDetail; open: boolean; onClose: () => void }) {
  const { t } = useTranslation()
  const toast = useToast()
  const patch = usePatchPlaylist(playlist.id)
  const [name, setName] = useState(playlist.name)
  const [source, setSource] = useState(sourceTitle(playlist.source) || playlist.source)
  const [tried, setTried] = useState(false)
  const save = (e: FormEvent) => {
    e.preventDefault()
    if (!name.trim()) {
      setTried(true)
      return
    }
    patch.mutate(
      { name: name.trim(), source },
      {
        onSuccess: () => {
          toast.show(t('music.rename.done'), 'ok')
          onClose()
        },
      },
    )
  }
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={t('music.rename.title')}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button variant="primary" type="submit" form="music-rename" loading={patch.isPending}>
            {t('common.save')}
          </Button>
        </>
      }
    >
      <form id="music-rename" noValidate onSubmit={save} className={m.dlgForm}>
        {patch.isError && (
          <Notice tone="danger" alert>
            {errorMessage(patch.error, t('common.saveFailed'))}
          </Notice>
        )}
        <div className={s.field}>
          <label htmlFor="music-rn">{t('music.new.name')}</label>
          <input
            id="music-rn"
            className={`${s.input} ${tried && !name.trim() ? s.invalid : ''}`}
            value={name}
            maxLength={100}
            aria-invalid={tried && !name.trim() ? true : undefined}
            onChange={(e) => {
              setName(e.target.value)
            }}
          />
        </div>
        <div className={s.field}>
          <label htmlFor="music-rs">{t('music.new.source')}</label>
          <input
            id="music-rs"
            className={s.input}
            value={source}
            placeholder={t('music.new.sourcePlaceholder')}
            onChange={(e) => {
              setSource(e.target.value)
            }}
          />
        </div>
      </form>
    </Dialog>
  )
}

/** `/music/playlists/:id`: the three steps of one playlist, the progress cards of its jobs on top. */
export function PlaylistPage() {
  const { id = '' } = useParams()
  const { t } = useTranslation()
  const toast = useToast()
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  const query = usePlaylist(id)
  const playlist = query.data
  const patchMutation = usePatchPlaylist(id)
  const assemble = useAssemble(id)
  const render = useRenderVideo(id)
  const draft = useStartDraft(id)
  const del = useDeletePlaylist()
  const [dismissed, setDismissed] = useState<Set<string>>(() => new Set())
  const [renaming, setRenaming] = useState(false)
  const [confirm, setConfirm] = useState<Confirm | null>(null)
  const info = useTakeInfo(playlist?.tracks.flatMap((x) => x.takes) ?? [])

  const requested = params.get('step')
  const step: StepKey = (STEPS as string[]).includes(requested ?? '') ? (requested as StepKey) : playlist ? (STEPS[progressOf(playlist).current - 1] ?? 'morceaux') : 'morceaux'
  const goto = (to: StepKey) => {
    setParams({ step: to })
    window.scrollTo?.(0, 0)
  }
  const dismiss = (taskId: string | null) => {
    if (taskId) setDismissed((d) => new Set(d).add(taskId))
  }

  if (!playlist) {
    return (
      <>
        <MusicHeader title={t('music.spaces.playlists.title')} lead="" back={{ to: '/music/playlists', label: t('music.back') }} />
        {query.isError ? (
          query.error instanceof ApiError && query.error.status === 404 ? (
            <EmptyState icon="search" title={t('music.notFound')} action={<LinkButton to="/music/playlists">{t('music.back')}</LinkButton>}>
              {t('music.notFoundHelp')}
            </EmptyState>
          ) : (
            <Notice tone="danger" alert title={t('common.brainUnreachable')}>
              {errorMessage(query.error, t('common.brainUnreachableHelp'))}
            </Notice>
          )
        ) : (
          <SkeletonRows count={3} label={t('common.loading')} />
        )}
      </>
    )
  }

  const pub = playlist.publication
  const title = sourceTitle(playlist.source)
  const askDelete = () => {
    setConfirm({
      title: t('music.delete.title'),
      body: t('music.delete.body', { name: playlist.name, tracks: playlist.trackCount }),
      label: t('music.delete.confirm'),
      run: async () => {
        await del.mutateAsync(playlist.id)
        toast.show(t('music.delete.done', { name: playlist.name }), 'ok')
        void navigate('/music/playlists')
      },
    })
  }
  const patch = (body: Parameters<typeof patchMutation.mutate>[0]) => {
    patchMutation.mutate(body, {
      onError: (e) => {
        toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
      },
    })
  }

  const busyAssembly = playlist.assembly.job.state === 'Queued' || playlist.assembly.job.state === 'Running'
  const busyVideo = pub.video.state === 'Queued' || pub.video.state === 'Running'
  const busyDraft = pub.draft.state === 'Queued' || pub.draft.state === 'Running'

  return (
    <>
      <MusicHeader
        title={playlist.name}
        lead={title ? t('music.page.leadSource', { title }) : t('music.page.leadNone')}
        back={{ to: '/music/playlists', label: t('music.back') }}
        actions={
          <>
            <Button size="sm" variant="ghost" icon="pencil" onClick={() => { setRenaming(true) }}>
              {t('music.rename.button')}
            </Button>
            <Button size="sm" variant="ghost" icon="trash" onClick={askDelete}>
              {t('common.delete')}
            </Button>
          </>
        }
      />
      <Stepper playlist={playlist} current={step} info={info} />
      <JobCard
        kind="assembly"
        playlist={playlist}
        job={playlist.assembly.job}
        dismissed={playlist.assembly.job.taskId !== null && dismissed.has(playlist.assembly.job.taskId)}
        onDismiss={() => { dismiss(playlist.assembly.job.taskId) }}
        retrying={assemble.isPending}
        onRetry={() => { assemble.mutate({ format: playlist.assembly.format, fadeSeconds: playlist.assembly.fadeSeconds }) }}
      />
      <JobCard
        kind="video"
        playlist={playlist}
        job={pub.video}
        dismissed={pub.video.taskId !== null && dismissed.has(pub.video.taskId)}
        onDismiss={() => { dismiss(pub.video.taskId) }}
        retrying={render.isPending}
        onRetry={() => { render.mutate({ loopMode: pub.loopMode, loopFadeSeconds: pub.loopFadeSeconds }) }}
      />
      <DraftStatus
        playlist={playlist}
        job={pub.draft}
        dismissed={pub.draft.taskId !== null && dismissed.has(pub.draft.taskId)}
        onDismiss={() => { dismiss(pub.draft.taskId) }}
      />
      {step === 'morceaux' && (
        <TracksStep
          playlist={playlist}
          info={info}
          goto={goto}
          proposing={draft.isPending || busyDraft}
          onProposeTitles={() => {
            draft.mutate({ parts: ['trackTitles'] }, { onError: (e) => { toast.show(errorMessage(e, t('music.draft.startFailed')), 'danger') } })
          }}
        />
      )}
      {step === 'recomposer' && <ComposeStep playlist={playlist} info={info} goto={goto} assemble={assemble} busy={busyAssembly} />}
      {step === 'publication' && <PublishStep playlist={playlist} info={info} goto={goto} patch={patch} patching={patchMutation.isPending} busy={{ video: busyVideo, draft: busyDraft }} />}
      <RenameDialog key={String(renaming)} playlist={playlist} open={renaming} onClose={() => { setRenaming(false) }} />
      <ConfirmDialog target={confirm} onClose={() => { setConfirm(null) }} />
    </>
  )
}
