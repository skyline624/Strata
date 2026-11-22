import { useTranslation } from 'react-i18next'
import { useDraft } from '../media/draft'
import { useTaskRun } from '../media/run'
import { StudioLayout } from '../media/StudioLayout'
import { useVideoLibrary } from './useLibrary'
import { INITIAL_CREATE, INITIAL_MONTAGE, STAGE_KEYS, type ActiveRun, type VideoContext } from './studio'

const NO_RUNS: { run: ActiveRun | null; renderRun: ActiveRun | null } = { run: null, renderRun: null }

/** Layout of the Video module: header, tabs, and the state the three spaces share. */
export function VideoPage() {
  const { t } = useTranslation()
  const [create, setCreate, createSavedAt] = useDraft('sia.video.create', INITIAL_CREATE)
  const [montage, setMontage] = useDraft('sia.video.montage', INITIAL_MONTAGE)
  const [runs, setRuns] = useDraft('sia.video.runs', NO_RUNS)
  const library = useVideoLibrary()
  const gen = useTaskRun(runs.run?.taskId ?? null, STAGE_KEYS, (runs.run?.minutes ?? 0) * 60)
  const render = useTaskRun(runs.renderRun?.taskId ?? null, [], 0)

  const context: VideoContext = {
    create,
    setCreate,
    createSavedAt,
    montage,
    setMontage,
    run: runs.run,
    runView: gen,
    setRun: (run) => {
      setRuns((r) => ({ ...r, run }))
    },
    renderRun: runs.renderRun,
    setRenderRun: (renderRun) => {
      setRuns((r) => ({ ...r, renderRun }))
    },
  }

  const activity = gen.active && runs.run
    ? { to: '/video/create', text: gen.state === 'Running' ? t('video.activity.running', { pct: Math.floor(gen.pct) }) : t('video.activity.queued') }
    : render.active && runs.renderRun
      ? { to: '/video/montage', text: t('video.activity.rendering', { pct: Math.floor(render.pct) }) }
      : null

  return (
    <StudioLayout
      module="video"
      context={context}
      activity={activity}
      tabs={[
        { key: 'create', icon: 'sparkle' },
        { key: 'guided', icon: 'folder' },
        { key: 'library', icon: 'folder', count: library.items.length },
        { key: 'montage', icon: 'scissors' },
        { key: 'train', icon: 'sliders' },
      ]}
    />
  )
}
