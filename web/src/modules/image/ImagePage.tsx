import { useTranslation } from 'react-i18next'
import { useDraft } from '../media/draft'
import { useTaskRun } from '../media/run'
import { StudioLayout } from '../media/StudioLayout'
import { useImageLibrary } from './useLibrary'
import { INITIAL_CREATE, STAGE_KEYS, type ActiveRun, type ImageContext } from './studio'

const NO_RUN: { run: ActiveRun | null } = { run: null }

/** Layout of the Image module: header, tabs, and the state the two spaces share. */
export function ImagePage() {
  const { t } = useTranslation()
  const [create, setCreate, createSavedAt] = useDraft('sia.image.create', INITIAL_CREATE)
  const [runs, setRuns] = useDraft('sia.image.run', NO_RUN)
  const library = useImageLibrary()
  const runView = useTaskRun(runs.run?.taskId ?? null, STAGE_KEYS, (runs.run?.minutes ?? 0) * 60)

  const context: ImageContext = {
    create,
    setCreate,
    createSavedAt,
    run: runs.run,
    setRun: (run) => {
      setRuns({ run })
    },
    runView,
  }

  const activity =
    runView.active && runs.run
      ? {
          to: '/image/create',
          text: runView.state === 'Running' ? t('image.activity.running', { pct: Math.floor(runView.pct) }) : t('image.activity.queued'),
        }
      : null

  return (
    <StudioLayout
      module="image"
      context={context}
      activity={activity}
      tabs={[
        { key: 'create', icon: 'sparkle' },
        { key: 'characters', icon: 'folder' },
        { key: 'scene', icon: 'folder' },
        { key: 'library', icon: 'folder', count: library.items.length },
      ]}
    />
  )
}
