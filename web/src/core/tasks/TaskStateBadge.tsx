import { useTranslation } from 'react-i18next'
import type { TaskState } from '../../api/types'
import { Badge, type Tone } from '../../ui/Badge'

const TONES: Record<TaskState, Tone> = {
  Queued: 'neutral',
  Running: 'accent',
  Succeeded: 'ok',
  Failed: 'danger',
  Cancelled: 'warn',
}

export function TaskStateBadge({ state }: { state: TaskState }) {
  const { t } = useTranslation()
  return <Badge tone={TONES[state]}>{t(`tasks.states.${state}`)}</Badge>
}
