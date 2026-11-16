import { useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { useTask, useTaskLive } from '../../api/queries'
import type { TaskInfo } from '../../api/types'
import { TaskStateBadge } from '../../core/tasks/TaskStateBadge'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import s from './Audio.module.css'

interface Props {
  taskId: string
  label: string
  /** Called once when the task leaves Queued/Running. */
  onDone?: (task: TaskInfo) => void
}

/** Progress bar bound to a brain task (initial fetch + SSE). */
export function TaskProgress({ taskId, label, onDone }: Props) {
  const { t } = useTranslation()
  const task = useTask(taskId)
  const state = task.data?.state
  const active = state === undefined || state === 'Queued' || state === 'Running'
  useTaskLive(taskId, active)

  const done = useRef(onDone)
  useEffect(() => {
    done.current = onDone
  })
  const data = task.data
  useEffect(() => {
    if (data && data.state !== 'Queued' && data.state !== 'Running') done.current?.(data)
  }, [data?.state, data])

  if (!data) return null
  return (
    <div className={s.progress}>
      <div className={s.progressHead}>
        <span>{label}</span>
        <TaskStateBadge state={data.state} />
      </div>
      <Progress
        value={data.progressDone}
        max={data.progressTotal}
        label={label}
        tone={data.state === 'Failed' ? 'danger' : data.state === 'Succeeded' ? 'ok' : 'accent'}
      />
      {data.stage && <p className={s.muted}>{data.stage}</p>}
      {data.state === 'Failed' && (
        <Notice tone="danger" alert>
          {data.error ?? t('audio.progress.failed')}
        </Notice>
      )}
    </div>
  )
}
