import { useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { api } from '../../api/client'
import { keys, useTaskLive } from '../../api/queries'
import type { TaskInfo, TaskState } from '../../api/types'

export interface RunView {
  task: TaskInfo | undefined
  /** Queued or running (or not loaded yet). */
  active: boolean
  state: TaskState | undefined
  /** 0..100 */
  pct: number
  /** Index in the stage list. */
  stage: number
  /** "denoise 3/6" -> {3, 6}. */
  step: { n: number; total: number } | null
  /** Seconds left, measured from the pace so far (or the estimate before any progress). */
  etaSeconds: number
}

const ENDED: readonly TaskState[] = ['Succeeded', 'Failed', 'Cancelled']
export const isEnded = (s: TaskState | undefined) => s !== undefined && ENDED.includes(s)

/**
 * Follows a brain task: first fetch, then the SSE stream. The engine reports its stage as a key
 * ("encode", "denoise 3/6", "decode", "mux"); `stageKeys` maps it to a step of the card.
 */
export function useTaskRun(taskId: string | null, stageKeys: readonly string[], estimateSeconds: number): RunView {
  const id = taskId ?? ''
  const query = useQuery({
    queryKey: keys.task(id),
    queryFn: () => api<TaskInfo>(`/api/tasks/${id}`),
    enabled: taskId !== null,
    // The SSE stream is the fast path; polling keeps the card right when it is cut.
    refetchInterval: (q) => (q.state.data && isEnded(q.state.data.state) ? false : 5000),
  })
  const task = query.data
  const active = taskId !== null && !isEnded(task?.state)
  useTaskLive(id, active)

  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const timer = setInterval(() => {
      setNow(Date.now())
    }, 1000)
    return () => {
      clearInterval(timer)
    }
  }, [active])

  const pct = task && task.progressTotal > 0 ? Math.min(100, (task.progressDone / task.progressTotal) * 100) : 0
  const stageText = task?.stage ?? ''
  const byKey = stageKeys.findIndex((k) => stageText.startsWith(k))
  const stage = byKey >= 0 ? byKey : Math.min(stageKeys.length - 1, Math.floor((pct / 100) * stageKeys.length))
  const m = /(\d+)\s*\/\s*(\d+)/.exec(stageText)
  const step = m?.[1] && m[2] ? { n: Number(m[1]), total: Number(m[2]) } : null

  const started = task?.startedAt ? new Date(task.startedAt).getTime() : null
  const elapsed = started ? Math.max(0, (now - started) / 1000) : 0
  const etaSeconds = pct >= 3 && elapsed > 0 ? (elapsed * (100 - pct)) / pct : estimateSeconds * (1 - pct / 100)

  return { task, active, state: task?.state, pct, stage, step, etaSeconds }
}
