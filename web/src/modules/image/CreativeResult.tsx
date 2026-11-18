import { Link } from 'react-router'
import { useTask, useTaskLive, useCancelTask } from '../../api/queries'
import { Button } from '../../ui/Button'

export function CreativeResult({ id, place }: { id: string; place?: (mediaId: string) => void }) {
  const task = useTask(id)
  const active = task.data?.state === 'Queued' || task.data?.state === 'Running'
  useTaskLive(id, active)
  const cancel = useCancelTask()
  const result = task.data?.resultJson ? JSON.parse(task.data.resultJson) as { mediaId?: string; renderId?: string; loraId?: string; name?: string } : null
  const mediaId = result?.mediaId
  return <div role="status"><Link to={`/tasks/${id}`}>{task.data?.stage || 'Traitement'} · {task.data?.state}</Link>
    {active && <Button onClick={() => cancel.mutate(id)}>Annuler</Button>}
    {(task.error || task.data?.error || cancel.error) && <p role="alert">{task.error?.message || task.data?.error || cancel.error?.message}</p>}
    {result?.renderId && <a href={`/api/media/${result.renderId}`}>Ouvrir le rendu final</a>}
    {result?.loraId && <p>LoRA « {result.name} » publié dans le registre.</p>}
    {mediaId && place && <Button onClick={() => place(mediaId)}>Placer le modèle dans la scène</Button>}
  </div>
}
