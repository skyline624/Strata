import { act, fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test } from 'vitest'
import { db } from '../../mocks/db'
import { emitSse, FakeEventSource } from '../../test/fakeEventSource'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { installNodeFormData } from '../audio/testFormData'
import { addMedia, mediaMock, nowIso } from '../media/mocks'
import { installVideoModels, videoMock } from './mocks'
import type { Montage, Sequence } from './api'

installNodeFormData()

const taskUrl = (id: string) => `/api/tasks/${id}/events`

/** Push a task update through the (fake) SSE stream, like the brain does. */
async function pushTask(id: string, patch: Partial<(typeof db.tasks)[number]>) {
  await waitFor(() => {
    expect(FakeEventSource.openUrls()).toContain(taskUrl(id))
  })
  const task = db.tasks.find((x) => x.id === id)
  if (!task) throw new Error('no task')
  Object.assign(task, patch)
  act(() => {
    emitSse(taskUrl(id), task)
  })
}

function setup() {
  signInAsAdmin()
  installVideoModels()
}

/** A finished sequence with its video in the library. */
function seedSequence(id: string, prompt: string, over: Partial<Sequence> = {}) {
  const media = addMedia('video', { id: `v-${id}`, originalName: `${id}.mp4`, width: 768, height: 448, durationSeconds: 4 })
  const seq: Sequence = {
    id,
    engineId: 'video-h3',
    modelId: 'minimax-h3',
    mode: 'text',
    state: 'Succeeded',
    taskId: `done-${id}`,
    mediaId: media.id,
    parentSequenceId: null,
    seed: 42,
    params: { model: 'minimax-h3', prompt, width: 768, height: 432, frames: 96, fps: 24, steps: 6, seed: 42, turbo: true },
    createdAt: nowIso(),
    endedAt: nowIso(),
    error: null,
    ...over,
  }
  videoMock().sequences.push(seq)
  return seq
}

const generate = () => screen.findByRole('button', { name: t('video.go.cta') })
const promptBox = () => screen.findByLabelText(t('video.prompt.label'))

async function launch(user: ReturnType<typeof userEvent.setup>) {
  await user.type(await promptBox(), 'rain on a windshield')
  const go = await generate()
  await waitFor(() => {
    expect(go).toBeEnabled()
  })
  await user.click(go)
  await screen.findByRole('progressbar', { name: t('video.run.progress') })
  const seq = videoMock().sequences[0]
  if (!seq) throw new Error('no sequence')
  return seq
}

test('a preset and a prompt make the right body', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/video/create')

  await user.click(await screen.findByRole('radio', { name: new RegExp(`^${t('video.preset.std.name')}`) }))
  await launch(user)

  expect(videoMock().calls[0]?.body).toMatchObject({
    prompt: 'rain on a windshield',
    model: 'minimax-h3',
    width: 1024,
    height: 576,
    frames: 192,
    fps: 24,
    steps: 6,
    seed: 42,
    turbo: true,
  })
  expect(videoMock().calls[0]?.body).not.toHaveProperty('references')
})

test('an empty prompt shows an inline error and puts the focus on the box', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/video/create')

  const go = await generate()
  await waitFor(() => {
    expect(go).toBeEnabled()
  })
  await user.click(go)
  expect(await screen.findByText(t('video.prompt.required'))).toBeInTheDocument()
  await waitFor(async () => {
    expect(await promptBox()).toHaveFocus()
  })
  expect(videoMock().calls).toHaveLength(0)
})

test('progress follows the task stages, then the card offers the next steps', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/video/create')
  const seq = await launch(user)

  const bar = screen.getByRole('progressbar', { name: t('video.run.progress') })
  await pushTask(seq.taskId, { progressDone: 40, stage: 'denoise 3/6' })
  await waitFor(() => {
    expect(bar).toHaveAttribute('aria-valuenow', '40')
  })
  expect(screen.getByText(new RegExp(t('video.run.step', { n: 3, total: 6 })))).toBeInTheDocument()

  await pushTask(seq.taskId, { state: 'Succeeded', progressDone: 100, stage: 'mux' })
  expect(await screen.findByRole('heading', { name: new RegExp(t('video.run.done')) })).toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('video.run.see') })).toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('video.run.continue') })).toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('video.run.variant') })).toBeInTheDocument()
  expect(mediaMock().items.some((m) => m.id === videoMock().sequences[0]?.mediaId)).toBe(true)
})

test('cancelling stops the task and clears the card', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/video/create')
  const seq = await launch(user)

  await user.click(screen.getByRole('button', { name: t('common.cancel') }))
  await waitFor(() => {
    expect(screen.queryByRole('progressbar', { name: t('video.run.progress') })).not.toBeInTheDocument()
  })
  expect(db.tasks.find((x) => x.id === seq.taskId)?.state).toBe('Cancelled')
})

test('a failed generation explains itself and can be retried', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/video/create')
  const seq = await launch(user)

  await pushTask(seq.taskId, { state: 'Failed', error: 'CUDA out of memory' })
  expect(await screen.findByRole('heading', { name: t('video.run.failed') })).toBeInTheDocument()
  expect(screen.getByText(/CUDA out of memory/)).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: t('video.run.retry') }))
  await waitFor(() => {
    expect(videoMock().calls).toHaveLength(2)
  })
})

test('the licence gate keeps Generate off until the licence is accepted', async () => {
  setup()
  db.models.find((m) => m.modelId === 'minimax-h3')!.licenseAccepted = false
  const user = userEvent.setup()
  renderApp('/video/create')

  await user.type(await promptBox(), 'a drone shot')
  const go = await generate()
  const licence = await screen.findByRole('checkbox', { name: new RegExp(t('studio.gate.accept', { license: 'minimax-h3-community' })) })
  expect(go).toBeDisabled()

  await user.click(licence)
  await waitFor(() => {
    expect(db.models.find((m) => m.modelId === 'minimax-h3')?.licenseAccepted).toBe(true)
  })
  await waitFor(() => {
    expect(go).toBeEnabled()
  })
})

test('a retired video model remains in history without a continuation action', async () => {
  setup()
  seedSequence('ltx-shot', 'An old shot', { engineId: 'video-ltx', modelId: 'ltx-2.5' })
  renderApp('/video/library?sel=ltx-shot')

  expect(await screen.findByRole('button', { name: t('video.panel.reuse') })).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: t('video.panel.continue') })).not.toBeInTheDocument()
})

test('the guided scene asks the brain to compose the prompt, and inserts it', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/video/create')

  await user.click(await screen.findByRole('radio', { name: t('video.prompt.guidedMode') }))
  await user.type(await screen.findByLabelText(t('video.guide.style')), 'night footage')
  await user.type(screen.getByLabelText(t('video.guide.framing')), 'Static camera')
  await user.type(screen.getByLabelText(t('video.guide.summary')), 'Rain streaks across the glass')
  const preview = await screen.findByLabelText(t('video.guide.previewLabel'))
  await waitFor(() => {
    expect(preview).toHaveTextContent('CONSTRAINTS')
  })
  expect(preview).toHaveTextContent('The target video is night footage.')

  await user.click(screen.getByRole('button', { name: t('video.guide.use') }))
  await waitFor(async () => {
    expect(((await promptBox()) as HTMLTextAreaElement).value).toContain('Rain streaks across the glass.')
  })
})

test('the library panel reuses the settings of a shot', async () => {
  setup()
  seedSequence('seq-a', 'A fox crosses the road')
  const user = userEvent.setup()
  renderApp('/video/library')

  await user.click(await screen.findByRole('button', { name: 'A fox crosses the road' }))
  expect(await screen.findByRole('heading', { name: t('video.panel.titleShot') })).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: t('video.panel.reuse') }))

  expect(await promptBox()).toHaveValue('A fox crosses the road')
  expect(screen.getByRole('radio', { name: new RegExp(`^${t('video.preset.draft.name')}`) })).toBeChecked()
})

test('continuing a shot locks model and size and posts to the continue route', async () => {
  setup()
  seedSequence('seq-a', 'A fox crosses the road')
  const user = userEvent.setup()
  renderApp('/video/library?sel=seq-a')

  await user.click(await screen.findByRole('button', { name: t('video.panel.continue') }))
  expect(await screen.findByText(new RegExp(t('video.continue.text').slice(0, 30)))).toBeInTheDocument()
  expect(await screen.findByRole('radio', { name: /MiniMax H3/ })).toBeDisabled()

  await user.type(await promptBox(), 'The fox reaches the forest')
  const go = await screen.findByRole('button', { name: t('video.go.continue') })
  await waitFor(() => {
    expect(go).toBeEnabled()
  })
  await user.click(go)
  await waitFor(() => {
    expect(videoMock().calls[0]?.continueFrom).toBe('seq-a')
  })
  expect(videoMock().calls[0]?.body).not.toHaveProperty('width')
})

test('deleting a shot asks first, then removes the record and its file', async () => {
  setup()
  seedSequence('seq-a', 'A fox crosses the road')
  const user = userEvent.setup()
  renderApp('/video/library?sel=seq-a')

  await user.click(await screen.findByRole('button', { name: t('common.delete') }))
  const confirm = await screen.findByRole('alertdialog')
  await user.click(within(confirm).getByRole('button', { name: t('common.delete') }))

  await waitFor(() => {
    expect(videoMock().sequences).toHaveLength(0)
  })
  expect(mediaMock().items.some((m) => m.id === 'v-seq-a')).toBe(false)
  expect(await screen.findByText(t('video.library.emptyTitle'))).toBeInTheDocument()
})

test('a shot used by a montage cannot be deleted', async () => {
  setup()
  const seq = seedSequence('seq-a', 'A fox crosses the road')
  const montage: Montage = {
    id: 'mon-1',
    name: 'Teaser',
    items: [{ mediaId: seq.mediaId ?? '', sequenceId: seq.id, transition: 'cut', transitionSeconds: 0 }],
    profile: '720p',
    state: 'Succeeded',
    taskId: 'done-mon',
    mediaId: null,
    createdAt: nowIso(),
  }
  videoMock().montages.push(montage)
  const user = userEvent.setup()
  renderApp('/video/library?sel=seq-a')

  await user.click(await screen.findByRole('button', { name: t('common.delete') }))
  await user.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: t('common.delete') }))

  expect(await screen.findByText(t('video.panel.usedTitle'))).toBeInTheDocument()
  expect(videoMock().sequences).toHaveLength(1)
})

test('an imported image can become the style reference of a new video', async () => {
  setup()
  addMedia('image', { id: 'img-1', originalName: 'neon.png' })
  const user = userEvent.setup()
  renderApp('/video/library?sel=img-1')

  await user.click(await screen.findByRole('button', { name: t('video.panel.asStyle') }))
  // The Style slot of the create form now holds the file.
  expect(await screen.findByText('neon.png')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('studio.slot.remove', { role: t('video.refs.style.title') }) })).toBeInTheDocument()
})

test('the library filters by type and searches', async () => {
  setup()
  seedSequence('seq-a', 'A fox crosses the road')
  seedSequence('seq-b', 'A boat on a lake', { state: 'Failed', mediaId: null, error: 'boom' })
  addMedia('video', { id: 'imp-1', originalName: 'rough_cut.mp4' })
  const user = userEvent.setup()
  renderApp('/video/library')

  expect(await screen.findByRole('button', { name: 'A fox crosses the road' })).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: t('video.library.filters.failed') }))
  expect(screen.queryByRole('button', { name: 'A fox crosses the road' })).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('video.library.cardFailed', { title: 'A boat on a lake' }) })).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: t('video.library.filters.import') }))
  expect(screen.getByRole('button', { name: 'rough_cut.mp4' })).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: t('video.library.filters.all') }))
  fireEvent.change(screen.getByRole('searchbox', { name: t('studio.library.search') }), { target: { value: 'nothing here' } })
  expect(await screen.findByText(t('video.library.noResult'))).toBeInTheDocument()
})
