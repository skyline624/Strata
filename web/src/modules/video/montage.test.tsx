import { act, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test } from 'vitest'
import { db } from '../../mocks/db'
import { emitSse, FakeEventSource } from '../../test/fakeEventSource'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { addMedia } from '../media/mocks'
import { seconds } from '../media/util'
import type { Sequence } from './api'
import { completeVideoTask, videoMock } from './mocks'
import { INITIAL_MONTAGE } from './studio'

const taskUrl = (id: string) => `/api/tasks/${id}/events`
const NOW = new Date().toISOString()

function addSequence(id: string, prompt: string, durationSeconds: number, over: Partial<Sequence> = {}) {
  const media = addMedia('video', { id: `v-${id}`, originalName: `${id}.mp4`, durationSeconds })
  videoMock().sequences.push({
    id,
    engineId: 'video-h3',
    modelId: 'minimax-h3',
    mode: 'text',
    state: 'Succeeded',
    taskId: `done-${id}`,
    mediaId: media.id,
    parentSequenceId: null,
    seed: 42,
    params: { model: 'minimax-h3', prompt },
    createdAt: NOW,
    endedAt: NOW,
    error: null,
    ...over,
  })
}

/** Two 5 s sequences, "Alpha" and "Beta", and an imported 3 s video. */
function seed() {
  signInAsAdmin()
  addSequence('seq-a', 'Alpha', 5)
  addSequence('seq-b', 'Beta', 5)
  addMedia('video', { id: 'imp', originalName: 'Import.mp4', durationSeconds: 3 })
}

const addButton = (title: string) => screen.findByRole('button', { name: t('montage.bin.addAria', { title }) })
const clipButtons = () => screen.getAllByRole('button', { name: /^Plan \d+ :/ })
const clipTitles = () => clipButtons().map((b) => /: (\w+(?:\.\w+)?),/.exec(b.getAttribute('aria-label') ?? '')?.[1])

async function addClips(user: ReturnType<typeof userEvent.setup>, ...titles: string[]) {
  for (const title of titles) await user.click(await addButton(title))
}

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

test('clips come from the bin, a fade joint shortens the total', async () => {
  seed()
  const user = userEvent.setup()
  renderApp('/video/montage')

  expect(await screen.findByText(t('montage.summary.none'))).toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('montage.render.go') })).toBeDisabled()

  await addClips(user, 'Alpha', 'Beta')
  expect(clipTitles()).toHaveLength(2)
  expect(screen.getByText(seconds(10, 'fr'))).toBeInTheDocument()

  const joint = screen.getByRole('switch')
  expect(joint).toHaveAttribute('aria-checked', 'false')
  expect(joint).toHaveTextContent(t('montage.joint.cut'))
  await user.click(joint)
  expect(joint).toHaveAttribute('aria-checked', 'true')
  expect(joint).toHaveTextContent(t('montage.joint.fade'))
  expect(screen.getByText(seconds(9.5, 'fr'))).toBeInTheDocument()
  expect(screen.getByText(t('montage.summary.text', { count: 2, fades: 1, saved: seconds(0.5, 'fr') }))).toBeInTheDocument()

  await user.click(joint)
  expect(screen.getByText(seconds(10, 'fr'))).toBeInTheDocument()
})

test('a clip cannot be added twice', async () => {
  seed()
  const user = userEvent.setup()
  renderApp('/video/montage')

  await addClips(user, 'Alpha', 'Alpha')
  expect(clipButtons()).toHaveLength(1)
  expect(screen.getByText(t('montage.say.duplicate'))).toBeInTheDocument()
})

test('Reculer and Avancer reorder the selected clip, Retirer removes it', async () => {
  seed()
  const user = userEvent.setup()
  renderApp('/video/montage')

  await addClips(user, 'Alpha', 'Beta', 'Import.mp4')
  expect(clipTitles()).toEqual(['Alpha', 'Beta', 'Import.mp4'])
  // The last added clip is selected.
  const back = () => screen.getByRole('button', { name: t('montage.clipbar.back') })
  await user.click(back())
  expect(clipTitles()).toEqual(['Alpha', 'Import.mp4', 'Beta'])
  await user.click(back())
  expect(clipTitles()).toEqual(['Import.mp4', 'Alpha', 'Beta'])
  expect(back()).toBeDisabled()
  await user.click(screen.getByRole('button', { name: t('montage.clipbar.forward') }))
  expect(clipTitles()).toEqual(['Alpha', 'Import.mp4', 'Beta'])

  await user.click(screen.getByRole('button', { name: t('montage.clipbar.remove') }))
  expect(clipTitles()).toEqual(['Alpha', 'Beta'])
  await user.click(screen.getByRole('button', { name: t('montage.timeline.clear') }))
  expect(screen.getByText(t('montage.timeline.emptyTitle'))).toBeInTheDocument()
})

test('music is chosen from the library, and flagged when shorter than the montage', async () => {
  seed()
  addMedia('audio', { id: 'a1', originalName: 'theme.mp3', durationSeconds: 4 })
  const user = userEvent.setup()
  renderApp('/video/montage')

  await addClips(user, 'Alpha')
  await user.click(screen.getByRole('button', { name: t('montage.music.add') }))
  const dialog = await screen.findByRole('dialog', { name: t('montage.music.pickTitle') })
  await user.click(await within(dialog).findByRole('button', { name: /theme\.mp3/ }))

  expect(await screen.findByText(t('montage.music.shorter'))).toBeInTheDocument()
  expect(screen.getByText(/theme\.mp3 · 0:04/)).toBeInTheDocument()
  expect(screen.getByText(new RegExp(t('montage.render.infoMusic').slice(0, 20)))).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: t('montage.music.remove') }))
  expect(screen.getByRole('button', { name: t('montage.music.add') })).toHaveFocus()
})

test('the render posts the timeline, follows the task and links to the library', async () => {
  seed()
  addMedia('audio', { id: 'a1', originalName: 'theme.mp3', durationSeconds: 30 })
  const user = userEvent.setup()
  renderApp('/video/montage')

  await user.type(await screen.findByLabelText(t('montage.nameLabel')), 'Teaser')
  await addClips(user, 'Alpha', 'Beta', 'Import.mp4')
  await user.click(screen.getAllByRole('switch')[0] as HTMLElement) // Alpha -> Beta: fade
  await user.click(screen.getByRole('button', { name: t('montage.music.add') }))
  await user.click(await screen.findByRole('button', { name: /theme\.mp3/ }))
  await user.click(screen.getByRole('radio', { name: /1080p/ }))
  await user.click(screen.getByRole('button', { name: t('montage.render.go') }))

  await waitFor(() => {
    expect(videoMock().montageCalls).toHaveLength(1)
  })
  expect(videoMock().montageCalls[0]).toEqual({
    name: 'Teaser',
    items: [
      { sequenceId: 'seq-a', transition: 'cut', transitionSeconds: 0 },
      { sequenceId: 'seq-b', transition: 'fade', transitionSeconds: 0.5 },
      { mediaId: 'imp', transition: 'cut', transitionSeconds: 0 },
    ],
    musicMediaId: 'a1',
    profile: '1080p',
  })

  const bar = await screen.findByRole('progressbar', { name: t('montage.render.progress') })
  const montage = videoMock().montages[0]
  const taskId = montage?.taskId ?? ''
  expect(screen.getByRole('button', { name: t('montage.render.go') })).toBeDisabled()
  await pushTask(taskId, { progressDone: 40, stage: 'encode' })
  await waitFor(() => {
    expect(bar).toHaveAttribute('aria-valuenow', '40')
  })
  expect(screen.getByText(t('montage.render.stage.encode'))).toBeInTheDocument()

  const task = completeVideoTask(taskId)
  await pushTask(taskId, task)
  expect(await screen.findByText(t('montage.render.done'))).toBeInTheDocument()
  expect(screen.getByRole('link', { name: t('montage.render.see') })).toHaveAttribute('href', `/video/library?sel=${montage?.id ?? ''}`)
})

test('a failed render shows the reason, a running one can be cancelled', async () => {
  seed()
  const user = userEvent.setup()
  renderApp('/video/montage')

  await addClips(user, 'Alpha')
  await user.click(screen.getByRole('button', { name: t('montage.render.go') }))
  await screen.findByRole('progressbar', { name: t('montage.render.progress') })
  await waitFor(() => expect(videoMock().montages.length).toBeGreaterThan(0))
  const taskId = videoMock().montages[0]?.taskId ?? ''
  await pushTask(taskId, { state: 'Failed', error: 'ffmpeg exited with code 1' })
  expect(await screen.findByText('ffmpeg exited with code 1')).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: t('montage.render.dismiss') }))
  expect(screen.queryByText(t('montage.render.failed'))).not.toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: t('montage.render.go') }))
  await waitFor(() => expect(videoMock().montages).toHaveLength(2))
  await user.click(await screen.findByRole('button', { name: t('montage.render.cancel') }))
  const second = videoMock().montages[1]?.taskId ?? ''
  await waitFor(() => {
    expect(db.tasks.find((x) => x.id === second)?.state).toBe('Cancelled')
  })
})

test('a clip no longer in the library blocks the render', async () => {
  signInAsAdmin()
  addSequence('seq-a', 'Alpha', 5)
  db.drafts[`${db.session!.id}.video.montage`] = {
    revision: 1,
    content: { ...INITIAL_MONTAGE, clips: [{ mediaId: 'v-seq-a', sequenceId: 'seq-a', transition: 'cut' }, { mediaId: 'ghost', transition: 'cut' }] },
  }
  renderApp('/video/montage')

  expect(await screen.findByText(t('montage.timeline.missingTitle'))).toBeInTheDocument()
  expect(screen.getByText(t('montage.render.hintMissing'))).toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('montage.render.go') })).toBeDisabled()
  expect(document.querySelector('video')).toBeInTheDocument()
})
