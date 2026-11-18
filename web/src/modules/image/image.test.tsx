import { act, fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test } from 'vitest'
import { db } from '../../mocks/db'
import { emitSse, FakeEventSource } from '../../test/fakeEventSource'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { installNodeFormData } from '../audio/testFormData'
import { addMedia, mediaMock } from '../media/mocks'
import { addGeneratedImage, imageMock, installImageModels, seedGeneration } from './mocks'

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

/** Signed in, with the image model installed (licence accepted unless told otherwise). */
function setup(accepted = true) {
  signInAsAdmin()
  installImageModels()
  const model = db.models.find((m) => m.modelId === 'qwen-image-2.1')
  if (model) model.licenseAccepted = accepted
}

const generateButton = (count = 1) => screen.findByRole('button', { name: t('image.go.cta', { count }) })
const promptBox = () => screen.findByLabelText(t('image.prompt.label'))
const slotImages = () => screen.queryAllByRole('img', { name: /^Image \d+ sur \d+$/ })

/** Types a prompt and launches; returns the generation the brain created. */
async function launch(user: ReturnType<typeof userEvent.setup>, count = 1) {
  if (count > 1) fireEvent.change(await screen.findByRole('slider', { name: t('image.format.count') }), { target: { value: String(count) } })
  await user.type(await promptBox(), 'a red fox in the snow')
  const go = await generateButton(count)
  await waitFor(() => {
    expect(go).toBeEnabled()
  })
  await user.click(go)
  await screen.findByRole('progressbar', { name: t('image.run.progress') })
  const gen = imageMock().generations[0]
  if (!gen) throw new Error('no generation')
  return gen
}

test('a preset and a count make the right body', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/image/create')

  await user.click(await screen.findByRole('radio', { name: new RegExp(`^${t('image.preset.std.name')}`) }))
  await launch(user, 3)

  const body = imageMock().calls[0]
  expect(body).toMatchObject({
    model: 'qwen-image-2.1',
    prompt: 'a red fox in the snow',
    width: 1024,
    height: 1024,
    steps: 20,
    guidance: 4,
    seed: 42,
    count: 3,
  })
  expect(body).not.toHaveProperty('references')
  expect(body).not.toHaveProperty('strength')
  expect(body).not.toHaveProperty('loras')
})

test('an empty prompt shows an inline error and puts the focus on the box', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/image/create')

  const go = await generateButton()
  await waitFor(() => {
    expect(go).toBeEnabled()
  })
  await user.click(go)
  expect(await screen.findByText(t('image.prompt.required'))).toBeInTheDocument()
  expect(await promptBox()).toHaveFocus()
  expect(imageMock().calls).toHaveLength(0)
})

test('images show one by one as they arrive, then the card says they are ready', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/image/create')
  const gen = await launch(user, 3)
  expect(slotImages()).toHaveLength(0)

  addGeneratedImage(gen.id)
  await pushTask(gen.taskId, { progressDone: 34, stage: 'denoise 2/20' })
  await waitFor(() => {
    expect(slotImages()).toHaveLength(1)
  })
  expect(screen.getByText(new RegExp(t('image.run.step', { n: 2, total: 20 })))).toBeInTheDocument()

  addGeneratedImage(gen.id)
  await pushTask(gen.taskId, { progressDone: 67, stage: 'denoise 15/20' })
  await waitFor(() => {
    expect(slotImages()).toHaveLength(2)
  })

  addGeneratedImage(gen.id)
  await pushTask(gen.taskId, { state: 'Succeeded', progressDone: 100, stage: 'decode' })
  expect(await screen.findByRole('heading', { name: t('image.run.done', { count: 3 }) })).toBeInTheDocument()
  expect(slotImages()).toHaveLength(3)
  expect(screen.getByRole('button', { name: t('image.run.see') })).toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('image.run.variant') })).toBeInTheDocument()
})

test('a new variant moves the seed past the batch', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/image/create')
  const gen = await launch(user, 2)
  addGeneratedImage(gen.id)
  addGeneratedImage(gen.id)
  await pushTask(gen.taskId, { state: 'Succeeded', progressDone: 100 })
  await user.click(await screen.findByRole('button', { name: t('image.run.variant') }))

  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
  expect(screen.getByLabelText(t('image.adv.seed'))).toHaveValue(44)
})

test('cancelling stops the task and removes the card', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/image/create')
  const gen = await launch(user)

  await user.click(screen.getByRole('button', { name: t('common.cancel') }))
  await waitFor(() => {
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
  })
  expect(db.tasks.find((x) => x.id === gen.taskId)?.state).toBe('Cancelled')
  expect(await screen.findByText(t('image.run.cancelledToast'))).toBeInTheDocument()
})

test('a failed generation offers to try again', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/image/create')
  const gen = await launch(user)

  await pushTask(gen.taskId, { state: 'Failed', error: 'CUDA out of memory' })
  const alert = await screen.findByRole('alert')
  expect(alert).toHaveTextContent('CUDA out of memory')
  await user.click(within(alert).getByRole('button', { name: t('image.run.retry') }))
  await waitFor(() => {
    expect(imageMock().calls).toHaveLength(2)
  })
  expect(imageMock().calls[1]).toEqual(imageMock().calls[0])
})

test('Generate waits for the licence, which is always announced as non-commercial', async () => {
  setup(false)
  const user = userEvent.setup()
  renderApp('/image/create')

  expect(await screen.findByText(t('image.licence.title'))).toBeInTheDocument()
  await user.type(await promptBox(), 'a red fox')
  const go = await generateButton()
  const accept = await screen.findByRole('checkbox', { name: new RegExp(t('studio.gate.accept', { license: 'qwen-research' })) })
  expect(go).toBeDisabled()

  await user.click(accept)
  await waitFor(() => {
    expect(db.models.find((m) => m.modelId === 'qwen-image-2.1')?.licenseAccepted).toBe(true)
  })
  await waitFor(() => {
    expect(go).toBeEnabled()
  })
  expect(screen.getByText(t('image.licence.title'))).toBeInTheDocument()
})

test('the strength slider appears with an "edit" reference only, and the body carries both', async () => {
  setup()
  addMedia('image', { id: 'src-1', originalName: 'photo.png' })
  const user = userEvent.setup()
  renderApp('/image/create')

  const strength = () => screen.queryByRole('slider', { name: t('image.refs.strength') })
  const role = (id: 'edit' | 'subject') => t(`image.refs.roles.${id}.title`)
  const add = async (id: 'edit' | 'subject') => {
    await user.click(await screen.findByRole('button', { name: t('studio.slot.addAria', { role: role(id) }) }))
    await user.click(await screen.findByRole('button', { name: /photo\.png/ }))
  }

  await add('subject')
  expect(strength()).not.toBeInTheDocument()
  await add('edit')
  const slider = await screen.findByRole('slider', { name: t('image.refs.strength') })
  fireEvent.change(slider, { target: { value: '0.8' } })

  await launch(user)
  expect(imageMock().calls[0]).toMatchObject({
    references: [
      { mediaId: 'src-1', role: 'edit' },
      { mediaId: 'src-1', role: 'subject' },
    ],
    strength: 0.8,
  })

  await user.click(screen.getByRole('button', { name: t('studio.slot.remove', { role: role('edit') }) }))
  expect(strength()).not.toBeInTheDocument()
})

test('the count goes from 1 to the model cap (8 at most)', async () => {
  setup()
  renderApp('/image/create')
  const slider = await screen.findByRole('slider', { name: t('image.format.count') })
  expect(slider).toHaveAttribute('min', '1')
  expect(slider).toHaveAttribute('max', '8')
  expect(slider).toHaveValue('1')
})

test('a model capped at 4 images and without references locks the sections', async () => {
  setup()
  imageMock().models.push({ id: 'plain', engineId: 'image-plain', imageToImage: false, loras: false, maxCount: 4 })
  const user = userEvent.setup()
  renderApp('/image/create')

  await user.click(await screen.findByRole('radio', { name: /^plain/ }))
  expect(screen.getByRole('slider', { name: t('image.format.count') })).toHaveAttribute('max', '4')
  expect(screen.getByText(t('image.refs.locked', { model: 'plain' }))).toBeInTheDocument()
  expect(screen.getByText(t('image.lora.locked', { model: 'plain' }))).toBeInTheDocument()
  expect(screen.queryByRole('group', { name: t('image.refs.roles.edit.title') })).not.toBeInTheDocument()
})

test('only the LoRA made for the model are offered, and they go in the body', async () => {
  setup()
  const user = userEvent.setup()
  const mine = { name: 'aquarelle', baseModel: 'qwen-image-2.1', bytes: 1, sha256: 'a'.repeat(64), source: 'imported' as const, createdAt: new Date().toISOString() }
  mediaMock().loras.push({ ...mine, id: 'l-1', card: { step: '1500', recommendedWeight: 0.8 } }, { ...mine, id: 'l-2', name: 'video-only', baseModel: 'minimax-h3' })
  renderApp('/image/create')

  const chip = await screen.findByRole('button', { name: /aquarelle/ })
  expect(screen.queryByRole('button', { name: /video-only/ })).not.toBeInTheDocument()
  await user.click(chip)
  await launch(user)
  expect(imageMock().calls[0]?.loras).toEqual([{ loraId: 'l-1', weight: 0.8 }])
})

// ---- Library ----

const seedFox = () =>
  seedGeneration('g1', { prompt: 'a red fox', seed: 100, count: 2, steps: 20, width: 1024, height: 1024, negativePrompt: 'blur' }, 2)

test('the library lists images, failures and imports, and filters them', async () => {
  setup()
  seedFox()
  seedGeneration('gf', { prompt: 'a lost dancer' }, 0, 'Failed', 'boom')
  addMedia('image', { id: 'imp-1', originalName: 'sketch.png' })
  const user = userEvent.setup()
  renderApp('/image/library')

  expect(await screen.findAllByRole('button', { name: 'a red fox' })).toHaveLength(2)
  expect(screen.getByRole('button', { name: t('image.library.cardFailed', { title: 'a lost dancer' }) })).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'sketch.png' })).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: t('image.library.filters.imports') }))
  expect(screen.queryByRole('button', { name: 'a red fox' })).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'sketch.png' })).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: t('image.library.filters.all') }))
  await user.type(screen.getByLabelText(t('studio.library.search')), 'zzz')
  expect(await screen.findByText(t('image.library.noResult'))).toBeInTheDocument()
})

test('importing an image adds it to the library', async () => {
  setup()
  const user = userEvent.setup()
  renderApp('/image/library')

  expect(await screen.findByText(t('image.library.emptyTitle'))).toBeInTheDocument()
  await user.upload(screen.getByLabelText(t('studio.library.importFile')), [
    new File([new Uint8Array([1, 2])], 'moodboard.png', { type: 'image/png' }),
    new File([new Uint8Array([3, 4])], 'texture.png', { type: 'image/png' }),
  ])
  expect(await screen.findByRole('button', { name: 'moodboard.png' })).toBeInTheDocument()
  expect(await screen.findByRole('button', { name: 'texture.png' })).toBeInTheDocument()
})

test('a card opens the panel (in the URL), Escape closes it', async () => {
  setup()
  seedFox()
  const user = userEvent.setup()
  const { router } = renderApp('/image/library')

  const cards = await screen.findAllByRole('button', { name: 'a red fox' })
  await user.click(cards[1] as HTMLElement)
  const panel = await screen.findByRole('complementary', { name: t('studio.library.detail') })
  expect(router.state.location.search).toBe('?sel=img-g1-1')
  expect(within(panel).getByRole('heading', { name: t('image.panel.titleImage') })).toHaveFocus()
  // The seed of this image is the generation seed plus its position.
  expect(within(panel).getByText('101')).toBeInTheDocument()
  expect(within(panel).getByText(`${t('image.panel.negative')} : blur`)).toBeInTheDocument()

  await user.keyboard('{Escape}')
  await waitFor(() => {
    expect(screen.queryByRole('complementary', { name: t('studio.library.detail') })).not.toBeInTheDocument()
  })
  expect(router.state.location.search).toBe('')
  expect(screen.getAllByRole('button', { name: 'a red fox' })[1]).toHaveFocus()
})

test('Reuse fills the form with the settings of the generation', async () => {
  setup()
  seedFox()
  const user = userEvent.setup()
  const { router } = renderApp('/image/library?sel=img-g1-0')

  await user.click(await screen.findByRole('button', { name: t('image.panel.reuse') }))
  expect(router.state.location.pathname).toBe('/image/create')
  await waitFor(() => {
    expect(screen.getByLabelText(t('image.prompt.label'))).toHaveValue('a red fox')
  })
  expect(screen.getByLabelText(t('image.adv.seed'))).toHaveValue(100)
  expect(screen.getByLabelText(t('image.adv.negative'))).toHaveValue('blur')
  expect(screen.getByRole('slider', { name: t('image.format.count') })).toHaveValue('2')
})

test('Vary keeps every setting and moves only the seed past the batch', async () => {
  setup()
  seedFox()
  const user = userEvent.setup()
  const { router } = renderApp('/image/library?sel=img-g1-0')

  await user.click(await screen.findByRole('button', { name: t('image.panel.vary') }))
  expect(router.state.location.pathname).toBe('/image/create')
  await waitFor(() => {
    expect(screen.getByLabelText(t('image.prompt.label'))).toHaveValue('a red fox')
  })
  expect(screen.getByLabelText(t('image.adv.seed'))).toHaveValue(102)
  expect(screen.getByLabelText(t('image.adv.steps'))).toHaveValue(20)
  expect(screen.getByLabelText(t('image.adv.negative'))).toHaveValue('blur')
  expect(screen.getByRole('slider', { name: t('image.format.count') })).toHaveValue('2')
})

test('"As style" writes the video draft (keeping what is there) and opens the video form', async () => {
  setup()
  seedFox()
  localStorage.setItem('sia.video.create', JSON.stringify({ prompt: 'keep me', refs: { structure: { mediaId: 'v-1', name: 'clip.mp4' } } }))
  const user = userEvent.setup()
  const { router } = renderApp('/image/library?sel=img-g1-0')

  await user.click(await screen.findByRole('button', { name: t('image.panel.asStyle') }))
  expect(router.state.location.pathname).toBe('/video/create')
  expect(JSON.parse(localStorage.getItem('sia.video.create') ?? '{}')).toEqual({
    prompt: 'keep me',
    refs: { structure: { mediaId: 'v-1', name: 'clip.mp4' }, style: { mediaId: 'img-g1-0', name: 'g1-1.png' } },
  })
})

test('Download is a plain link to the file', async () => {
  setup()
  seedFox()
  renderApp('/image/library?sel=img-g1-0')

  const link = await screen.findByRole('link', { name: t('image.panel.download') })
  expect(link).toHaveAttribute('href', '/api/media/img-g1-0')
  expect(link).toHaveAttribute('download', 'g1-1.png')
})

test('Delete asks first, says when a video still uses the image, then deletes', async () => {
  setup()
  seedFox()
  const inUse = (id: string) => id === 'img-g1-0'
  mediaMock().usage.push(inUse)
  const user = userEvent.setup()
  const { router } = renderApp('/image/library?sel=img-g1-0')

  await user.click(await screen.findByRole('button', { name: t('common.delete') }))
  const confirm = await screen.findByRole('alertdialog')
  await user.click(within(confirm).getByRole('button', { name: t('common.delete') }))
  expect(await screen.findByText(t('image.panel.usedTitle'))).toBeInTheDocument()
  expect(imageMock().generations[0]?.mediaIds).toHaveLength(2)

  // The video lets go of the image: now it goes.
  mediaMock().usage.splice(mediaMock().usage.indexOf(inUse), 1)
  await user.click(screen.getByRole('button', { name: t('studio.library.understood') }))
  await user.click(screen.getByRole('button', { name: t('common.delete') }))
  await user.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: t('common.delete') }))

  await waitFor(() => {
    expect(imageMock().generations[0]?.mediaIds).toEqual(['img-g1-1'])
  })
  await waitFor(() => {
    expect(screen.queryByRole('complementary', { name: t('studio.library.detail') })).not.toBeInTheDocument()
  })
  expect(router.state.location.search).toBe('')
  expect(screen.getAllByRole('button', { name: 'a red fox' })).toHaveLength(1)
})

test('a failed generation opens with its error and can be deleted as a whole', async () => {
  setup()
  seedGeneration('gf', { prompt: 'a lost dancer' }, 0, 'Failed', 'CUDA out of memory')
  const user = userEvent.setup()
  renderApp('/image/library?sel=gf')

  const panel = await screen.findByRole('complementary', { name: t('studio.library.detail') })
  expect(within(panel).getByText('CUDA out of memory')).toBeInTheDocument()
  expect(within(panel).getByRole('button', { name: t('image.panel.openSettings') })).toBeInTheDocument()

  await user.click(within(panel).getByRole('button', { name: t('common.delete') }))
  await user.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: t('common.delete') }))
  await waitFor(() => {
    expect(imageMock().generations).toHaveLength(0)
  })
})

test('"See in the library" deep-links to the first image', async () => {
  setup()
  const user = userEvent.setup()
  const { router } = renderApp('/image/create')
  const gen = await launch(user)
  addGeneratedImage(gen.id)
  await pushTask(gen.taskId, { state: 'Succeeded', progressDone: 100 })

  await user.click(await screen.findByRole('button', { name: t('image.run.see') }))
  const first = gen.mediaIds[0] ?? ''
  expect(router.state.location.pathname).toBe('/image/library')
  expect(router.state.location.search).toBe(`?sel=${first}`)
  expect(await screen.findByRole('complementary', { name: t('studio.library.detail') })).toBeInTheDocument()
})
