import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test } from 'vitest'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { addMedia } from '../media/mocks'
import { model3dMock } from './mocks'

test('a picked image, a resolution and a seed make the right body, without the unused fields', async () => {
  signInAsAdmin()
  addMedia('image', { originalName: 'renard.png' })
  const user = userEvent.setup()
  renderApp('/3d')

  await user.click(await screen.findByRole('button', { name: t('model3d.pick.named', { action: t('model3d.pick.choose'), label: t('model3d.image.label') }) }))
  const dialog = await screen.findByRole('dialog', { name: t('model3d.image.pickTitle') })
  await user.click(await within(dialog).findByText('renard.png'))

  await user.selectOptions(screen.getByLabelText(t('model3d.resolution.label')), '1024')
  await user.type(screen.getByLabelText(t('model3d.seed.label')), '7')
  const go = screen.getByRole('button', { name: t('model3d.go.generate') })
  await waitFor(() => {
    expect(go).toBeEnabled()
  })
  await user.click(go)

  await screen.findByRole('progressbar', { name: t('model3d.run.progress') })
  const body = model3dMock().calls[0]
  expect(body).toMatchObject({ resolution: '1024', seed: 7, faces: 100000, textureSize: 1024, removeBackground: true })
  expect(body?.imageId).toBeTruthy()
  expect(body).not.toHaveProperty('views')
  expect(body).not.toHaveProperty('meshId')
  expect(body).not.toHaveProperty('symmetric')
})

async function pickImage(user: ReturnType<typeof userEvent.setup>, name: string) {
  await user.click(await screen.findByRole('button', { name: t('model3d.pick.named', { action: t('model3d.pick.choose'), label: t('model3d.image.label') }) }))
  const dialog = await screen.findByRole('dialog', { name: t('model3d.image.pickTitle') })
  await user.click(await within(dialog).findByText(name))
}

test('Pixal3D: its own defaults, no mesh to texture, and only the advanced values typed are sent', async () => {
  signInAsAdmin()
  addMedia('image', { originalName: 'renard.png' })
  const user = userEvent.setup()
  renderApp('/3d')

  await pickImage(user, 'renard.png')
  expect(await screen.findByText(t('model3d.mesh.title'))).toBeInTheDocument()
  await user.selectOptions(screen.getByLabelText(t('model3d.engine.label')), 'pixal3d')

  expect(screen.queryByText(t('model3d.mesh.title'))).not.toBeInTheDocument()
  expect(screen.queryByLabelText(t('model3d.views.symmetric'))).not.toBeInTheDocument()
  expect(screen.getByLabelText(t('model3d.resolution.label'))).toHaveValue('1536_cascade')
  expect(screen.getByLabelText(t('model3d.textureSize.label'))).toHaveValue('4096')
  expect(screen.getByLabelText(t('model3d.faces.label'))).toHaveAttribute('placeholder', '1000000')
  expect(within(screen.getByLabelText(t('model3d.resolution.label'))).queryByRole('option', { name: '512' })).not.toBeInTheDocument()

  await user.click(screen.getByText(t('model3d.advanced.title')))
  await user.type(screen.getByLabelText(t('model3d.advanced.steps', { stage: t('model3d.advanced.stages.shape') })), '20')
  await user.type(screen.getByLabelText(t('model3d.advanced.guidance', { stage: t('model3d.advanced.stages.texture') })), '2.5')
  await user.type(screen.getByLabelText(t('model3d.advanced.fov.label')), '35')
  const go = screen.getByRole('button', { name: t('model3d.go.generate') })
  await waitFor(() => {
    expect(go).toBeEnabled()
  })
  await user.click(go)

  await screen.findByRole('progressbar', { name: t('model3d.run.progress') })
  const body = model3dMock().calls[0]
  expect(body).toMatchObject({ engine: 'pixal3d', resolution: '1536_cascade', textureSize: 4096, faces: 1000000, steps: { shape: 20 }, guidance: { texture: 2.5 }, fov: 35 })
  expect(body?.steps).toEqual({ shape: 20 })
  expect(body).not.toHaveProperty('meshId')
  expect(body).not.toHaveProperty('symmetric')
})

test('an out-of-range advanced value blocks the launch and says why', async () => {
  signInAsAdmin()
  addMedia('image', { originalName: 'renard.png' })
  const user = userEvent.setup()
  renderApp('/3d')

  await pickImage(user, 'renard.png')
  await user.selectOptions(await screen.findByLabelText(t('model3d.engine.label')), 'pixal3d')
  await user.click(screen.getByText(t('model3d.advanced.title')))
  await user.type(screen.getByLabelText(t('model3d.advanced.steps', { stage: t('model3d.advanced.stages.structure') })), '3')

  expect(await screen.findByText(t('model3d.range', { min: 4, max: 50 }))).toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('model3d.go.generate') })).toBeDisabled()
})

test('an engine that is not installed cannot be chosen', async () => {
  signInAsAdmin()
  model3dMock().options.engines[1]!.available = false
  renderApp('/3d')

  const option = await screen.findByRole('option', { name: new RegExp(t('model3d.engine.unavailable')) })
  expect(option).toBeDisabled()
  expect(option).toHaveValue('pixal3d')
})
