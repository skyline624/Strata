import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test } from 'vitest'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { addMedia, mediaMock } from '../media/mocks'

const seed = () => {
  addMedia('model', { id: 'mdl-old', originalName: 'robot.glb', createdAt: '2026-11-01T10:00:00Z' })
  addMedia('model', { id: 'mdl-new', originalName: 'lanterne.glb', createdAt: '2026-11-10T10:00:00Z' })
  addMedia('image', { id: 'img-1', originalName: 'renard.png' })
}

test('the library lists the models only, newest first, and searches them by name', async () => {
  signInAsAdmin()
  seed()
  const user = userEvent.setup()
  renderApp('/3d/library')

  const cards = await screen.findAllByRole('button', { name: /\.glb$/ })
  expect(cards.map((c) => c.getAttribute('aria-label'))).toEqual(['lanterne.glb', 'robot.glb'])
  expect(screen.queryByRole('button', { name: 'renard.png' })).not.toBeInTheDocument()

  await user.type(screen.getByLabelText(t('studio.library.search')), 'rob')
  expect(screen.queryByRole('button', { name: 'lanterne.glb' })).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'robot.glb' })).toBeInTheDocument()

  await user.clear(screen.getByLabelText(t('studio.library.search')))
  await user.type(screen.getByLabelText(t('studio.library.search')), 'zzz')
  expect(await screen.findByText(t('model3d.library.noResult'))).toBeInTheDocument()
})

test('an account without model says so and offers to generate one', async () => {
  signInAsAdmin()
  const user = userEvent.setup()
  const { router } = renderApp('/3d/library')

  expect(await screen.findByText(t('model3d.library.emptyTitle'))).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: t('model3d.library.emptyCreate') }))
  await waitFor(() => { expect(router.state.location.pathname).toBe('/3d/create') }) // lazy route: the navigation settles later
})

test('a card opens the panel (in the URL) with the download and scene actions', async () => {
  signInAsAdmin()
  seed()
  const user = userEvent.setup()
  const { router } = renderApp('/3d/library')

  await user.click(await screen.findByRole('button', { name: 'robot.glb' }))
  const panel = await screen.findByRole('complementary', { name: t('studio.library.detail') })
  expect(router.state.location.search).toBe('?sel=mdl-old')
  expect(within(panel).getByRole('heading', { name: 'robot.glb' })).toBeInTheDocument()
  const download = within(panel).getByRole('link', { name: t('model3d.result.download') })
  expect(download).toHaveAttribute('href', '/api/media/mdl-old')
  expect(download).toHaveAttribute('download', 'robot.glb')
  expect(within(panel).getByRole('link', { name: t('model3d.result.scene') })).toHaveAttribute('href', '/image/scene')

  await user.keyboard('{Escape}')
  await waitFor(() => {
    expect(screen.queryByRole('complementary', { name: t('studio.library.detail') })).not.toBeInTheDocument()
  })
  expect(router.state.location.search).toBe('')
})

test('Delete asks first, then removes the model through the API', async () => {
  signInAsAdmin()
  seed()
  const user = userEvent.setup()
  const { router } = renderApp('/3d/library?sel=mdl-old')

  const panel = await screen.findByRole('complementary', { name: t('studio.library.detail') })
  await user.click(within(panel).getByRole('button', { name: t('common.delete') }))
  await user.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: t('common.delete') }))

  await waitFor(() => {
    expect(mediaMock().items.some((m) => m.id === 'mdl-old')).toBe(false)
  })
  await waitFor(() => {
    expect(screen.queryByRole('complementary', { name: t('studio.library.detail') })).not.toBeInTheDocument()
  })
  expect(router.state.location.search).toBe('')
  expect(screen.queryByRole('button', { name: 'robot.glb' })).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'lanterne.glb' })).toBeInTheDocument()
})

test('a model still in use cannot be deleted and the page says why', async () => {
  signInAsAdmin()
  seed()
  mediaMock().usage.push((id) => id === 'mdl-old')
  const user = userEvent.setup()
  renderApp('/3d/library?sel=mdl-old')

  const panel = await screen.findByRole('complementary', { name: t('studio.library.detail') })
  await user.click(within(panel).getByRole('button', { name: t('common.delete') }))
  await user.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: t('common.delete') }))

  expect(await screen.findByText(t('model3d.library.usedTitle'))).toBeInTheDocument()
  expect(mediaMock().items.some((m) => m.id === 'mdl-old')).toBe(true)
})
