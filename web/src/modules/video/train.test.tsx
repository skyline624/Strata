import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { expect, test } from 'vitest'
import { server } from '../../mocks/server'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { addMedia } from '../media/mocks'

test('training sends the identity, model, steps and captioned images', async () => {
  signInAsAdmin()
  addMedia('image', { id: 'img-1', originalName: 'renard.png' })
  let body: unknown = null
  server.use(
    http.post('/api/image/characters/train', async ({ request }) => {
      body = await request.json()
      return HttpResponse.json({ taskId: 'train-1' }, { status: 202 })
    }),
  )
  const user = userEvent.setup()
  renderApp('/video/train')

  const go = await screen.findByRole('button', { name: t('video.train.go') })
  expect(go).toBeDisabled()

  await user.type(screen.getByLabelText(t('video.train.name')), 'Maya')
  await user.selectOptions(screen.getByLabelText(t('video.train.model')), 'ltx-2.5')
  await user.click(screen.getByRole('button', { name: t('video.train.add') }))
  await user.click(await screen.findByRole('button', { name: /renard\.png/ }))
  expect(go).toBeDisabled() // no caption yet

  await user.type(await screen.findByLabelText(t('video.train.caption', { name: 'renard.png' })), 'un renard roux')
  expect(go).toBeEnabled()
  await user.click(go)

  await screen.findByRole('status')
  expect(body).toEqual({ model: 'ltx-2.5', identity: 'Maya', candidates: [{ id: 'img-1', caption: 'un renard roux' }], steps: 16 })
})

test('several images of the computer are imported at once into the dataset', async () => {
  signInAsAdmin()
  // jsdom loses the file name in multipart bodies, so each upload gets its own name here.
  let uploads = 0
  server.use(http.post('/api/media', () => {
    uploads += 1
    return HttpResponse.json(addMedia('image', { originalName: `axi-${uploads}.png` }), { status: 201 })
  }))
  const user = userEvent.setup()
  renderApp('/video/train')

  const input = await screen.findByLabelText(t('video.train.import'), { selector: 'input' })
  await user.upload(input, [new File(['a'], 'axi-1.png', { type: 'image/png' }), new File(['b'], 'axi-2.png', { type: 'image/png' })])

  expect(await screen.findByLabelText(t('video.train.caption', { name: 'axi-1.png' }))).toBeInTheDocument()
  expect(await screen.findByLabelText(t('video.train.caption', { name: 'axi-2.png' }))).toBeInTheDocument()
  expect(uploads).toBe(2)
})
