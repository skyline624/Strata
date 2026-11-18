import { fireEvent, screen, within } from '@testing-library/react'
import { expect, test, vi } from 'vitest'
import { renderApp, signInAsAdmin } from '../../test/render'
import { addMedia } from './mocks'

test('découpe les plans dans l’ordre et suspend les nouveaux lancements', async () => {
  signInAsAdmin()
  renderApp('/video/guided')
  fireEvent.change(await screen.findByLabelText(/Scénario/), { target: { value: 'Un port\n\nUn phare' } })
  fireEvent.click(screen.getByText('Découper le scénario'))
  expect(screen.getAllByLabelText('Description').map(e => (e as HTMLTextAreaElement).value)).toEqual(['Un port', 'Un phare'])
  fireEvent.click(screen.getByText('Suspendre les nouveaux lancements'))
  expect(screen.getAllByText('Générer une prise')[0]).toBeDisabled()
  fireEvent.click(screen.getByText('Reprendre'))
  expect(screen.getAllByText('Générer une prise')[0]).toBeEnabled()
})

test('autorise un dataset après sélection, identité et légende', async () => {
  signInAsAdmin()
  addMedia('image', { originalName: 'portrait.png' })
  renderApp('/image/characters')
  fireEvent.click(await screen.findByText('Ajouter une image candidate'))
  fireEvent.click(await screen.findByText('portrait.png'))
  const download = screen.getByRole('button', { name: /Exporter le dataset/ })
  expect(download).toBeDisabled()
  fireEvent.change(screen.getByLabelText('Identité du personnage'), { target: { value: 'Astrid' } })
  fireEvent.change(screen.getByLabelText('Légende'), { target: { value: 'Portrait de profil' } })
  expect(download).toBeEnabled()
})

test('associe une prise audio à la comparaison', async () => {
  signInAsAdmin()
  const audio = addMedia('audio', { originalName: 'prise.wav' })
  renderApp('/music/listen')
  const take = await screen.findByRole('group', { name: 'Prise A' })
  fireEvent.click(within(take).getByRole('button'))
  fireEvent.click(await screen.findByText('prise.wav'))
  expect(take.querySelector('audio')).toHaveAttribute('src', '/api/media/' + audio.id)
  fireEvent.click(within(take).getByLabelText('Retenir cette prise'))
  expect(screen.getByLabelText('Playlist')).toBeInTheDocument()
})

test('édite les objets de la maquette même sans WebGL', async () => {
  signInAsAdmin()
  const ctx = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(() => null)
  try {
    renderApp('/image/scene')
    fireEvent.click(await screen.findByText('Ajouter un cube'))
    fireEvent.change(screen.getByLabelText('X'), { target: { value: '2' } })
    expect(screen.getByLabelText('X')).toHaveValue(2)
    fireEvent.click(screen.getByText('Retirer'))
    expect(screen.queryByLabelText('X')).toBeNull()
  } finally { ctx.mockRestore() }
})
