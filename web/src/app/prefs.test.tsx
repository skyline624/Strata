import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test } from 'vitest'
import { t } from '../test/t'
import { renderApp, signInAsAdmin } from '../test/render'


test('language switch flips the whole console between French and English', async () => {
  signInAsAdmin()
  const user = userEvent.setup()
  renderApp('/')

  expect(await screen.findByRole('heading', { level: 1, name: 'Tableau de bord' })).toBeInTheDocument()
  expect(document.documentElement.lang).toBe('fr')

  await user.click(screen.getByRole('button', { name: 'English' }))
  expect(await screen.findByRole('heading', { level: 1, name: 'Dashboard' })).toBeInTheDocument()
  expect(screen.getByRole('link', { name: 'Tasks' })).toBeInTheDocument()
  expect(document.documentElement.lang).toBe('en')
  expect(localStorage.getItem('sia.lang')).toBe('en')
  expect(screen.getByRole('button', { name: 'English' })).toHaveAttribute('aria-pressed', 'true')

  await user.click(screen.getByRole('button', { name: 'Français' }))
  expect(await screen.findByRole('heading', { level: 1, name: 'Tableau de bord' })).toBeInTheDocument()
  expect(localStorage.getItem('sia.lang')).toBe('fr')
})

test('theme switch applies, remembers and resets to the system theme', async () => {
  signInAsAdmin()
  const user = userEvent.setup()
  renderApp('/')
  await screen.findByRole('heading', { level: 1 })

  const dark = screen.getByRole('button', { name: t('theme.dark') })
  const light = screen.getByRole('button', { name: t('theme.light') })
  const system = screen.getByRole('button', { name: t('theme.system') })
  expect(system).toHaveAttribute('aria-pressed', 'true')

  await user.click(dark)
  expect(document.documentElement.dataset['theme']).toBe('dark')
  expect(dark).toHaveAttribute('aria-pressed', 'true')
  expect(localStorage.getItem('sia.theme')).toBe('dark')

  await user.click(light)
  expect(document.documentElement.dataset['theme']).toBe('light')

  await user.click(system)
  await waitFor(() => {
    expect(document.documentElement.dataset['theme']).toBeUndefined()
  })
  expect(localStorage.getItem('sia.theme')).toBeNull()
})
