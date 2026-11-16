import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test } from 'vitest'
import { db } from '../../mocks/db'
import { t } from '../../test/t'
import { renderApp, signInAsAdmin } from '../../test/render'


test('creating a key shows the secret once, then only its prefix', async () => {
  signInAsAdmin()
  const user = userEvent.setup()
  renderApp('/admin/keys')

  await screen.findByText('SillyTavern')
  await user.click(screen.getByRole('button', { name: t('keys.new') }))

  const dialog = await screen.findByRole('dialog', { name: t('keys.createTitle') })
  await user.type(within(dialog).getByLabelText(t('keys.name')), 'Hermes')
  await user.click(within(dialog).getByRole('checkbox', { name: new RegExp('^audio') }))
  await user.click(within(dialog).getByRole('button', { name: t('keys.create') }))

  // The plaintext secret is shown, with a warning and a copy button.
  const secretDialog = await screen.findByRole('dialog', { name: t('keys.secretTitle') })
  const secret = within(secretDialog).getByLabelText(t('keys.secretLabel'))
  expect(secret.textContent).toMatch(/^sia_mockSecret/)
  const fullSecret = secret.textContent ?? ''
  expect(within(secretDialog).getByText(t('keys.secretOnce'))).toBeInTheDocument()
  expect(db.keys.at(-1)?.scopes).toEqual(['llm', 'audio'])

  await user.click(within(secretDialog).getByRole('button', { name: t('keys.copy') }))
  expect(await screen.findByText(t('keys.copied'))).toBeInTheDocument()
  expect(await navigator.clipboard.readText()).toBe(fullSecret)

  // Once closed, the secret is gone for good: the list only has the prefix.
  await user.click(within(secretDialog).getByRole('button', { name: t('keys.secretDone') }))
  await waitFor(() => {
    expect(screen.queryByText(fullSecret)).not.toBeInTheDocument()
  })
  const row = (await screen.findByText('Hermes')).closest('tr') as HTMLElement
  expect(within(row).getByText(`${fullSecret.slice(0, 8)}…`)).toBeInTheDocument()
  expect(document.body.textContent).not.toContain(fullSecret)
})

test('revoking a key asks for confirmation', async () => {
  signInAsAdmin()
  const user = userEvent.setup()
  renderApp('/admin/keys')

  await user.click(await screen.findByRole('button', { name: t('keys.revokeAria', { name: 'SillyTavern' }) }))
  const dialog = await screen.findByRole('dialog')
  await user.click(within(dialog).getByRole('button', { name: t('keys.revoke') }))

  expect(await screen.findByText(t('keys.revokedBadge'))).toBeInTheDocument()
  expect(db.keys[0]?.revokedAt).toBeTruthy()
})
