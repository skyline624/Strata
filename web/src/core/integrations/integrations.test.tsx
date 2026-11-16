import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test } from 'vitest'
import { t } from '../../test/t'
import { renderApp, signInAsAdmin } from '../../test/render'

test('the integrations page shows the MCP address, the Claude Code command and the OpenAI base URL', async () => {
  signInAsAdmin()
  const user = userEvent.setup()
  renderApp('/integrations')

  await screen.findByRole('heading', { level: 1, name: t('integrations.title') })
  const origin = window.location.origin
  expect(screen.getByLabelText(t('integrations.mcp.url'))).toHaveTextContent(`${origin}/mcp`)
  expect(screen.getByLabelText(t('integrations.mcp.command'))).toHaveTextContent(
    `claude mcp add --transport http serveur-ia ${origin}/mcp --header "Authorization: Bearer ${t('integrations.keyPlaceholder')}"`,
  )
  expect(screen.getByLabelText(t('integrations.openai.baseUrl'))).toHaveTextContent(`${origin}/v1`)

  const card = screen.getByRole('region', { name: t('integrations.openai.title') })
  await user.click(within(card).getAllByRole('button', { name: t('integrations.copy') })[0]!)
  expect(await navigator.clipboard.readText()).toBe(`${origin}/v1`)
})
