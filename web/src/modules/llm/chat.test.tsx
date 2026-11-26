import { configure, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeAll, beforeEach, describe, expect, test } from 'vitest'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { llmMock, resetLlmMock } from './mocks'

// Streaming, saving and refetching take several round trips; files run in parallel and can be slow.
beforeAll(() => {
  configure({ asyncUtilTimeout: 5000 })
})

beforeEach(() => {
  resetLlmMock()
  signInAsAdmin()
})

const box = () => screen.findByRole('textbox', { name: t('llm.message') })
const send = () => screen.getByRole('button', { name: t('llm.send') })
const log = () => screen.getByRole('log', { name: t('llm.messages') })

/** The select options only appear once `/v1/models` answered. */
async function ready() {
  const model = await screen.findByRole('combobox', { name: t('llm.model') })
  await within(model).findByRole('option', { name: 'fake-llm' })
  return model
}

describe('sending a message', () => {
  test('creates the conversation, streams the answer and saves both messages', async () => {
    const user = userEvent.setup()
    const { router } = renderApp('/llm')
    await ready()
    expect(screen.getByText(t('llm.empty'))).toBeInTheDocument()

    await user.type(await box(), 'hello there{Enter}')

    // The live answer is swapped for the stored one when saved: look it up again rather than hold the element.
    // The live answer can render a tick before the saved user message does: wait for both together.
    await waitFor(() => {
      expect(within(log()).getByText('echo: hello there')).toBeInTheDocument()
      expect(within(log()).getByText('hello there')).toBeInTheDocument()
    })
    const request = llmMock.requests[0]
    expect(request).toMatchObject({ model: 'fake-llm', stream: true, messages: [{ role: 'user', content: 'hello there' }] })
    expect(request).not.toHaveProperty('reasoning_effort')

    // The answer is stored once the stream ended; the URL now points at the new conversation.
    await waitFor(() => {
      expect(llmMock.conversations[0]?.messages.map((m) => [m.role, m.content])).toEqual([
        ['user', 'hello there'],
        ['assistant', 'echo: hello there'],
      ])
    })
    expect(router.state.location.search).toBe('?c=c1')
    expect(await screen.findByRole('button', { name: 'hello there' })).toHaveAttribute('aria-current', 'true')
    expect(await box()).toHaveValue('')
  })

  test('a follow-up carries the whole history', async () => {
    const user = userEvent.setup()
    renderApp('/llm')
    await ready()
    await user.type(await box(), 'first{Enter}')
    await within(log()).findByText('echo: first')
    await waitFor(() => {
      expect(llmMock.conversations[0]?.messages).toHaveLength(2)
    })

    await user.type(await box(), 'second{Enter}')
    await within(log()).findByText('echo: second')

    expect(llmMock.requests[1]).toMatchObject({
      messages: [
        { role: 'user', content: 'first' },
        { role: 'assistant', content: 'echo: first' },
        { role: 'user', content: 'second' },
      ],
    })
  })

  test('the send button needs a message, and Shift+Enter writes a new line instead of sending', async () => {
    const user = userEvent.setup()
    renderApp('/llm')
    await ready()
    expect(send()).toBeDisabled()

    await user.type(await box(), 'line one{Shift>}{Enter}{/Shift}line two')

    expect(await box()).toHaveValue('line one\nline two')
    expect(send()).toBeEnabled()
    expect(llmMock.requests).toHaveLength(0)
  })

  test('a failure is shown, the question is kept and nothing is saved as an answer', async () => {
    llmMock.chatFailure = 503
    const user = userEvent.setup()
    renderApp('/llm')
    await ready()

    await user.type(await box(), 'anyone there?{Enter}')

    expect(await screen.findByRole('alert')).toHaveTextContent(t('llm.failed', { message: 'The engine failed to start.' }))
    expect(llmMock.conversations[0]?.messages.map((m) => m.role)).toEqual(['user'])
    expect(within(log()).getByText('anyone there?')).toBeInTheDocument()
  })
})

describe('reasoning', () => {
  test('is requested with the chosen effort and folded under a toggle once the answer is there', async () => {
    const user = userEvent.setup()
    renderApp('/llm')
    await ready()
    await user.selectOptions(screen.getByRole('combobox', { name: t('llm.effort') }), t('llm.efforts.medium'))

    await user.type(await box(), 'think about it{Enter}')

    await within(log()).findByText('echo: think about it')
    expect(llmMock.requests[0]).toMatchObject({ reasoning_effort: 'medium' })
    await waitFor(() => {
      expect(llmMock.conversations[0]?.messages[1]?.reasoning).toBe('thinking (medium)')
    })
    // Saved: the live answer gave way to the stored one, which starts folded.
    const toggle = await within(log()).findByRole('button', { name: t('llm.reasoning') })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(within(log()).getByText('thinking (medium)')).not.toBeVisible()

    await user.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(within(log()).getByText('thinking (medium)')).toBeVisible()
  })

  test('the effort choice is remembered', async () => {
    const user = userEvent.setup()
    const first = renderApp('/llm')
    await ready()
    await user.selectOptions(screen.getByRole('combobox', { name: t('llm.effort') }), t('llm.efforts.high'))
    first.unmount()

    renderApp('/llm')
    await ready()

    expect(screen.getByRole('combobox', { name: t('llm.effort') })).toHaveValue('high')
  })
})

describe('images', () => {
  test('are attached as thumbnails, sent as image_url parts and shown in the conversation', async () => {
    const user = userEvent.setup()
    renderApp('/llm')
    await ready()
    const file = new File([new Uint8Array([137, 80, 78, 71])], 'cat.png', { type: 'image/png' })

    await user.upload(screen.getByLabelText(t('llm.attach')), file)
    expect(await screen.findByRole('img', { name: t('llm.attachment', { n: 1 }) })).toHaveAttribute('src', expect.stringMatching(/^data:image\/png;base64,/))
    await user.type(await box(), 'what is this{Enter}')

    await within(log()).findByText('echo: what is this')
    const content = (llmMock.requests[0] as { messages: { content: { type: string; text?: string; image_url?: { url: string } }[] }[] }).messages[0]?.content
    expect(content?.[0]).toEqual({ type: 'text', text: 'what is this' })
    expect(content?.[1]?.image_url?.url).toMatch(/^data:image\/png;base64,/)
    await waitFor(() => {
      expect(llmMock.conversations[0]?.messages[0]?.images).toHaveLength(1)
    })
    // The composer thumbnail is gone, the one in the history remains.
    await within(log()).findByRole('img', { name: t('llm.attachment', { n: 1 }) })
    expect(screen.getAllByRole('img', { name: t('llm.attachment', { n: 1 }) })).toHaveLength(1)
  })

  test('an attachment can be removed before sending, and an image alone is a message', async () => {
    const user = userEvent.setup()
    renderApp('/llm')
    await ready()
    const input = screen.getByLabelText(t('llm.attach'))

    await user.upload(input, new File(['x'], 'a.png', { type: 'image/png' }))
    await user.click(await screen.findByRole('button', { name: t('llm.removeImage', { n: 1 }) }))
    expect(screen.queryByRole('img')).not.toBeInTheDocument()
    expect(send()).toBeDisabled()

    await user.upload(input, new File(['x'], 'b.png', { type: 'image/png' }))
    await waitFor(() => {
      expect(send()).toBeEnabled()
    })
  })

  test('refuses what is not an image', async () => {
    const user = userEvent.setup({ applyAccept: false })
    renderApp('/llm')
    await ready()

    await user.upload(screen.getByLabelText(t('llm.attach')), new File(['hi'], 'notes.txt', { type: 'text/plain' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(t('llm.badImage', { name: 'notes.txt' }))
    expect(screen.queryByRole('img')).not.toBeInTheDocument()
  })
})

describe('stop', () => {
  test('ends the answer early, keeps what was written and gives the composer back', async () => {
    llmMock.tokenDelayMs = 40
    const user = userEvent.setup()
    renderApp('/llm')
    await ready()

    await user.type(await box(), 'one two three four five six seven eight{Enter}')
    await within(log()).findByText(/^echo: one/)
    await user.click(await screen.findByRole('button', { name: t('llm.stop') }))

    expect(await screen.findByRole('button', { name: t('llm.send') })).toBeInTheDocument()
    await waitFor(() => {
      expect(llmMock.conversations[0]?.messages).toHaveLength(2)
    })
    const saved = llmMock.conversations[0]?.messages[1]?.content ?? ''
    expect(saved).toMatch(/^echo: one/)
    expect(saved.length).toBeLessThan('echo: one two three four five six seven eight'.length)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(await box()).toBeEnabled()
  })
})

describe('models', () => {
  test('lists what the brain offers and remembers the choice on the conversation', async () => {
    const user = userEvent.setup()
    renderApp('/llm')
    const picker = await ready()
    expect(within(picker).getAllByRole('option').map((o) => o.textContent)).toEqual(['fake-llm', 'mini'])

    await user.selectOptions(picker, 'mini')
    await user.type(await box(), 'hi{Enter}')
    await within(log()).findByText('echo: hi')

    expect(llmMock.requests[0]).toMatchObject({ model: 'mini' })
    expect(llmMock.conversations[0]?.model).toBe('mini')
  })

  test('says so when no model is available, and when the list cannot be loaded', async () => {
    llmMock.models = []
    const first = renderApp('/llm')
    expect(await screen.findByText(t('llm.noModelsHelp'))).toBeInTheDocument()
    expect(await box()).toBeEnabled()
    expect(send()).toBeDisabled()
    first.unmount()

    llmMock.modelsFailure = 503
    renderApp('/llm')
    expect(await screen.findByText(t('llm.modelsFailed'), {}, { timeout: 5000 })).toBeInTheDocument()
  })
})

describe('conversations', () => {
  const seed = () => {
    const now = Date.now()
    llmMock.conversations.push(
      {
        id: 'old',
        title: 'Recipes',
        model: 'mini',
        createdAt: new Date(now - 2000).toISOString(),
        updatedAt: new Date(now - 2000).toISOString(),
        messages: [
          { id: 'm1', role: 'user', content: 'a pancake recipe?', images: [], createdAt: new Date(now - 2000).toISOString() },
          { id: 'm2', role: 'assistant', content: 'Flour, eggs, milk.', reasoning: 'checking the pantry', images: [], createdAt: new Date(now - 1900).toISOString() },
        ],
      },
      { id: 'new', title: 'Trip', model: null, createdAt: new Date(now - 1000).toISOString(), updatedAt: new Date(now - 1000).toISOString(), messages: [] },
    )
  }

  test('are listed newest first, open on click with their model, and a new one starts blank', async () => {
    seed()
    const user = userEvent.setup()
    renderApp('/llm')
    const items = await screen.findAllByRole('button', { name: /^(Trip|Recipes)$/ })
    expect(items.map((i) => i.textContent)).toEqual(['Trip', 'Recipes'])

    await user.click(items[1] as HTMLElement)

    expect(await within(log()).findByText('Flour, eggs, milk.')).toBeInTheDocument()
    expect(within(log()).getByText('a pancake recipe?')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: t('llm.model') })).toHaveValue('mini')
    expect(screen.getByRole('button', { name: 'Recipes' })).toHaveAttribute('aria-current', 'true')

    await user.click(screen.getByRole('button', { name: t('llm.new') }))
    expect(await screen.findByText(t('llm.empty'))).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Recipes' })).not.toHaveAttribute('aria-current')
  })

  test('deleting asks first, then removes the conversation and leaves it', async () => {
    seed()
    const user = userEvent.setup()
    renderApp('/llm?c=old')
    await ready()
    await within(log()).findByText('Flour, eggs, milk.')

    await user.click(screen.getByRole('button', { name: t('llm.deleteAria', { title: 'Recipes' }) }))
    const dialog = await screen.findByRole('dialog', { name: t('llm.deleteTitle') })
    expect(dialog).toHaveTextContent(t('llm.deleteBody', { title: 'Recipes' }))
    await user.click(within(dialog).getByRole('button', { name: t('common.cancel') }))
    expect(llmMock.conversations).toHaveLength(2)

    await user.click(screen.getByRole('button', { name: t('llm.deleteAria', { title: 'Recipes' }) }))
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: t('llm.deleteConfirm') }))

    await waitFor(() => {
      expect(llmMock.conversations.map((c) => c.id)).toEqual(['new'])
    })
    expect(await screen.findByText(t('llm.empty'))).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Recipes' })).not.toBeInTheDocument()
  })

  test('an untitled conversation gets a readable name', async () => {
    llmMock.conversations.push({ id: 'x', title: '', model: null, createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), messages: [] })
    renderApp('/llm')

    expect(await screen.findByRole('button', { name: t('llm.untitled') })).toBeInTheDocument()
  })
})
