import { act, configure, fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeAll, beforeEach, describe, expect, test } from 'vitest'
import { db } from '../../mocks/db'
import { emitSse, FakeEventSource } from '../../test/fakeEventSource'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { llmMock, resetLlmMock } from '../llm/mocks'
import { addResearch, searchMock, setBrowser, setLlm, setSearxng, setTor, setUnresponsive } from './mocks'

beforeAll(() => {
  configure({ asyncUtilTimeout: 5000 })
})

beforeEach(() => {
  resetLlmMock()
  signInAsAdmin()
})

const taskUrl = (id: string) => `/api/tasks/${id}/events`

/** The brain's task ends: the stream says so, like it does. */
async function endTask(taskId: string, state: 'Succeeded' | 'Failed' | 'Cancelled') {
  await waitFor(() => {
    expect(FakeEventSource.openUrls()).toContain(taskUrl(taskId))
  })
  const task = db.tasks.find((x) => x.id === taskId)
  if (!task) throw new Error('no task')
  Object.assign(task, { state, progressDone: state === 'Succeeded' ? 100 : task.progressDone, stage: state === 'Succeeded' ? 'done' : task.stage, endedAt: new Date().toISOString() })
  act(() => {
    emitSse(taskUrl(taskId), task)
  })
}

describe('navigation', () => {
  test('Recherche is in the menu and /search opens the question page', async () => {
    const { router } = renderApp('/search')
    expect(await screen.findByRole('heading', { level: 1, name: t('search.ask.title') })).toBeInTheDocument()
    expect(router.state.location.pathname).toBe('/search/ask')
    expect(within(screen.getByRole('navigation', { name: t('nav.main') })).getByRole('link', { name: t('nav.search') })).toBeInTheDocument()
    // An administrator sees the settings tab.
    expect(screen.getByRole('link', { name: new RegExp(t('search.tabs.settings')) })).toBeInTheDocument()
  })

  test('a plain user has no settings tab and is sent back from the settings page', async () => {
    db.session = { id: 'u1', userName: 'bob', role: 'User', createdAt: new Date().toISOString() }
    const { router } = renderApp('/search/settings')
    await waitFor(() => {
      expect(router.state.location.pathname).toBe('/search/ask')
    })
    expect(screen.queryByRole('link', { name: new RegExp(t('search.tabs.settings')) })).not.toBeInTheDocument()
  })
})

describe('asking a question', () => {
  test('an unavailable model blocks research, but an unloaded model can start on demand', async () => {
    setLlm('Unavailable')
    const { unmount } = renderApp('/search/ask')
    expect(await screen.findByText(t('search.notice.llmDown.title'))).toBeVisible()
    expect(screen.getByRole('button', { name: t('search.ask.go') })).toBeDisabled()
    unmount()
    setLlm('NotLoaded')
    renderApp('/search/ask')
    expect(await screen.findByText(t('search.notice.llmLoading.title.idle'))).toBeVisible()
    expect(screen.getByRole('button', { name: t('search.ask.go') })).toBeEnabled()
  })

  test('an empty question shows an error and nothing is sent', async () => {
    const user = userEvent.setup()
    renderApp('/search/ask')
    await user.click(await screen.findByRole('button', { name: t('search.ask.go') }))
    expect(await screen.findByText(t('search.ask.questionRequired'))).toBeVisible()
    expect(searchMock().calls.research).toHaveLength(0)
  })

  test('the research starts with the chosen mode and sources, and the answer page opens', async () => {
    const user = userEvent.setup()
    const { router } = renderApp('/search/ask')
    await user.type(await screen.findByRole('textbox', { name: t('search.ask.question') }), 'Quelle carte pour un 30B ?')
    await user.click(screen.getByRole('radio', { name: new RegExp(`^${t('search.modes.quality.name')}`) }))
    await user.click(screen.getByRole('checkbox', { name: new RegExp(`^${t('search.sources.discussions.name')}`) }))
    await user.click(screen.getByRole('button', { name: t('search.ask.go') }))

    await waitFor(() => {
      expect(router.state.location.pathname).toMatch(/^\/search\/ask\/.+/)
    })
    expect(searchMock().calls.research[0]).toEqual({ question: 'Quelle carte pour un 30B ?', mode: 'quality', sources: ['web', 'academic'] })
    expect(await screen.findByRole('heading', { level: 1, name: 'Quelle carte pour un 30B ?' })).toBeInTheDocument()
  })

  test('with no source chosen the form refuses', async () => {
    const user = userEvent.setup()
    renderApp('/search/ask')
    await user.type(await screen.findByRole('textbox', { name: t('search.ask.question') }), 'Une question')
    for (const k of ['web', 'academic', 'discussions'] as const) {
      await user.click(screen.getByRole('checkbox', { name: new RegExp(`^${t(`search.sources.${k}.name`)}`) }))
    }
    await user.click(screen.getByRole('button', { name: t('search.ask.go') }))
    expect(await screen.findByText(t('search.ask.sourceRequired'))).toBeVisible()
    expect(searchMock().calls.research).toHaveLength(0)
  })

  test('a 429 says that too many researches run', async () => {
    searchMock().tooMany = true
    const user = userEvent.setup()
    renderApp('/search/ask')
    await user.type(await screen.findByRole('textbox', { name: t('search.ask.question') }), 'Une question')
    await user.click(screen.getByRole('button', { name: t('search.ask.go') }))
    expect(await screen.findByText(t('search.ask.tooMany'))).toBeInTheDocument()
  })

  test('SearXNG down: the notice shows and the button is disabled', async () => {
    setSearxng('down')
    renderApp('/search/ask')
    expect(await screen.findByText(t('search.notice.sxDown.title'))).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('search.ask.go') })).toBeDisabled()
  })

  test('engines failing lately and a stopped browser show their notices', async () => {
    setUnresponsive(['bing: timeout', 'brave: blocked'])
    setBrowser('down')
    renderApp('/search/ask')
    expect(await screen.findByText(t('search.notice.sxDegraded.title'))).toBeInTheDocument()
    expect(await screen.findByText(t('search.notice.browser.down.title'))).toBeInTheDocument()
  })
})

describe('a finished research', () => {
  test('shows the answer with its citations, the sources, and highlights a source on click', async () => {
    const user = userEvent.setup()
    const { research } = addResearch({ state: 'Succeeded' })
    renderApp(`/search/ask/${research.id}`)

    expect(await screen.findByRole('heading', { level: 3, name: 'En bref' })).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: /^Source 1 :/ }).length).toBeGreaterThan(0)
    // The paragraph no source backs is tagged, and the brain's warnings become badges.
    expect(screen.getByText(t('search.answer.noSource'))).toBeInTheDocument()
    expect(screen.getByText(t('search.answer.unsourced', { count: 1 }))).toBeInTheDocument()
    expect(screen.getByText(t('search.answer.removed', { count: 1 }))).toBeInTheDocument()

    await user.click(screen.getAllByRole('button', { name: /^Source 3 :/ })[0] as HTMLElement)
    expect(document.getElementById('src-3')).toHaveClass('srcOn')
    // Sources the answer does not cite are listed apart.
    expect(screen.getByText(t('search.answer.others', { count: 2 }))).toBeInTheDocument()
  })

  test('"Continue in the chat" makes a conversation of the question and the answer with its sources', async () => {
    const user = userEvent.setup()
    const { research } = addResearch({ state: 'Succeeded' })
    const { router } = renderApp(`/search/ask/${research.id}`)
    await user.click(await screen.findByRole('button', { name: t('search.answer.chat') }))

    await waitFor(() => {
      expect(router.state.location.pathname).toBe('/llm')
    })
    const conversation = llmMock.conversations[0]
    expect(router.state.location.search).toBe(`?c=${conversation?.id ?? ''}`)
    expect(conversation?.messages.map((m) => m.role)).toEqual(['user', 'assistant'])
    expect(conversation?.messages[0]?.content).toBe(research.question)
    const answer = conversation?.messages[1]?.content ?? ''
    expect(answer).toContain('En bref')
    expect(answer).toContain(t('search.answer.sourcesList'))
    expect(answer).toMatch(/\[1\] .+ — https:\/\//)
  })

  test('"Run again in depth" starts a quality research of the same question', async () => {
    const user = userEvent.setup()
    const { research } = addResearch({ state: 'Succeeded', mode: 'balanced' })
    const { router } = renderApp(`/search/ask/${research.id}`)
    await user.click(await screen.findByRole('button', { name: t('search.answer.deeper') }))
    await waitFor(() => {
      expect(searchMock().calls.research[0]).toMatchObject({ question: research.question, mode: 'quality' })
    })
    await waitFor(() => {
      expect(searchMock().researches.at(-1)?.sessionRootId).toBe(research.id)
    })
    expect(router.state.location.pathname).toBe(`/search/ask/${research.id}`)
  })

  test('submits a follow-up in the same session and reopens the previous answer', async () => {
    const user = userEvent.setup()
    const { research } = addResearch({ state: 'Succeeded', question: 'Quel moteur choisir ?' })
    const { router } = renderApp(`/search/ask/${research.id}`)
    const question = 'Et pour le contexte long ?'
    await user.type(await screen.findByRole('textbox', { name: t('search.session.followUp') }), question)
    await user.click(screen.getByRole('button', { name: t('search.session.send') }))
    expect(await screen.findByRole('heading', { name: question })).toBeInTheDocument()
    expect(router.state.location.pathname).toBe(`/search/ask/${research.id}`)
    expect(searchMock().researches.at(-1)?.sessionRootId).toBe(research.id)
    await user.click(within(screen.getByRole('navigation', { name: t('search.session.title') })).getByText(research.question))
    await user.click(screen.getByRole('link', { name: t('search.session.openAnswer') }))
    expect(await screen.findByRole('heading', { level: 3, name: 'En bref' })).toBeInTheDocument()
  })

  test('deleting asks first, then removes the research and goes back to the question page', async () => {
    const user = userEvent.setup()
    const { research } = addResearch({ state: 'Succeeded' })
    const { router } = renderApp(`/search/ask/${research.id}`)
    await user.click(await screen.findByRole('button', { name: t('common.delete') }))
    const dialog = await screen.findByRole('dialog', { name: t('search.delete.title') })
    expect(searchMock().researches).toHaveLength(1)
    await user.click(within(dialog).getByRole('button', { name: t('common.delete') }))
    await waitFor(() => {
      expect(router.state.location.pathname).toBe('/search/ask')
    })
    expect(searchMock().researches).toHaveLength(0)
  })

  test('an unknown research says so', async () => {
    renderApp('/search/ask/00000000-0000-4000-8000-0000000000ff')
    expect(await screen.findByText(t('search.answer.missing'))).toBeInTheDocument()
  })
})

describe('a running research', () => {
  test('shows live queries, page outcomes and a partial answer with its citations', async () => {
    const { research } = addResearch({ state: 'Running', progress: 90 })
    renderApp(`/search/ask/${research.id}`)
    expect(await screen.findByRole('heading', { name: t('search.run.queries') })).toBeVisible()
    const pages = screen.getByRole('region', { name: t('search.run.pagesLabel') })
    expect(within(pages).getByText('boutique-gpu.fr')).toBeVisible()
    expect(within(pages).getAllByText((text) => text.startsWith(t('search.page.status.skipped_robots'))).length).toBeGreaterThan(0)
    expect(within(pages).getAllByText(t('search.page.js')).length).toBeGreaterThan(0)
    expect(screen.getByText(t('search.answer.writing'))).toBeVisible()
    expect(screen.getAllByRole('button', { name: /^Source 1 :/ }).length).toBeGreaterThan(0)
    expect(screen.queryByRole('button', { name: t('search.answer.chat') })).not.toBeInTheDocument()
  })

  test('shows the stage the task reports, then the answer when the task ends', async () => {
    const { research, task } = addResearch({ state: 'Running', progress: 47 })
    renderApp(`/search/ask/${research.id}`)

    expect(await screen.findByText(t('search.run.doing.read', { n: 4, total: 9 }))).toBeInTheDocument()
    expect(screen.getByRole('progressbar', { name: t('search.run.progress') })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('search.run.cancel') })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { level: 3, name: 'En bref' })).not.toBeInTheDocument()

    await endTask(task.id, 'Succeeded')
    expect(await screen.findByRole('heading', { level: 3, name: 'En bref' })).toBeInTheDocument()
    expect(screen.queryByRole('progressbar', { name: t('search.run.progress') })).not.toBeInTheDocument()
  })

  test('a queued research says it waits for the model', async () => {
    const { research } = addResearch({ state: 'Queued' })
    renderApp(`/search/ask/${research.id}`)
    expect(await screen.findByText(t('search.run.llmStarting'))).toBeInTheDocument()
  })

  test('cancelling stops the task and keeps the research without an answer', async () => {
    const user = userEvent.setup()
    const { research, task } = addResearch({ state: 'Running', progress: 30 })
    renderApp(`/search/ask/${research.id}`)
    await user.click(await screen.findByRole('button', { name: t('search.run.cancel') }))
    await waitFor(() => {
      expect(task.state).toBe('Cancelled')
    })
    expect(await screen.findByRole('heading', { level: 2, name: t('search.run.cancelled') })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('search.run.again') })).toBeInTheDocument()
  })

  test('the other tabs show where it is, and a link back', async () => {
    const { research } = addResearch({ state: 'Running', progress: 47 })
    renderApp('/search/history')
    const pill = await screen.findByRole('link', { name: new RegExp(t('search.activity.running', { stage: t('search.stage.readN', { n: 4, total: 9 }) })) })
    expect(pill).toHaveAttribute('href', `/search/ask/${research.id}`)
  })
})

describe('a failed research', () => {
  test('gives the brain’s reason and a way to start again', async () => {
    const { research } = addResearch({ state: 'Failed', progress: 77, failure: 'The language model failed to start: out of memory.' })
    renderApp(`/search/ask/${research.id}`)
    expect(await screen.findByText(/out of memory/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('search.run.again') })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('search.run.edit') })).toBeInTheDocument()
  })

  test('"Edit the question" puts it back in the form', async () => {
    const user = userEvent.setup()
    const { research } = addResearch({ state: 'Failed', progress: 77, question: 'Ma question à retoucher', mode: 'speed' })
    const { router } = renderApp(`/search/ask/${research.id}`)
    await user.click(await screen.findByRole('button', { name: t('search.run.edit') }))
    await waitFor(() => {
      expect(router.state.location.pathname).toBe('/search/ask')
    })
    expect(await screen.findByRole('textbox', { name: t('search.ask.question') })).toHaveValue('Ma question à retoucher')
    expect(screen.getByRole('radio', { name: new RegExp(`^${t('search.modes.speed.name')}`) })).toBeChecked()
  })
})

describe('history', () => {
  test('lists the researches by day, filters them and finds them by words', async () => {
    const user = userEvent.setup()
    addResearch({ state: 'Succeeded', question: 'Alpha : quel moteur ?', ageMinutes: 5 })
    addResearch({ state: 'Cancelled', progress: 40, question: 'Bravo : quel pare-feu ?', ageMinutes: 60 * 30 })
    addResearch({ state: 'Failed', progress: 77, question: 'Charlie : quelle carte ?', ageMinutes: 60 * 24 * 20 })
    renderApp('/search/history')

    expect(await screen.findByRole('link', { name: 'Alpha : quel moteur ?' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 2, name: t('search.history.day.today') })).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 2, name: t('search.history.day.older') })).toBeInTheDocument()

    await user.selectOptions(screen.getByLabelText(t('search.history.filter')), 'Failed')
    expect(screen.queryByRole('link', { name: 'Alpha : quel moteur ?' })).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Charlie : quelle carte ?' })).toBeInTheDocument()

    await user.selectOptions(screen.getByLabelText(t('search.history.filter')), 'all')
    await user.type(screen.getByRole('searchbox', { name: t('search.history.search') }), 'PARE-feu')
    expect(screen.getByRole('link', { name: 'Bravo : quel pare-feu ?' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Alpha : quel moteur ?' })).not.toBeInTheDocument()

    await user.clear(screen.getByRole('searchbox', { name: t('search.history.search') }))
    await user.type(screen.getByRole('searchbox', { name: t('search.history.search') }), 'zzzz')
    expect(await screen.findByText(t('search.history.noMatch'))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('search.history.reset') }))
    expect(await screen.findByRole('link', { name: 'Alpha : quel moteur ?' })).toBeInTheDocument()
  })

  test('an empty history invites to ask', async () => {
    renderApp('/search/history')
    expect(await screen.findByText(t('search.history.empty'))).toBeInTheDocument()
  })

  test('deleting a research asks first', async () => {
    const user = userEvent.setup()
    addResearch({ state: 'Succeeded', question: 'À supprimer' })
    renderApp('/search/history')
    await user.click(await screen.findByRole('button', { name: t('search.history.delete', { question: 'À supprimer' }) }))
    const dialog = await screen.findByRole('dialog', { name: t('search.delete.title') })
    await user.click(within(dialog).getByRole('button', { name: t('common.delete') }))
    await waitFor(() => {
      expect(searchMock().researches).toHaveLength(0)
    })
    expect(await screen.findByText(t('search.history.empty'))).toBeInTheDocument()
  })
})

describe('raw search', () => {
  const box = () => screen.findByRole('searchbox', { name: t('search.raw.query') })

  test('a short query is refused', async () => {
    const user = userEvent.setup()
    renderApp('/search/raw')
    await user.type(await box(), 'a')
    await user.click(screen.getByRole('button', { name: t('search.raw.go') }))
    expect(await screen.findByText(t('search.raw.tooShort'))).toBeVisible()
    expect(searchMock().calls.query).toHaveLength(0)
  })

  test('sends the query with the sources and lists the results; a source change searches again', async () => {
    const user = userEvent.setup()
    setUnresponsive(['bing: timeout'])
    renderApp('/search/raw')
    await user.type(await box(), 'vllm llama.cpp')
    await user.click(screen.getByRole('button', { name: t('search.raw.go') }))

    expect(await screen.findByRole('link', { name: /Servir un modèle de 30 milliards/ })).toBeInTheDocument()
    expect(searchMock().calls.query[0]).toEqual({ query: 'vllm llama.cpp', categories: ['web', 'academic', 'discussions'], maxResults: 30 })
    expect(screen.getByText(t('search.raw.unresponsive', { names: 'bing: timeout' }))).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: t('search.sources.academic.name'), pressed: true }))
    await waitFor(() => {
      expect(searchMock().calls.query).toHaveLength(2)
    })
    expect(searchMock().calls.query[1]?.categories).toEqual(['web', 'discussions'])

    await user.click(screen.getByRole('button', { name: t('search.sources.onion.name') }))
    await waitFor(() => expect(searchMock().calls.query.at(-1)?.categories).toContain('onion'))
  })

  test('shows ten results and five more on demand', async () => {
    const user = userEvent.setup()
    renderApp('/search/raw')
    await user.type(await box(), 'vllm')
    await user.click(screen.getByRole('button', { name: t('search.raw.go') }))
    await screen.findByRole('link', { name: /Servir un modèle de 30 milliards/ })
    const before = screen.getAllByRole('button', { name: t('search.raw.read') }).length
    expect(before).toBe(10)
    await user.click(screen.getByRole('button', { name: t('search.raw.more', { count: 5 }) }))
    expect(screen.getAllByRole('button', { name: t('search.raw.read') }).length).toBeGreaterThan(before)
  })

  test('no result, and no source at all, each have their message', async () => {
    const user = userEvent.setup()
    renderApp('/search/raw')
    await user.type(await box(), 'zzzz')
    await user.click(screen.getByRole('button', { name: t('search.raw.go') }))
    expect(await screen.findByText(t('search.raw.none', { query: 'zzzz' }))).toBeInTheDocument()
    for (const k of ['web', 'academic', 'discussions'] as const) {
      await user.click(screen.getByRole('button', { name: t(`search.sources.${k}.name`), pressed: true }))
    }
    expect(await screen.findByText(t('search.raw.noSourceTitle'))).toBeInTheDocument()
  })

  test('"Read the page" opens the reader on that address', async () => {
    const user = userEvent.setup()
    const { router } = renderApp('/search/raw')
    await user.type(await box(), 'vllm')
    await user.click(screen.getByRole('button', { name: t('search.raw.go') }))
    await user.click((await screen.findAllByRole('button', { name: t('search.raw.read') }))[0] as HTMLElement)
    await waitFor(() => {
      expect(router.state.location.pathname).toBe('/search/read')
    })
    expect(await screen.findByRole('heading', { level: 2, name: /Servir un modèle de 30 milliards/ })).toBeInTheDocument()
    expect(searchMock().calls.fetch[0]).toMatchObject({ url: 'https://guide-inference.dev/30b-sur-24-go' })
  })

  test('"Write an answer with these sources" carries the query to the question form', async () => {
    const user = userEvent.setup()
    const { router } = renderApp('/search/raw')
    await user.type(await box(), 'vllm llama.cpp')
    await user.click(screen.getByRole('button', { name: t('search.raw.go') }))
    await user.click(await screen.findByRole('button', { name: t('search.raw.toResearch') }))
    await waitFor(() => {
      expect(router.state.location.pathname).toBe('/search/ask')
    })
    expect(await screen.findByRole('textbox', { name: t('search.ask.question') })).toHaveValue('vllm llama.cpp')
  })

  test('the engines’ own numbers appear and a suggestion re-runs the search', async () => {
    const user = userEvent.setup()
    renderApp('/search/raw')
    await user.type(await box(), 'capital of France')
    await user.click(screen.getByRole('button', { name: t('search.raw.go') }))

    await screen.findByRole('link', { name: /Servir un modèle de 30 milliards/ })
    // The summary line carries the engines' own numbers.
    const summary = screen.getByText((content, el) => el?.tagName === 'P' && content.includes(t('search.raw.searxngTime', { ms: 42 })))
    expect(summary.textContent).toContain(t('search.raw.totalFound', { count: 1234 }))
    // The correction and the suggestions are said…
    expect(screen.getByText(new RegExp(t('search.raw.corrections', { corrections: 'capital' })))).toBeVisible()
    const before = searchMock().calls.query.length
    await user.click(screen.getByRole('button', { name: 'capital de la France' }))
    await waitFor(() => {
      expect(searchMock().calls.query).toHaveLength(before + 1)
    })
    // …and a suggestion runs the search for the suggested query.
    expect(searchMock().calls.query.at(-1)).toMatchObject({ query: 'capital de la France' })
  })

  test('the header shows the Tor proxy once one is configured', async () => {
    setTor('ok')
    renderApp('/search/raw')
    expect(await screen.findByText(new RegExp(t('search.health.tor')))).toBeInTheDocument()
    expect(screen.getByText(new RegExp(`${t('search.health.tor')}.*${t('search.health.state.ok')}`))).toBeVisible()
  })

  test('the header shows a down Tor proxy as a warning', async () => {
    setTor('down')
    renderApp('/search/raw')
    expect(await screen.findByText(new RegExp(`${t('search.health.tor')}.*${t('search.health.state.down')}`))).toBeVisible()
  })
})

describe('reading a page', () => {
  const address = () => screen.findByRole('textbox', { name: t('search.read.address') })
  const go = () => screen.getByRole('button', { name: t('search.read.go') })

  test('an address that is not http(s) is refused before any call', async () => {
    const user = userEvent.setup()
    renderApp('/search/read')
    await user.type(await address(), 'ftp://exemple.org/a')
    await user.click(go())
    expect(await screen.findByText(t('search.read.urlInvalid'))).toBeVisible()
    expect(searchMock().calls.fetch).toHaveLength(0)
  })

  test('shows the title, the facts and the readable text; the Markdown view shows the source', async () => {
    const user = userEvent.setup()
    renderApp('/search/read')
    await user.type(await address(), 'guide-inference.dev/30b')
    await user.click(go())

    expect(await screen.findByRole('heading', { level: 2, name: /Servir un modèle de 30 milliards/ })).toBeInTheDocument()
    expect(searchMock().calls.fetch[0]).toEqual({ url: 'https://guide-inference.dev/30b', maxChars: 60000 })
    expect(screen.getByText(t('search.read.methodDirect'))).toBeInTheDocument()
    const reading = screen.getByRole('region', { name: t('search.read.extractedLabel') })
    expect(within(reading).getByRole('heading', { level: 3, name: 'Ce qui occupe la mémoire' })).toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: t('search.read.viewMd') }))
    expect(within(screen.getByRole('region', { name: t('search.read.extractedLabel') })).getByText(/### Ce qui occupe la mémoire/)).toBeInTheDocument()
  })

  test('forcing the JavaScript rendering sends render: true', async () => {
    const user = userEvent.setup()
    renderApp('/search/read')
    await user.type(await address(), 'https://exemple.org/page')
    await user.click(screen.getByRole('switch', { name: new RegExp(t('search.read.force')) }))
    await user.click(go())
    await screen.findByRole('heading', { level: 2, name: /Servir un modèle/ })
    expect(searchMock().calls.fetch[0]).toMatchObject({ render: true })
    expect((await screen.findAllByText(t('search.read.js'))).length).toBeGreaterThan(0)
  })

  test.each([
    [403, 'robots'],
    [413, 'tooBig'],
    [504, 'timeout'],
    [429, 'rateLimited'],
    [502, 'other'],
  ] as const)('a %i answer says why (%s)', async (status, kind) => {
    searchMock().fetchFailure = status
    const user = userEvent.setup()
    renderApp('/search/read')
    await user.type(await address(), 'https://exemple.org/page')
    await user.click(go())
    expect(await screen.findByText(t(`search.read.errors.${kind}.title`))).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('search.read.another') })).toBeInTheDocument()
  })

  test('a private address is refused by the brain', async () => {
    const user = userEvent.setup()
    renderApp('/search/read')
    await user.type(await address(), 'http://192.168.1.20/admin')
    await user.click(go())
    expect(await screen.findByText(t('search.read.errors.refused.title'))).toBeInTheDocument()
  })
})

describe('settings', () => {
  test('shows the services and their tests', async () => {
    const user = userEvent.setup()
    renderApp('/search/settings')
    expect(await screen.findByText(t('search.settings.svc.searxng'))).toBeInTheDocument()
    expect(screen.getByText(t('search.settings.detail.searxng.ok', { count: 9 }))).toBeInTheDocument()
    await user.click(screen.getAllByRole('button', { name: t('search.settings.test') })[0] as HTMLElement)
    expect(await screen.findByText(/Disponible · 9 moteurs/)).toBeInTheDocument()
  })

  test('the Tor proxy row shows its state', async () => {
    setTor('ok')
    renderApp('/search/settings')
    const svc = await screen.findByText(t('search.settings.svc.tor'))
    const row = within(svc.closest('li') as HTMLElement)
    expect(row.getByText(t('search.settings.badge.tor.ok'))).toBeInTheDocument()
    expect(row.getByText(t('search.settings.detail.tor.ok'))).toBeInTheDocument()
  })

  test('a missing Tor proxy is said, not hidden', async () => {
    renderApp('/search/settings')
    const svc = await screen.findByText(t('search.settings.svc.tor'))
    const row = within(svc.closest('li') as HTMLElement)
    expect(row.getByText(t('search.settings.badge.tor.absent'))).toBeInTheDocument()
  })

  test('a change shows the save bar; saving sends the settings, the pause in milliseconds', async () => {
    const user = userEvent.setup()
    renderApp('/search/settings')
    const delay = await screen.findByLabelText(new RegExp(`^${t('search.settings.delay')}`))
    expect(screen.getByText(t('search.settings.upToDate'))).toBeInTheDocument()
    fireEvent.change(delay, { target: { value: '2.5' } })
    expect(await screen.findByText(t('search.settings.unsaved'))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('common.save') }))
    await waitFor(() => {
      expect(searchMock().settings.hostIntervalMs).toBe(2500)
    })
    expect(await screen.findByText(new RegExp(`^${t('search.settings.savedAt', { at: '\\d' })}`))).toBeInTheDocument()
  })

  test('a value out of range blocks the save', async () => {
    renderApp('/search/settings')
    const rpm = await screen.findByLabelText(new RegExp(`^${t('search.settings.rpm')}`))
    fireEvent.change(rpm, { target: { value: '0' } })
    expect(await screen.findByText(t('search.settings.range', { min: 1, max: 6000 }))).toBeVisible()
    expect(screen.getByRole('button', { name: t('common.save') })).toBeDisabled()
  })

  test('turning robots.txt off warns, and asks to confirm before saving', async () => {
    const user = userEvent.setup()
    renderApp('/search/settings')
    await user.click(await screen.findByRole('switch', { name: new RegExp(t('search.settings.robots')) }))
    expect(screen.getByText(t('search.settings.robotsOff.title'))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('common.save') }))
    const dialog = await screen.findByRole('dialog', { name: t('search.settings.robotsConfirm.title') })
    expect(searchMock().settings.respectRobots).toBe(true)
    await user.click(within(dialog).getByRole('button', { name: t('search.settings.robotsConfirm.label') }))
    await waitFor(() => {
      expect(searchMock().settings.respectRobots).toBe(false)
    })
  })

  test('cancelling puts the saved values back', async () => {
    const user = userEvent.setup()
    renderApp('/search/settings')
    const delay = await screen.findByLabelText(new RegExp(`^${t('search.settings.delay')}`))
    fireEvent.change(delay, { target: { value: '9' } })
    await user.click(await screen.findByRole('button', { name: t('common.cancel') }))
    expect(screen.getByLabelText(new RegExp(`^${t('search.settings.delay')}`))).toHaveValue(1)
  })
})
