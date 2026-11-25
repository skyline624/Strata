import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, test } from 'vitest'
import { db } from '../../mocks/db'
import { emitSse } from '../../test/fakeEventSource'
import { t } from '../../test/t'
import { renderApp, signInAsAdmin } from '../../test/render'
import type { ModelInfo } from '../../api/types'

const stepHeading = (id: string) => screen.findByRole('heading', { level: 2, name: t(`setup.steps.${id}`) })
const rowOf = (name: string) => screen.getByText(name).closest('li') as HTMLElement

async function download(user: ReturnType<typeof userEvent.setup>, model: string, engineId: string, modelId: string) {
  const row = rowOf(model)
  await user.click(within(row).getByRole('checkbox'))
  const button = within(row).getByRole('button', { name: t('setup.models.download') })
  await waitFor(() => {
    expect(button).toBeEnabled()
  })
  await user.click(button)

  // The brain now says "downloading": a progress bar appears and listens to the stream.
  const url = `/api/models/${engineId}/${modelId}/events`
  const bar = await within(rowOf(model)).findByRole('progressbar')
  expect(bar).toBeInTheDocument()
  const m = db.models.find((x) => x.modelId === modelId) as ModelInfo
  emitSse(url, { ...m, state: 'Downloading', downloadedBytes: m.bytes / 2 })
  await waitFor(() => {
    expect(within(rowOf(model)).getByRole('progressbar')).toHaveAttribute('aria-valuenow', String(Math.round(m.bytes / 2)))
  })

  m.state = 'Ready'
  m.downloadedBytes = m.bytes
  emitSse(url, { ...m })
  await within(rowOf(model)).findByText(t('models.state.Ready'))
}

describe('setup wizard', () => {
  test('fresh install: from the admin account to a green end-to-end test', async () => {
    const user = userEvent.setup()
    renderApp('/')

    // 1. the console sends a blank server to /setup
    await stepHeading('admin')
    await user.type(screen.getByLabelText(t('auth.userName')), 'ada')
    await user.type(screen.getByLabelText(t('auth.password'), { exact: true }), 'correct horse battery')
    await user.type(screen.getByLabelText(t('setup.admin.confirm')), 'correct horse battery')
    await user.click(screen.getByRole('button', { name: t('setup.admin.submit') }))

    // 2. host detection with its diagnostics
    await stepHeading('host')
    expect(await screen.findByText(t('setup.host.diag.gpu.ok.title', { count: 2 }))).toBeInTheDocument()
    expect(screen.getByText('Ubuntu 24.04 (WSL2)')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('setup.next') }))

    // 3. modules, with what each asks of the host
    await stepHeading('modules')
    const llm = await screen.findByRole('checkbox', { name: new RegExp(`^${t('modules.llm.name')}`) })
    expect(screen.getByText('inkling')).toBeInTheDocument()
    await user.click(llm)
    await user.click(screen.getByRole('checkbox', { name: new RegExp(`^${t('modules.audio.name')}`) }))
    await user.click(screen.getByRole('button', { name: t('setup.next') }))
    await waitFor(() => {
      expect(db.modules.filter((m) => m.enabled).map((m) => m.id)).toEqual(['llm', 'audio'])
    })

    // 4. licences then download with SSE progress
    await stepHeading('models')
    await screen.findByText('inkling / inkling-2-mini')
    const next = screen.getByRole('button', { name: t('setup.next') })
    await download(user, 'inkling / inkling-2-mini', 'inkling', 'inkling-2-mini')
    await download(user, 'voice / kokoro-82m', 'voice', 'kokoro-82m')
    expect(db.models.every((m) => m.licenseAccepted)).toBe(true)
    await user.click(next)

    // 5. end-to-end test of each module
    await stepHeading('test')
    await user.click(screen.getByRole('button', { name: t('setup.test.runAll') }))
    await screen.findByText(t('setup.test.allOkTitle'))
    expect(screen.getAllByText(t('setup.test.ok'))).toHaveLength(2)
    await user.click(screen.getByRole('button', { name: t('setup.finish') }))

    expect(await screen.findByRole('heading', { level: 1, name: t('dashboard.title') })).toBeInTheDocument()
    expect(localStorage.getItem('sia.setup.done')).toBe('1')
  })

  test('a failing module test shows a cross and guidance', async () => {
    signInAsAdmin()
    db.modules.forEach((m) => (m.enabled = true))
    db.failingSelftests.add('audio')
    localStorage.setItem('sia.setup.step', '4')
    const user = userEvent.setup()
    renderApp('/setup')

    await stepHeading('test')
    await user.click(await screen.findByRole('button', { name: t('setup.test.runAll') }))
    await screen.findByText(t('setup.test.fail'))
    expect(screen.getByText(t('setup.test.ok'))).toBeInTheDocument()
    expect(screen.getByText(t('setup.test.someFail'))).toBeInTheDocument()
  })

  test('resumes where it was left and goes back', async () => {
    signInAsAdmin()
    localStorage.setItem('sia.setup.step', '2')
    const user = userEvent.setup()
    renderApp('/setup')

    await stepHeading('modules')
    await user.click(await screen.findByRole('button', { name: t('setup.back') }))
    await stepHeading('host')
    expect(localStorage.getItem('sia.setup.step')).toBe('1')
  })

  test('warns when the host is too small for a module', async () => {
    signInAsAdmin()
    db.host.gpus = db.host.gpus.slice(0, 1).map((g) => ({ ...g, vramTotalMib: 8192 }))
    localStorage.setItem('sia.setup.step', '2')
    renderApp('/setup')

    await stepHeading('modules')
    expect(await screen.findAllByText(t('modules.fit_none'))).not.toHaveLength(0)
  })

  test('anonymous visitors cannot reach the wizard once an admin exists', async () => {
    db.accounts.push({ id: 'a1', userName: 'ada', password: 'x', role: 'Admin', createdAt: new Date().toISOString() })
    const { router } = renderApp('/setup')
    await waitFor(() => {
      expect(router.state.location.pathname).toBe('/login')
    })
  })
})
