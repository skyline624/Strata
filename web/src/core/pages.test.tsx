import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, test } from 'vitest'
import { db } from '../mocks/db'
import { emitSse, FakeEventSource } from '../test/fakeEventSource'
import { t } from '../test/t'
import { renderApp, signInAsAdmin } from '../test/render'
import type { EngineInstanceInfo, SchedulerSnapshot, TaskInfo } from '../api/types'

const h1 = (name: string) => screen.findByRole('heading', { level: 1, name })

describe('login', () => {
  test('signs in and lands on the dashboard; wrong password is explained', async () => {
    db.accounts.push({ id: 'a1', userName: 'ada', password: 'correct horse battery', role: 'Admin', createdAt: new Date().toISOString() })
    const user = userEvent.setup()
    renderApp('/')

    await h1(t('auth.loginTitle'))
    await user.type(screen.getByLabelText(t('auth.userName')), 'ada')
    await user.type(screen.getByLabelText(t('auth.password')), 'wrong')
    await user.click(screen.getByRole('button', { name: t('auth.login') }))
    expect(await screen.findByRole('alert')).toHaveTextContent(t('auth.badCredentials'))

    await user.clear(screen.getByLabelText(t('auth.password')))
    await user.type(screen.getByLabelText(t('auth.password')), 'correct horse battery')
    await user.click(screen.getByRole('button', { name: t('auth.login') }))
    await h1(t('dashboard.title'))
  })

  test('logout returns to the login page', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    const { router } = renderApp('/')
    await h1(t('dashboard.title'))
    await user.click(screen.getByRole('button', { name: t('auth.logout') }))
    await waitFor(() => {
      expect(router.state.location.pathname).toBe('/login')
    })
  })
})

describe('dashboard', () => {
  test('shows cards, engines, queue and the active profile', async () => {
    signInAsAdmin()
    renderApp('/')
    await h1(t('dashboard.title'))

    expect(await screen.findAllByText('NVIDIA GeForce RTX 3090')).toHaveLength(2)
    const vram = screen.getAllByRole('progressbar', { name: t('dashboard.vramOf', { name: 'NVIDIA GeForce RTX 3090' }) })
    expect(vram[0]).toHaveAttribute('aria-valuenow', '21200')
    expect(screen.getByText('67 °C')).toBeInTheDocument()
    // card 0 is held by the inkling engine, card 1 is free
    const engines = await screen.findByRole('region', { name: t('dashboard.engines') })
    expect(within(engines).getByText('inkling')).toBeInTheDocument()
    expect(screen.getByText(t('dashboard.free'))).toBeInTheDocument()
    expect(await screen.findByText(t('dashboard.priority.Batch'), { exact: false })).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'normal' })).toBeChecked()
  })

  test('the queue follows the scheduler stream in real time', async () => {
    signInAsAdmin()
    renderApp('/')
    await screen.findAllByText('NVIDIA GeForce RTX 3090')
    await waitFor(() => {
      expect(FakeEventSource.openUrls()).toContain('/api/scheduler/events')
    })
    expect(await screen.findByText(t('dashboard.live_open'))).toBeInTheDocument()

    const snapshot: SchedulerSnapshot = { ...db.scheduler, queue: [] }
    emitSse('/api/scheduler/events', snapshot)
    expect(await screen.findByText(t('dashboard.queueEmpty'))).toBeInTheDocument()
  })

  test('switching profile calls the brain and confirms', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/')
    await user.click(await screen.findByRole('radio', { name: 'jeu' }))
    expect(await screen.findByText(t('dashboard.profileActivated', { name: 'jeu' }))).toBeInTheDocument()
    await waitFor(() => {
      expect(screen.getByRole('radio', { name: 'jeu' })).toBeChecked()
    })
  })

  test('an admin unloads an idle engine after confirming', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/')
    await user.click(await screen.findByRole('button', { name: t('dashboard.unloadAria', { engine: 'inkling' }) }))
    const dialog = await screen.findByRole('dialog')
    expect(db.scheduler.instances[0]?.state).toBe('Ready') // nothing sent before the confirmation
    await user.click(within(dialog).getByRole('button', { name: t('dashboard.unload') }))

    expect(await screen.findByText(t('dashboard.unloadRequested', { engine: 'inkling' }))).toBeInTheDocument()
    expect(db.scheduler.instances[0]).toMatchObject({ state: 'Stopping', stopReason: 'Manual' })
  })

  test('an engine in use cannot be unloaded: no button, and a refusal is shown if the snapshot was stale', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/')
    const unload = t('dashboard.unloadAria', { engine: 'inkling' })
    await user.click(await screen.findByRole('button', { name: unload }))
    db.scheduler.instances[0] = { ...(db.scheduler.instances[0] as EngineInstanceInfo), activeLeases: 1 } // a request arrived since
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: t('dashboard.unload') }))
    expect(await screen.findByRole('alert')).toHaveTextContent('The engine is in use.')
    await user.click(screen.getByRole('button', { name: t('common.cancel') }))

    await waitFor(() => {
      expect(FakeEventSource.openUrls()).toContain('/api/scheduler/events')
    })
    const busy: EngineInstanceInfo = { ...db.scheduler.instances[0], state: 'Busy' }
    emitSse('/api/scheduler/events', { ...db.scheduler, instances: [busy] })
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: unload })).not.toBeInTheDocument()
    })
  })

  test('shows why an engine is stopping', async () => {
    signInAsAdmin()
    renderApp('/')
    await waitFor(() => {
      expect(FakeEventSource.openUrls()).toContain('/api/scheduler/events')
    })
    const stopping: EngineInstanceInfo = { ...(db.scheduler.instances[0] as EngineInstanceInfo), state: 'Stopping', stopReason: 'Idle' }
    emitSse('/api/scheduler/events', { ...db.scheduler, instances: [stopping] })

    expect(await screen.findByText(`(${t('dashboard.stopReason.Idle')})`)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('dashboard.unloadAria', { engine: 'inkling' }) })).not.toBeInTheDocument()
  })

  test('a plain user sees the engines but cannot unload them', async () => {
    db.accounts.push({ id: 'u1', userName: 'bob', password: 'x', role: 'User', createdAt: new Date().toISOString() })
    db.session = { id: 'u1', userName: 'bob', role: 'User', createdAt: new Date().toISOString() }
    renderApp('/')
    expect(await within(await screen.findByRole('region', { name: t('dashboard.engines') })).findByText('inkling')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('dashboard.unloadAria', { engine: 'inkling' }) })).not.toBeInTheDocument()
  })

  test('points back to an unfinished setup', async () => {
    signInAsAdmin()
    localStorage.setItem('sia.setup.step', '3')
    renderApp('/')
    expect(await screen.findByRole('link', { name: t('dashboard.setupResume') })).toHaveAttribute('href', '/setup')
  })
})

describe('tasks', () => {
  test('lists tasks and opens one with live progress', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/tasks')
    await h1(t('tasks.title'))
    await user.click(await screen.findByRole('link', { name: 'model-download' }))

    expect(await h1('model-download')).toBeInTheDocument()
    const bar = await screen.findByRole('progressbar', { name: t('tasks.progressOf', { kind: 'model-download' }) })
    expect(bar).toHaveAttribute('aria-valuenow', '42')
    await waitFor(() => {
      expect(FakeEventSource.openUrls()).toContain('/api/tasks/t1/events')
    })

    const done: TaskInfo = { ...(db.tasks[0] as TaskInfo), progressDone: 100, state: 'Succeeded' }
    emitSse('/api/tasks/t1/events', done)
    await waitFor(() => {
      expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '100')
    })
    expect(screen.queryByRole('button', { name: t('tasks.cancel') })).not.toBeInTheDocument()
  })

  test('unknown task gets a clear message', async () => {
    signInAsAdmin()
    renderApp('/tasks/nope')
    expect(await screen.findByText(t('tasks.notFound'))).toBeInTheDocument()
  })
})

describe('administration', () => {
  test('accounts', async () => {
    signInAsAdmin()
    renderApp('/admin')
    await h1(t('admin.title'))
    expect(await screen.findByRole('rowheader', { name: /^ada/ })).toBeInTheDocument()
  })

  test('profiles: list, create, activate', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/admin/profiles')
    expect(await screen.findByText(t('profiles.anyEngine'))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('profiles.new') }))
    const dialog = await screen.findByRole('dialog')
    await user.type(within(dialog).getByLabelText(t('profiles.name')), 'nuit')
    await user.click(within(dialog).getByRole('button', { name: t('profiles.create') }))
    await user.click(await screen.findByRole('button', { name: t('profiles.activateAria', { name: 'nuit' }) }))
    await waitFor(() => {
      expect(db.profiles.find((p) => p.name === 'nuit')?.active).toBe(true)
    })
  })

  test('profiles: the idle timeout is shown in minutes and saved in seconds, 0 meaning never', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/admin/profiles')
    const field = await screen.findByLabelText(t('profiles.idleMinutes'))
    await waitFor(() => {
      expect(field).toHaveValue(15)
    })
    const card = screen.getByRole('region', { name: t('profiles.idleTitle') })
    const save = within(card).getByRole('button', { name: t('common.save') })
    expect(save).toBeDisabled()

    await user.clear(field)
    await user.type(field, '30')
    await user.click(save)
    await waitFor(() => {
      expect(db.schedulerSettings.idleTimeoutSeconds).toBe(1800)
    })

    await user.clear(field)
    await user.type(field, '0')
    await user.click(within(card).getByRole('button', { name: t('common.save') }))
    await waitFor(() => {
      expect(db.schedulerSettings.idleTimeoutSeconds).toBe(0)
    })
  })

  test('modules: toggle and save', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/admin/modules')
    const llm = await screen.findByRole('checkbox', { name: new RegExp(`^${t('modules.llm.name')}`) })
    const save = screen.getByRole('button', { name: t('common.save') })
    expect(save).toBeDisabled()
    await user.click(llm)
    await user.click(save)
    await waitFor(() => {
      expect(db.modules.find((m) => m.id === 'llm')?.enabled).toBe(true)
    })
  })

  test('models: state, size and disk space', async () => {
    signInAsAdmin()
    renderApp('/admin/models')
    expect(await screen.findByText('maya / glm-huihui')).toBeInTheDocument()
    expect(screen.getByRole('progressbar', { name: t('modelsAdmin.disk') })).toBeInTheDocument()
    expect(screen.getAllByText(t('models.state.Ready'))).toHaveLength(1)
    expect(screen.getAllByText(t('models.state.None'))).toHaveLength(2)
  })

  test('a plain user is turned away from administration', async () => {
    db.accounts.push({ id: 'u1', userName: 'bob', password: 'x', role: 'User', createdAt: new Date().toISOString() })
    db.session = { id: 'u1', userName: 'bob', role: 'User', createdAt: new Date().toISOString() }
    renderApp('/admin/keys')
    expect(await screen.findByText(t('admin.forbiddenTitle'))).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: t('nav.admin') })).not.toBeInTheDocument()
  })
})

describe('routing', () => {
  test('unknown routes show a way back', async () => {
    signInAsAdmin()
    renderApp('/nowhere')
    expect(await screen.findByText(t('common.notFound'))).toBeInTheDocument()
  })
})
