import { act, fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeAll, beforeEach, describe, expect, test, vi } from 'vitest'
import { db } from '../../mocks/db'
import { emitSse, FakeEventSource } from '../../test/fakeEventSource'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { abcFacts, parseAbc } from './abc'
import { analyze, estimateSeconds, initialDraft, lyricsText, parseLyrics, section, songSeconds, toggleTag } from './lyrics'
import { seedPlaylist } from './mocks'
import { undoDelay } from './songs-api'
import { finishSongTask, seedSong, seedSongModels, songsMock } from './songs-mocks'

// The page re-renders whole at each keystroke and the machine may be busy: be patient.
vi.setConfig({ testTimeout: 30_000 })

beforeAll(() => {
  // jsdom plays no audio.
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockImplementation(() => Promise.resolve())
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined)
})

beforeEach(() => {
  undoDelay.ms = 9000
  seedSongModels({ accepted: true })
})

const taskUrl = (id: string) => `/api/tasks/${id}/events`

/** Push a task update through the (fake) SSE stream, like the brain does. */
async function pushTask(id: string, patch: Partial<(typeof db.tasks)[number]>) {
  await waitFor(() => {
    expect(FakeEventSource.openUrls()).toContain(taskUrl(id))
  })
  const task = db.tasks.find((x) => x.id === id)
  if (!task) throw new Error('no task')
  Object.assign(task, patch)
  act(() => {
    emitSse(taskUrl(id), task)
  })
}

async function finish(id: string) {
  await waitFor(() => {
    expect(FakeEventSource.openUrls()).toContain(taskUrl(id))
  })
  const task = finishSongTask(id)
  act(() => {
    emitSse(taskUrl(id), task)
  })
}

const name = (type: string) => t(`music.song.sections.${type}.name`)
const textOf = (type: string) => screen.getByLabelText(t('music.song.textAria', { label: name(type) }))
const raw = () => screen.getByLabelText(t('music.song.rawAria')).textContent

async function fillSong() {
  fireEvent.change(await screen.findByLabelText(t('music.song.textAria', { label: name('Verse') })), { target: { value: 'Neon rain on the avenue' } })
  fireEvent.change(textOf('Chorus'), { target: { value: 'Hold on, we are made of light' } })
}
const generate = async (user: ReturnType<typeof userEvent.setup>) => {
  await user.click(screen.getAllByRole('button', { name: t('music.song.go') })[0] as HTMLElement)
}

describe('the checks of the lyrics, like the form shows them', () => {
  const base = { ...initialDraft(), sections: [section('Verse', 'Neon rain'), section('Chorus', 'Hold on')] }

  test('tags come out in the exact case of YuE2, and a text without tag starts a verse', () => {
    const r = parseLyrics('[verse]\nFirst\n\n[Pre-chorus 2]\nUp\n[refrain]\nOh\n[nope]\nx\nloose')
    expect(r.sections.map((s) => s.t)).toEqual(['Verse', 'Pre-Chorus', 'Chorus', 'Verse'])
    expect(r.unknown).toEqual(['nope'])
    expect(lyricsText(r.sections)).toBe('[Verse]\nFirst\n\n[Pre-Chorus]\nUp\n\n[Chorus]\nOh\n\n[Verse]\nx\nloose')
    expect(parseLyrics('no tag here').sections.map((s) => s.t)).toEqual(['Verse'])
  })

  test('an empty sung section, a long line, accents, a missing chorus are found', () => {
    expect(analyze(base).flags).toEqual([])
    const long = 'x'.repeat(81)
    const a = analyze({ ...base, sections: [section('Verse', ''), section('Verse', `${long}\nok`)] })
    expect(a.flags.map((f) => f.id)).toEqual(['noChorus'])
    expect(Object.values(a.perSection).map((w) => w.map((x) => x.id))).toEqual([['empty'], ['longLines']])
    expect(analyze({ ...base, sections: [section('Verse', 'café déjà')] }).flags.map((f) => f.id)).toContain('accents')
    expect(analyze({ ...base, style: 'pop festif énergique' }).styleFlags.map((f) => f.id)).toEqual(['styleEnglish'])
  })

  test('an instrumental section may stay empty and counts for its own length', () => {
    const intro = [section('Intro'), section('Verse', 'a\nb')]
    expect(analyze({ ...base, sections: intro }).perSection[intro[0]?.id ?? '']).toEqual([])
    expect(songSeconds(intro)).toBeCloseTo(10 + 10.4)
  })

  test('what stops Generate: style, lyrics, a score that needs planning', () => {
    expect(analyze({ ...base, style: ' ' }).blockers).toEqual(['noStyle'])
    expect(analyze({ ...base, sections: [] }).blockers).toEqual(['noSection'])
    expect(analyze({ ...base, sections: [section('Verse')] }).blockers).toEqual(['noLyrics'])
    expect(analyze({ ...base, abcOn: true, abc: '' }).blockers).toEqual(['noAbc'])
    expect(analyze({ ...base, abcOn: true, abc: 'X:1', cot: 'off' }).blockers).toEqual(['abcNeedsCot'])
    expect(analyze({ ...base, sections: [section('Verse', 'x'.repeat(10_001))] }).blockers).toContain('tooLong')
  })

  test('style tags toggle, the estimate grows with steps and shrinks without planning', () => {
    expect(toggleTag('pop, rock', 'Rock')).toBe('pop')
    expect(toggleTag('pop', 'synth')).toBe('pop, synth')
    const o = { steps: 30, cot: 'melody', cfg: 1.01, abcOn: false } as const
    expect(estimateSeconds(60, { ...o, steps: 60 })).toBeGreaterThan(estimateSeconds(60, o))
    expect(estimateSeconds(60, { ...o, cot: 'off' })).toBeLessThan(estimateSeconds(60, o))
  })

  test('the score is read: header facts, bars and repeats', () => {
    const abc = 'X:1\nT:t\nM:3/4\nL:1/8\nQ:1/4=76\nK:G\n|:"G"B2 d2 g2|"Em"e4 d2:|'
    expect(parseAbc(abc).bars).toHaveLength(2)
    expect(abcFacts(abc)).toMatchObject({ meter: '3/4', tempo: '76', key: { note: 'G', acc: '', minor: false }, bars: 2, problems: [] })
    expect(abcFacts('X:1\nM:4/4')?.problems).toEqual(['noKey'])
    expect(abcFacts('  ')).toBeNull()
  })
})

describe('Musique > Créer', () => {
  test('the licence of the model is accepted once, through the model store, before the form shows', async () => {
    seedSongModels({ accepted: false })
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/music/create')

    expect(await screen.findByRole('heading', { name: t('music.song.gate.title') })).toBeInTheDocument()
    expect(screen.getAllByText(t('music.song.licence')).length).toBeGreaterThan(0)
    expect(screen.getByRole('link', { name: new RegExp(t('music.song.gate.read')) })).toHaveAttribute('href', 'https://creativecommons.org/licenses/by-nc/4.0/')
    expect(screen.queryByRole('form', { name: t('music.song.formAria') })).not.toBeInTheDocument()
    const go = screen.getByRole('button', { name: t('music.song.gate.go') })
    expect(go).toBeDisabled()

    await user.click(screen.getByRole('checkbox'))
    await user.click(go)

    expect(await screen.findByRole('form', { name: t('music.song.formAria') })).toBeInTheDocument()
    expect(db.models.filter((m) => m.engineId === 'music-yue2').every((m) => m.licenseAccepted)).toBe(true)
  })

  test('without the weights the form shows but Generate waits', async () => {
    seedSongModels({ accepted: true, state: 'None' })
    signInAsAdmin()
    renderApp('/music/create')
    await fillSong()
    expect(await screen.findByText(t('studio.gate.weightsTitle'))).toBeInTheDocument()
    for (const b of screen.getAllByRole('button', { name: t('music.song.go') })) expect(b).toBeDisabled()
  })

  test('sections are reordered with the buttons and with the arrows of the grip, the text sent follows', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/music/create')
    await fillSong()
    expect(raw()).toBe('[Verse]\nNeon rain on the avenue\n\n[Chorus]\nHold on, we are made of light')

    await user.click(screen.getByRole('button', { name: t('music.song.up', { label: name('Chorus') }) }))
    expect(raw()).toBe('[Chorus]\nHold on, we are made of light\n\n[Verse]\nNeon rain on the avenue')

    const grip = screen.getByRole('button', { name: new RegExp(`^${t('music.song.gripAria', { label: name('Chorus'), pos: 1, total: 2 }).slice(0, 25)}`) })
    grip.focus()
    await user.keyboard('{ArrowDown}')
    expect(raw()).toBe('[Verse]\nNeon rain on the avenue\n\n[Chorus]\nHold on, we are made of light')
    // The grip that moved keeps the focus, so the arrows can go on.
    expect(document.activeElement?.id).toMatch(/^grip-/)
    expect(document.activeElement).toHaveAccessibleName(new RegExp(`${name('Chorus')} \\(`))

    // Adding, changing the type (the tag is written for you) and deleting with an undo.
    await user.click(screen.getByRole('button', { name: t('music.song.addAria', { name: name('Bridge'), tag: 'Bridge' }) }))
    expect(raw()).toMatch(/\[Chorus\]\nHold on, we are made of light\n\n\[Bridge\]$/)
    await user.selectOptions(screen.getByLabelText(t('music.song.typeAria', { n: 3 })), 'Outro')
    expect(raw()).toMatch(/\[Outro\]$/)
    await user.click(screen.getByRole('button', { name: t('music.song.delSection', { label: name('Outro') }) }))
    expect(raw()).not.toContain('[Outro]')
    await user.click(screen.getByRole('button', { name: t('music.undo') }))
    expect(raw()).toContain('[Outro]')
  })

  test('warnings come while typing, with one-click fixes; tagged text can be pasted', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/music/create')
    const verse = await screen.findByLabelText(t('music.song.textAria', { label: name('Verse') }))

    fireEvent.change(verse, { target: { value: 'Café déjà vu' } })
    expect(await screen.findByText(t('music.song.flags.accents.title'))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.song.fix.stripAccents') }))
    expect(verse).toHaveValue('Cafe deja vu')
    expect(screen.queryByText(t('music.song.flags.accents.title'))).not.toBeInTheDocument()

    fireEvent.change(verse, { target: { value: 'x'.repeat(85) } })
    expect(screen.getByText(t('music.song.secWarn.longLines', { count: 1 }))).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: t('music.song.delSection', { label: name('Chorus') }) }))
    expect(screen.getByText(t('music.song.flags.noChorus.title'))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.song.fix.addChorus') }))
    expect(screen.queryByText(t('music.song.flags.noChorus.title'))).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: t('music.song.paste') }))
    fireEvent.change(screen.getByLabelText(t('music.song.pasteLabel')), { target: { value: '[verse]\nHello\n[refrain]\nWorld' } })
    expect(screen.getByText(new RegExp(t('music.song.pasteFound', { count: 2 })))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.song.pasteGo') }))
    expect(raw()).toBe('[Verse]\nHello\n\n[Chorus]\nWorld')
  })

  test('the score: switch, editor and simplified staff, then the score alone comes back into the box', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/music/create')
    await fillSong()
    expect(await screen.findByText(t('music.song.abc.offHint'))).toBeInTheDocument()

    await user.click(screen.getByRole('switch'))
    expect(screen.getByLabelText(t('music.song.abc.label'))).toHaveValue('')
    // Without a score the Generate button waits for one.
    await waitFor(() => {
      for (const b of screen.getAllByRole('button', { name: t('music.song.go') })) expect(b).toBeDisabled()
    })

    await user.click(screen.getByRole('button', { name: t('music.song.abc.scoreOnly') }))
    await waitFor(() => {
      expect(songsMock().calls.at(-1)?.route).toBe('score')
    })
    expect(songsMock().calls.at(-1)?.body).toMatchObject({ style: initialDraft().style, chainOfThought: 'melody', lyrics: '[Verse]\nNeon rain on the avenue\n\n[Chorus]\nHold on, we are made of light' })
    expect(songsMock().songs).toHaveLength(0)
    const taskId = [...songsMock().scores.keys()][0] ?? ''
    expect(await screen.findByText(t('music.song.run.titleScore'))).toBeInTheDocument()

    await finish(taskId)
    const box = await screen.findByLabelText(t('music.song.abc.label'))
    await waitFor(() => {
      expect((box as HTMLTextAreaElement).value).toContain('K:Am')
    })
    expect(screen.getByText(t('music.song.abc.noteGenerated'))).toBeInTheDocument()
    expect(screen.getByRole('img', { name: t('music.song.abc.staffLabel', { notes: 11, bars: 3 }) })).toBeInTheDocument()
    expect(screen.getByText(t('music.song.abc.bars', { count: 3 }))).toBeInTheDocument()

    // The score is sent with the song; planning off cannot follow a score.
    await user.click(screen.getByRole('radio', { name: new RegExp(t('music.song.preset.draft.name')) }))
    expect(screen.getAllByText(t('music.song.block.abcNeedsCot')).length).toBeGreaterThan(0)
    await user.click(screen.getByRole('radio', { name: new RegExp(t('music.song.preset.quality.name')) }))
    await generate(user)
    await waitFor(() => {
      expect(songsMock().calls.at(-1)?.route).toBe('song')
    })
    expect(songsMock().calls.at(-1)?.body).toMatchObject({ chainOfThought: 'full', steps: 60, cfg: 1, abcScore: expect.stringContaining('K:Am') })
  })

  test('a song is generated: the four phases follow the task, then the result plays and the library holds it', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/music/create')
    await fillSong()
    await generate(user)

    await waitFor(() => {
      expect(songsMock().songs).toHaveLength(1)
    })
    const song = songsMock().songs[0]
    if (!song) throw new Error('no song')
    expect(songsMock().calls[0]?.body).toMatchObject({
      model: 'yue2-3b',
      lyrics: '[Verse]\nNeon rain on the avenue\n\n[Chorus]\nHold on, we are made of light',
      chainOfThought: 'melody',
      steps: 30,
      cfg: 1.01,
      seed: 42,
    })
    expect(songsMock().calls[0]?.body).not.toHaveProperty('abcScore')

    const phases = await screen.findByRole('list', { name: t('music.song.run.steps') })
    const current = () => within(phases).getAllByRole('listitem').findIndex((li) => li.getAttribute('aria-current') === 'step')
    expect(within(phases).getAllByRole('listitem').map((li) => li.textContent)).toEqual([
      `1. ${t('music.song.run.stage.abc')}`,
      `2. ${t('music.song.run.stage.tokens')}`,
      `3. ${t('music.song.run.stage.synthesis')}`,
      `4. ${t('music.song.run.stage.decode')}`,
    ])
    expect(current()).toBe(0)

    await pushTask(song.taskId, { stage: 'tokens', progressDone: 35 })
    await waitFor(() => {
      expect(current()).toBe(1)
    })
    expect(screen.getByText(t('music.song.run.detail.tokens'))).toBeInTheDocument()
    expect(screen.getByRole('progressbar', { name: t('music.song.run.progress') })).toHaveAttribute('aria-valuenow', '35')
    // The pill of the header says something runs.
    expect(screen.getByRole('link', { name: t('music.activity.song') })).toBeInTheDocument()
    // While it runs, the button waits.
    for (const b of screen.getAllByRole('button', { name: t('music.song.go') })) expect(b).toBeDisabled()

    await pushTask(song.taskId, { stage: 'synthesis', progressDone: 80 })
    await waitFor(() => {
      expect(current()).toBe(2)
    })
    await pushTask(song.taskId, { stage: 'decode', progressDone: 94 })
    await waitFor(() => {
      expect(current()).toBe(3)
    })

    await finish(song.taskId)
    const result = await screen.findByRole('region', { name: 'Hold on, we are made of light' })
    expect(within(result).getByText(t('music.song.result.saved'))).toBeInTheDocument()
    expect(within(result).getByRole('button', { name: new RegExp(t('music.player.play', { label: 'Hold on, we are made of light' })) })).toBeInTheDocument()
    expect(within(result).getByRole('link', { name: t('music.song.act.download') })).toHaveAttribute('download', 'Hold on, we are made of light.wav')
    // The library lists it too.
    expect(await screen.findByText(t('music.song.lib.title'))).toBeInTheDocument()
    expect(screen.getAllByText('Hold on, we are made of light').length).toBeGreaterThan(1)
  })

  test('a failure is explained, with the way out, and Retry runs it again', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    renderApp('/music/create')
    await fillSong()
    await generate(user)
    await waitFor(() => {
      expect(songsMock().songs).toHaveLength(1)
    })
    const first = songsMock().songs[0]
    await pushTask(first?.taskId ?? '', { state: 'Failed', error: 'torch.OutOfMemoryError: CUDA out of memory', endedAt: new Date().toISOString() })

    expect(await screen.findByText(t('music.song.run.fail.memory.title'))).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('music.song.run.retryDraft') })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.song.run.retry') }))
    await waitFor(() => {
      expect(songsMock().songs).toHaveLength(2)
    })
  })

  test('a finished song can be varied (same score, new seed) and put in a playlist, with an undo', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    const playlist = seedPlaylist('Retro mix', [])
    const done = seedSong({ lyrics: '[Verse]\nOne line\n\n[Chorus]\nSing it again', style: 'pop, synth', seed: 7 })
    renderApp('/music/create')

    const row = (await screen.findByText('Sing it again')).closest('li') as HTMLElement
    await user.click(within(row).getByRole('button', { name: t('music.song.act.vary') }))
    await waitFor(() => {
      expect(songsMock().songs).toHaveLength(2)
    })
    const varied = songsMock().songs[1]
    expect(songsMock().calls.at(-1)?.route).toBe('vary')
    expect(varied).toMatchObject({ parentSongId: done.id, lyrics: done.lyrics, abcScore: done.abcScore })
    expect(varied?.seed).not.toBe(7)
    expect(await screen.findByText(t('music.song.run.titleSong'))).toBeInTheDocument()
    await finish(varied?.taskId ?? '')

    const result = await screen.findByRole('region', { name: 'Sing it again' })
    await user.click(within(result).getByRole('button', { name: t('music.song.act.playlist') }))
    await user.click(await screen.findByRole('button', { name: new RegExp('Retro mix') }))

    await waitFor(() => {
      expect(playlist.tracks).toHaveLength(1)
    })
    expect(songsMock().calls.at(-1)).toMatchObject({ route: 'from-song', body: { songId: varied?.id, title: 'Sing it again' } })
    expect(playlist.tracks[0]).toMatchObject({ title: 'Sing it again', takes: [varied?.mediaId], notes: 'pop, synth' })
    expect(await screen.findByText(t('music.song.pl.added', { title: 'Sing it again', name: 'Retro mix' }))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.undo') }))
    await waitFor(() => {
      expect(playlist.tracks).toHaveLength(0)
    })
  })

  test('what the engine noticed in the lyrics is shown with the result', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    seedSong({ lyrics: '[Bridge]\nOnly a bridge line', style: 'pop' })
    renderApp('/music/create')

    const row = (await screen.findByText('Only a bridge line')).closest('li') as HTMLElement
    await user.click(within(row).getByRole('button', { name: t('music.song.act.vary') }))
    await waitFor(() => {
      expect(songsMock().songs).toHaveLength(2)
    })
    await finish(songsMock().songs[1]?.taskId ?? '')
    const result = await screen.findByRole('region', { name: 'Only a bridge line' })
    expect(within(result).getByText(t('music.song.result.warnings'))).toBeInTheDocument()
    expect(within(result).getByText(/no \[Verse\] nor \[Chorus\]/)).toBeInTheDocument()
  })

  test('Reuse puts the settings of a song back in the form, and ?song= does too', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    const a = seedSong({ lyrics: '[Verse]\nOne line\n\n[Chorus]\nSing it again', style: 'folk, chill', seed: 11, steps: 60, chainOfThought: 'full' })
    const { router } = renderApp(`/music/create?song=${a.id}`)

    const style = await screen.findByLabelText(t('music.song.style.label'))
    await waitFor(() => {
      expect(style).toHaveValue('folk, chill')
    })
    expect(textOf('Chorus')).toHaveValue('Sing it again')
    expect(router.state.location.search).toBe('')

    fireEvent.change(style, { target: { value: 'metal' } })
    const row = document.getElementById(`song-${a.id}`) as HTMLElement
    await user.click(within(row).getByRole('button', { name: t('music.song.act.reuse') }))
    expect(style).toHaveValue('folk, chill')
  })

  test('the library searches, filters, and deletes with an undo before the brain is called', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    seedSong({ lyrics: '[Verse]\nA\n\n[Chorus]\nFirst chorus', style: 'rock' })
    seedSong({ lyrics: '[Verse]\nB\n\n[Chorus]\nSecond chorus', style: 'jazz, piano' })
    renderApp('/music/create')

    expect(await screen.findByText('First chorus')).toBeInTheDocument()
    await user.type(screen.getByRole('searchbox', { name: t('music.song.lib.search') }), 'piano')
    expect(screen.queryByText('First chorus')).not.toBeInTheDocument()
    expect(screen.getByText('Second chorus')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: new RegExp(t('music.song.lib.filters.failed')) }))
    expect(await screen.findByText(t('music.song.lib.noResult'))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.list.showAll') }))
    expect(screen.getByText('First chorus')).toBeInTheDocument()

    // Undo: the row comes back and the brain was never called.
    await user.click(screen.getByRole('button', { name: t('music.song.act.deleteOf', { title: 'First chorus' }) }))
    expect(screen.queryByText('First chorus')).not.toBeInTheDocument()
    expect(screen.getByText(t('music.song.del.done', { title: 'First chorus' }))).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.undo') }))
    expect(screen.getByText('First chorus')).toBeInTheDocument()
    expect(songsMock().songs).toHaveLength(2)

    // Without undo, the song is deleted once the delay has passed.
    undoDelay.ms = 20
    await user.click(screen.getByRole('button', { name: t('music.song.act.deleteOf', { title: 'First chorus' }) }))
    await waitFor(() => {
      expect(songsMock().songs).toHaveLength(1)
    })
    expect(screen.queryByText('First chorus')).not.toBeInTheDocument()
    expect(screen.getByText('Second chorus')).toBeInTheDocument()
  })

  test('the tab of Musique is open and the lyrics-wide counters follow the text', async () => {
    signInAsAdmin()
    renderApp('/music/create')
    expect(await screen.findByRole('link', { name: new RegExp(t('music.spaces.create.title')) })).toHaveAttribute('aria-current', 'page')
    expect(screen.getByRole('link', { name: t('music.spaces.listen.title') })).toHaveAttribute('href', '/music/listen')
    expect(screen.getByText((c) => c.startsWith('2 sections · '))).toBeInTheDocument()
  })
})
