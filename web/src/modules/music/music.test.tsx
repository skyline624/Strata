import { act, fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeAll, describe, expect, test, vi } from 'vitest'
import { db } from '../../mocks/db'
import { emitSse, FakeEventSource } from '../../test/fakeEventSource'
import { renderApp, signInAsAdmin } from '../../test/render'
import { t } from '../../test/t'
import { installNodeFormData } from '../audio/testFormData'
import { addMedia } from '../media/mocks'
import { chaptersOf, chaptersText, maxFade, parseChapters, starts, timestamp, totalSeconds } from './chapters'
import { musicMock, seedPlaylist } from './mocks'
import { parseName, previewTracks, titleKey } from './names'
import { fullDescription, retitle, thumbnailTexts } from './util'

installNodeFormData()

const pause = vi.fn()

beforeAll(() => {
  // jsdom plays no audio and draws no canvas.
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockImplementation(() => Promise.resolve())
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(pause)
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(() => null)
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

function signInAsUser() {
  const user = { id: 'u1', userName: 'bob', role: 'User' as const, createdAt: new Date().toISOString() }
  db.accounts.push({ ...user, password: 'correct horse battery' })
  db.session = user
}

const ALPHA_BETA = ['Alpha', 'Beta', 'Gamma']

/** An assembled playlist with a background, ready for the Publication step. */
function seedAssembled() {
  const p = seedPlaylist('Retro mix', ALPHA_BETA, { source: 'https://youtu.be/abc\nNEON NIGHTS | 1 Hour Mix' })
  p.assembly.mediaId = addMedia('audio', { originalName: 'Retro mix.mp3', durationSeconds: 560 }).id
  p.assembly.fadeSeconds = 2
  p.chaptersText = '00:00 Alpha\n02:58 Beta\n06:06 Gamma'
  p.publication.backgroundMediaId = addMedia('image', { originalName: 'neon-road.png' }).id
  return p
}

describe('chapters, like the brain', () => {
  test('a track starts when the previous one ends minus the fade, seconds are cut', () => {
    expect(starts([180, 190, 200], 2)).toEqual([0, 178, 366])
    expect(totalSeconds([180, 190, 200], 2)).toBe(566)
    expect(timestamp(178)).toBe('02:58')
    expect(timestamp(3725.4)).toBe('1:02:05')
    // Within 10 ms below a second counts as that second (resampling noise); further below is cut.
    expect(timestamp(59.995)).toBe('01:00')
    expect(timestamp(59.9)).toBe('00:59')
    expect(chaptersText(chaptersOf([{ title: '  A   b ', durationSeconds: 100 }, { title: 'C', durationSeconds: 100 }], 0))).toBe('00:00 A b\n01:40 C')
  })

  test('the fade is at most half of the shortest track, in steps of half a second, and 10 s', () => {
    expect(maxFade([18, 91])).toBe(9)
    expect(maxFade([300, 400])).toBe(10)
    expect(maxFade([7.8, 100])).toBe(3.5)
    expect(maxFade([120])).toBe(10)
  })

  test('chapter lines are read back', () => {
    expect(parseChapters('00:00 Alpha\n1:02:05 Long one\nnot a chapter')).toEqual([
      { seconds: 0, title: 'Alpha' },
      { seconds: 3725, title: 'Long one' },
    ])
  })
})

describe('file names, like the brain', () => {
  test('rank and title, without the (2) of a second download', () => {
    expect(parseName('01 - Night Call.mp3')).toEqual({ rank: 1, title: 'Night Call' })
    expect(parseName('1_Title.wav')).toEqual({ rank: 1, title: 'Title' })
    expect(parseName('03. Alpha (2).mp3')).toEqual({ rank: 3, title: 'Alpha' })
    expect(parseName('Loose song.mp3')).toEqual({ rank: null, title: 'Loose song' })
    expect(titleKey('Été  Brûlant!')).toBe('ete brulant')
  })

  test('equal titles make one track, ranked ones come first', () => {
    const tracks = previewTracks(['Loose.mp3', '02 - Beta.mp3', '01 - Alpha.mp3', '02 - Beta (2).mp3'])
    expect(tracks.map((x) => [x.title, x.files.length])).toEqual([['Alpha', 1], ['Beta', 2], ['Loose', 1]])
  })
})

describe('texts of the publication', () => {
  test('thumbnail texts come from the video title cut at its |', () => {
    const base = { name: 'Retro mix', videoTitle: '', title: '', subtitle: '' }
    expect(thumbnailTexts(base)).toEqual({ title: 'Retro mix', subtitle: '' })
    expect(thumbnailTexts({ ...base, videoTitle: 'Neon | 2 Hour Mix' })).toEqual({ title: 'Neon', subtitle: '2 Hour Mix' })
    expect(thumbnailTexts({ ...base, videoTitle: 'Neon | 2 Hour Mix', title: 'Mine' })).toEqual({ title: 'Mine', subtitle: '' })
  })

  test('the full description carries the chapters once, then the links', () => {
    expect(fullDescription('Hello', '00:00 A', '#tag')).toBe('Hello\n\n\u{1F4FB} Playlist:\n00:00 A\n\n#tag')
    expect(fullDescription('Hello\n00:00 A', '00:00 A', '')).toBe('Hello\n00:00 A')
    expect(retitle('Old\nbody', 'Old', 'New')).toBe('New\nbody')
    expect(retitle('Other\nbody', 'Old', 'New')).toBe('Other\nbody')
  })
})

describe('playlists', () => {
  test('the first visit explains what to do, and a playlist can be created', async () => {
    signInAsAdmin()
    const user = userEvent.setup()
    const { router } = renderApp('/music')

    expect(await screen.findByRole('heading', { name: t('music.empty.title') })).toBeInTheDocument()
    // The two next spaces are announced, not available.
    expect(screen.getAllByText(t('music.soonBadge'))).toHaveLength(2)
    await user.click(screen.getByRole('link', { name: new RegExp(t('music.empty.cta')) }))

    await user.click((await screen.findAllByRole('button', { name: t('music.new.create') }))[0] as HTMLElement)
    expect(await screen.findByText(t('music.new.nameRequired'))).toBeInTheDocument()
    expect(musicMock().playlists).toHaveLength(0)

    await user.type(screen.getByLabelText(t('music.new.name')), 'Retro mix')
    await user.type(screen.getByLabelText(new RegExp(t('music.new.source'))), 'NEON NIGHTS | 1 Hour Mix')
    await user.click(screen.getAllByRole('button', { name: t('music.new.create') })[0] as HTMLElement)

    await waitFor(() => {
      expect(router.state.location.pathname).toMatch(/^\/music\/playlists\/[^/]+$/)
    })
    expect(router.state.location.search).toBe('?step=morceaux')
    expect(await screen.findByRole('heading', { level: 1, name: 'Retro mix' })).toBeInTheDocument()
    expect(musicMock().playlists[0]).toMatchObject({ name: 'Retro mix', source: 'NEON NIGHTS | 1 Hour Mix' })
    expect(await screen.findByText(t('music.tracks.emptyTitle'))).toBeInTheDocument()
  })

  test('the list searches and filters, and deleting asks first', async () => {
    signInAsAdmin()
    seedPlaylist('Neon Highway', ['A', 'B'])
    seedPlaylist('Lofi Rain', ['C'], { retained: 0, source: 'Rainy Day | Lofi' })
    const user = userEvent.setup()
    renderApp('/music/playlists')

    expect(await screen.findByRole('link', { name: 'Neon Highway' })).toBeInTheDocument()
    expect(screen.getByText(t('music.status.ready'))).toBeInTheDocument()
    expect(screen.getByText(t('music.status.pickTakes'))).toBeInTheDocument()

    fireEvent.change(screen.getByRole('searchbox', { name: t('music.list.search') }), { target: { value: 'rainy' } })
    expect(screen.queryByRole('link', { name: 'Neon Highway' })).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Lofi Rain' })).toBeInTheDocument()
    fireEvent.change(screen.getByRole('searchbox', { name: t('music.list.search') }), { target: { value: 'zzz' } })
    await user.click(await screen.findByRole('button', { name: t('music.list.showAll') }))

    await user.click(await screen.findByRole('button', { name: t('music.list.deleteAria', { name: 'Neon Highway' }) }))
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText(t('music.delete.title'))).toBeInTheDocument()
    expect(musicMock().playlists).toHaveLength(2)
    await user.click(within(dialog).getByRole('button', { name: t('music.delete.confirm') }))

    await waitFor(() => {
      expect(musicMock().playlists.map((p) => p.name)).toEqual(['Lofi Rain'])
    })
    await waitFor(() => {
      expect(screen.queryByRole('link', { name: 'Neon Highway' })).not.toBeInTheDocument()
    })
  })

  test('an unknown playlist says so', async () => {
    signInAsAdmin()
    renderApp('/music/playlists/00000000-0000-0000-0000-000000000000')
    expect(await screen.findByText(t('music.notFound'))).toBeInTheDocument()
  })
})

describe('tracks', () => {
  test('imported files are filed by name: new tracks, takes of an existing one, files skipped', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', ['Alpha'], { retained: 0 })
    // The file dialog only offers audio, but a dropped folder holds anything.
    const user = userEvent.setup({ applyAccept: false })
    renderApp(`/music/playlists/${p.id}?step=morceaux`)

    const input = await screen.findByLabelText(t('music.import.buttonAria'))
    const file = (name: string) => new File(['x'], name, { type: name.endsWith('.mp3') ? 'audio/mpeg' : 'application/pdf' })
    await user.upload(input, [file('01 - Alpha (3).mp3'), file('02 - Delta.mp3'), file('02 - Delta (2).mp3'), file('cover.pdf')])

    const report = await screen.findByRole('status', { name: t('music.import.title') })
    expect(report).toHaveTextContent(t('music.import.summary', { files: 3, created: 1, joined: 1, skipped: 1 }))
    expect(within(report).getByText('Delta')).toBeInTheDocument()
    expect(within(report).getByText(t('music.import.newTrack'))).toBeInTheDocument()
    expect(within(report).getByText(t('music.import.joined'))).toBeInTheDocument()
    expect(within(report).getByText('cover.pdf')).toBeInTheDocument()

    const tracks = musicMock().playlists[0]?.tracks ?? []
    expect(tracks.map((x) => [x.title, x.takes.length])).toEqual([['Alpha', 3], ['Delta', 2]])
    // Both tracks are on the page, with their takes counted.
    expect(await screen.findByDisplayValue('Delta')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: new RegExp(t('music.takeCount', { count: 2 })) })).toBeInTheDocument()
  })

  test('tracks are reordered with the buttons or the grip keys, and the retained take is chosen', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', ALPHA_BETA)
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=morceaux`)

    expect(await screen.findByDisplayValue('Alpha')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.tracks.down', { title: 'Alpha' }) }))
    await waitFor(() => {
      expect(musicMock().playlists[0]?.tracks.map((x) => x.title)).toEqual(['Beta', 'Alpha', 'Gamma'])
    })
    expect(screen.getAllByRole('textbox').map((x) => (x as HTMLInputElement).value).slice(0, 3)).toEqual(['Beta', 'Alpha', 'Gamma'])

    const grip = screen.getByRole('button', { name: t('music.tracks.gripAria', { title: 'Gamma', pos: 3, total: 3 }) })
    grip.focus()
    await user.keyboard('{ArrowUp}')
    await waitFor(() => {
      expect(musicMock().playlists[0]?.tracks.map((x) => x.title)).toEqual(['Beta', 'Gamma', 'Alpha'])
    })
    expect(await screen.findByText(t('music.tracks.moved', { title: 'Gamma', pos: 2, total: 3 }))).toBeInTheDocument()

    // Open the takes of Beta and keep the second one.
    const beta = musicMock().playlists[0]?.tracks[0]
    if (!beta) throw new Error('no track')
    await user.click(screen.getAllByRole('button', { name: new RegExp(t('music.takeCount', { count: 2 })) })[0] as HTMLElement)
    const panel = within(await waitFor(() => {
      const el = document.getElementById(`tk-${beta.id}`)
      if (!el) throw new Error('takes of Beta are not open')
      return el
    }))
    expect(panel.getByRole('radio', { name: t('music.takes.takeKept', { n: 1 }) })).toBeChecked()
    await user.click(panel.getByRole('radio', { name: t('music.takes.take', { n: 2 }) }))
    await waitFor(() => {
      expect(musicMock().playlists[0]?.tracks[0]?.retainedTakeMediaId).toBe(beta.takes[1])
    })
    expect(await panel.findByRole('radio', { name: t('music.takes.takeKept', { n: 2 }) })).toBeChecked()
  })

  test('a deleted track comes back with its takes, in place, when undone', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', ALPHA_BETA)
    const before = p.tracks[1]
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=morceaux`)

    await user.click(await screen.findByRole('button', { name: t('music.tracks.delete', { title: 'Beta' }) }))
    await waitFor(() => {
      expect(musicMock().playlists[0]?.tracks.map((x) => x.title)).toEqual(['Alpha', 'Gamma'])
    })
    await user.click(await screen.findByRole('button', { name: t('music.undo') }))
    await waitFor(() => {
      expect(musicMock().playlists[0]?.tracks.map((x) => x.title)).toEqual(['Alpha', 'Beta', 'Gamma'])
    })
    const back = musicMock().playlists[0]?.tracks[1]
    expect(back?.takes).toEqual(before?.takes)
    expect(back?.retainedTakeMediaId).toBe(before?.retainedTakeMediaId)
  })

  test('a take moves to another track, and a track merges into another', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', ALPHA_BETA)
    const alpha = p.tracks[0]
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=morceaux`)

    // Alpha is open at first: move its second take to Gamma.
    const toGamma = await screen.findAllByRole('combobox', { name: t('music.takes.moveTo') })
    await user.selectOptions(toGamma[1] as HTMLElement, '3. Gamma')
    await user.click(within(toGamma[1]?.parentElement as HTMLElement).getByRole('button', { name: t('music.takes.move') }))
    await waitFor(() => {
      expect(musicMock().playlists[0]?.tracks[2]?.takes).toHaveLength(3)
    })
    expect(musicMock().playlists[0]?.tracks[0]?.takes).toEqual([alpha?.takes[0]])

    // Merge Alpha into Beta.
    const alphaPanel = within(document.getElementById(`tk-${alpha?.id ?? ''}`) as HTMLElement)
    await user.selectOptions(alphaPanel.getByLabelText(t('music.tracks.mergeInto')), '2. Beta')
    await user.click(alphaPanel.getByRole('button', { name: t('music.tracks.merge') }))
    const dialog = await screen.findByRole('dialog')
    await user.click(within(dialog).getByRole('button', { name: t('music.tracks.merge') }))
    await waitFor(() => {
      expect(musicMock().playlists[0]?.tracks.map((x) => x.title)).toEqual(['Beta', 'Gamma'])
    })
    expect(musicMock().playlists[0]?.tracks[0]?.takes).toHaveLength(3)
  })

  test('the folder of the server is for administrators only', async () => {
    signInAsUser()
    const p = seedPlaylist('Retro mix', [])
    renderApp(`/music/playlists/${p.id}?step=morceaux`)
    expect(await screen.findByText(t('music.tracks.emptyTitle'))).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('music.import.serverFolder') })).not.toBeInTheDocument()
  })

  test('an administrator imports a folder of the server', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', [])
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=morceaux`)

    await user.click((await screen.findAllByRole('button', { name: t('music.import.serverFolder') }))[0] as HTMLElement)
    const dialog = await screen.findByRole('dialog')
    await user.type(within(dialog).getByLabelText(t('music.import.serverPath')), '/srv/musique/missing')
    await user.click(within(dialog).getByRole('button', { name: t('music.import.serverGo') }))
    expect(await within(dialog).findByRole('alert')).toHaveTextContent('Folder not found')

    await user.clear(within(dialog).getByLabelText(t('music.import.serverPath')))
    await user.type(within(dialog).getByLabelText(t('music.import.serverPath')), '/srv/musique/neon')
    await user.click(within(dialog).getByRole('button', { name: t('music.import.serverGo') }))
    await waitFor(() => {
      expect(musicMock().playlists[0]?.tracks.map((x) => x.title)).toEqual(['Server Alpha', 'Server Beta'])
    })
    expect(await screen.findByRole('status', { name: t('music.import.title') })).toBeInTheDocument()
  })

  test('only one player plays at a time', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', ['Alpha', 'Beta'])
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=morceaux`)

    // Alpha is open: its kept take shows twice, take the first player of each track.
    const play = async (title: string) =>
      (await screen.findAllByRole('button', { name: t('music.player.play', { label: t('music.tracks.playerLabel', { title, n: 1 }) }) }))[0] as HTMLElement
    const first = await play('Alpha')
    const second = await play('Beta')
    const audios = [first, second].map((b) => b.parentElement?.querySelector('audio'))
    await user.click(first)
    act(() => {
      audios[0]?.dispatchEvent(new Event('play'))
    })
    expect(first).toHaveAttribute('aria-pressed', 'true')
    await user.click(second)
    act(() => {
      audios[1]?.dispatchEvent(new Event('play'))
    })
    // The first one was paused by the second one.
    expect(pause).toHaveBeenCalled()
    act(() => {
      audios[0]?.dispatchEvent(new Event('pause'))
    })
    expect(first).toHaveAttribute('aria-pressed', 'false')
    expect(second).toHaveAttribute('aria-pressed', 'true')
  })
})

describe('composition', () => {
  test('the chapters preview follows the fade, and the assembly runs with progress, then offers the audio', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', ALPHA_BETA)
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=recomposer`)

    const chapters = await screen.findByRole('list', { name: t('music.compose.chaptersLabel') })
    await waitFor(() => {
      expect(within(chapters).getAllByRole('listitem')).toHaveLength(3)
    })
    expect(within(chapters).getByText('03:00')).toBeInTheDocument()
    fireEvent.change(screen.getByRole('slider', { name: t('music.compose.fade') }), { target: { value: '2' } })
    expect(await within(chapters).findByText('02:58')).toBeInTheDocument()
    await user.click(screen.getByRole('radio', { name: new RegExp(t('music.compose.wav')) }))

    await user.click(screen.getAllByRole('button', { name: t('music.compose.go') })[0] as HTMLElement)
    await screen.findByRole('progressbar', { name: t('music.job.progress') })
    expect(musicMock().calls[0]).toMatchObject({ kind: 'assemble', body: { format: 'wav', fadeSeconds: 2 } })

    const task = p.assembly.job.taskId ?? ''
    await pushTask(task, { progressDone: 20, stage: 'normalize 2/3' })
    await waitFor(() => {
      expect(screen.getByRole('progressbar', { name: t('music.job.progress') })).toHaveAttribute('aria-valuenow', '20')
    })
    expect(screen.getByText(t('music.job.assembly.normalizing', { n: 2, total: 3 }))).toBeInTheDocument()

    await pushTask(task, { progressDone: 100, state: 'Succeeded', stage: 'done' })
    const result = await screen.findByRole('heading', { name: t('music.compose.resultTitle') })
    expect(result).toBeInTheDocument()
    const download = await screen.findByRole('link', { name: t('music.compose.download') })
    expect(download).toHaveAttribute('download', 'Retro mix.wav')
    expect(download.getAttribute('href')).toMatch(/^\/api\/media\//)
    expect(screen.queryByRole('progressbar', { name: t('music.job.progress') })).not.toBeInTheDocument()
    // The brain wrote the chapters.
    expect(musicMock().playlists[0]?.chaptersText).toBe('00:00 Alpha\n02:58 Beta\n06:06 Gamma')
  })

  test('without a retained take there is nothing to compose', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', ALPHA_BETA, { retained: 0 })
    renderApp(`/music/playlists/${p.id}?step=recomposer`)
    expect(await screen.findByText(t('music.compose.noneTitle'))).toBeInTheDocument()
  })

  test('a failed assembly shows the ffmpeg log and can be retried', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', ALPHA_BETA)
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=recomposer`)

    await user.click((await screen.findAllByRole('button', { name: t('music.compose.go') }))[0] as HTMLElement)
    await screen.findByRole('progressbar', { name: t('music.job.progress') })
    const log = 'ffmpeg -i a.flac -i b.flac -filter_complex acrossfade\nb.flac: Invalid data found when processing input'
    await pushTask(p.assembly.job.taskId ?? '', { state: 'Failed', error: log })

    expect(await screen.findByRole('heading', { name: t('music.job.failed') })).toBeInTheDocument()
    expect(screen.getByText(t('music.job.failedTitle'))).toBeInTheDocument()
    expect(screen.getByText(/Invalid data found/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.job.retry') }))
    await waitFor(() => {
      expect(musicMock().calls.filter((c) => c.kind === 'assemble')).toHaveLength(2)
    })
    expect(await screen.findByRole('progressbar', { name: t('music.job.progress') })).toBeInTheDocument()
  })
})

describe('publication', () => {
  test('is locked until the audio exists', async () => {
    signInAsAdmin()
    const p = seedPlaylist('Retro mix', ALPHA_BETA)
    renderApp(`/music/playlists/${p.id}?step=publication`)
    expect(await screen.findByText(t('music.pub.lockedTitle'))).toBeInTheDocument()
  })

  test('the LLM draft waits for its engine, then fills the text and offers titles', async () => {
    signInAsAdmin()
    const p = seedAssembled()
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=publication`)

    await user.click(await screen.findByRole('button', { name: t('music.pub.llm') }))
    expect(await screen.findByText(t('music.draft.starting'))).toBeInTheDocument()
    expect(musicMock().calls.find((c) => c.kind === 'draft')?.body).toEqual({ parts: ['videoTitles', 'scene', 'description'] })
    expect(screen.getByRole('button', { name: t('music.pub.llm') })).toBeDisabled()

    const task = p.publication.draft.taskId ?? ''
    await pushTask(task, { progressDone: 40, stage: 'scene' })
    expect(await screen.findByText(t('music.draft.running'))).toBeInTheDocument()
    expect(screen.getByText(t('music.draft.stages.scene'))).toBeInTheDocument()

    await pushTask(task, { progressDone: 100, state: 'Succeeded', stage: 'done' })
    const description = await screen.findByLabelText<HTMLTextAreaElement>(t('music.pub.descriptionLabel'))
    await waitFor(() => {
      expect(description.value).toContain('Turn the lights down')
    })
    expect(description.value.startsWith('Retro mix')).toBe(true)
    expect(await screen.findByText(t('music.draft.doneToast'))).toBeInTheDocument()

    // A proposed title is applied with a click, and replaces the first line of the description.
    await user.click(await screen.findByRole('button', { name: 'Retro mix | 1 Hour Retro Synthwave Mix' }))
    await waitFor(() => {
      expect(musicMock().playlists[0]?.publication.videoTitle).toBe('Retro mix | 1 Hour Retro Synthwave Mix')
    })
    expect(await screen.findByLabelText<HTMLInputElement>(t('music.pub.videoTitleLabel'))).toHaveValue('Retro mix | 1 Hour Retro Synthwave Mix')
    await waitFor(() => {
      expect(musicMock().playlists[0]?.publication.description.startsWith('Retro mix | 1 Hour Retro Synthwave Mix\n')).toBe(true)
    })
    expect(musicMock().playlists[0]?.publication.scenePrompt).toContain('neon road')
  })

  test('typing the title saves it on the server', async () => {
    signInAsAdmin()
    const p = seedAssembled()
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=publication`)

    await user.type(await screen.findByLabelText(t('music.pub.videoTitleLabel')), 'Neon Nights | 1 Hour')
    await user.tab()
    await waitFor(() => {
      expect(musicMock().playlists[0]?.publication.videoTitle).toBe('Neon Nights | 1 Hour')
    })
  })

  test('the thumbnail is made by the server from the typed texts', async () => {
    signInAsAdmin()
    const p = seedAssembled()
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=publication`)

    await user.type(await screen.findByLabelText(t('music.pub.thumbName')), 'Neon Nights')
    await user.click(screen.getByRole('radio', { name: t('music.pub.colors.cyan') }))
    await user.click(screen.getByRole('radio', { name: t('music.pub.positions.center') }))
    await waitFor(() => {
      expect(musicMock().playlists[0]?.publication.thumbnail).toMatchObject({ color: '#2de2ff', position: 'center' })
    })
    await user.click(screen.getByRole('button', { name: t('music.pub.thumbMake') }))

    expect(await screen.findByAltText(t('music.pub.thumbFinalAlt'))).toBeInTheDocument()
    expect(musicMock().calls.find((c) => c.kind === 'thumbnail')?.body).toMatchObject({ title: 'Neon Nights', color: '#2de2ff', position: 'center' })
    expect(await screen.findByRole('link', { name: t('music.pub.thumbDownload') })).toHaveAttribute('download', 'Retro mix.jpg')
  })

  test('a background is picked from the library, and a clip too long for a fade is refused', async () => {
    signInAsAdmin()
    const p = seedAssembled()
    p.publication.backgroundMediaId = null
    addMedia('video', { id: 'long-clip', originalName: 'montage-long-45s.mp4', durationSeconds: 45 })
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=publication`)

    const go = (await screen.findAllByRole('button', { name: t('music.pub.go') }))[0] as HTMLElement
    expect(go).toBeDisabled()
    await user.click(screen.getByRole('button', { name: t('music.pub.pickClip') }))
    const dialog = await screen.findByRole('dialog')
    await user.click(await within(dialog).findByRole('button', { name: /montage-long-45s/ }))

    expect(await screen.findByText(new RegExp(t('music.pub.clipTooLong', { seconds: 45, max: 30 }).slice(0, 30)))).toBeInTheDocument()
    expect(go).toBeDisabled()
    await user.click(screen.getByRole('radio', { name: new RegExp(t('music.pub.loops.plain.name')) }))
    await waitFor(() => {
      expect(go).toBeEnabled()
    })
  })

  test('the video renders with progress, then offers the files', async () => {
    signInAsAdmin()
    const p = seedAssembled()
    p.publication.thumbnail.mediaId = addMedia('image', { originalName: 'thumb.jpg' }).id
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=publication`)

    const go = (await screen.findAllByRole('button', { name: t('music.pub.go') }))[0] as HTMLElement
    await waitFor(() => {
      expect(go).toBeEnabled()
    })
    await user.click(go)
    await screen.findByRole('progressbar', { name: t('music.job.progress') })
    expect(musicMock().calls.find((c) => c.kind === 'video')?.body).toEqual({ loopMode: 'xfade', loopFadeSeconds: 1 })

    const task = p.publication.video.taskId ?? ''
    await pushTask(task, { progressDone: 50, stage: 'encode' })
    await waitFor(() => {
      expect(screen.getByRole('progressbar', { name: t('music.job.progress') })).toHaveAttribute('aria-valuenow', '50')
    })
    expect(screen.getByText(t('music.job.video.detail.encode'))).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('music.pub.rendering') })).toBeDisabled()

    await pushTask(task, { progressDone: 100, state: 'Succeeded', stage: 'done' })
    expect(await screen.findByRole('heading', { name: t('music.pub.videoReady') })).toBeInTheDocument()
    expect(await screen.findByRole('link', { name: t('music.pub.downloadVideo') })).toHaveAttribute('download', 'Retro mix.mp4')
    expect(screen.getAllByRole('link', { name: t('music.pub.downloadThumb') })).toHaveLength(2)
    expect(screen.getByRole('button', { name: t('music.pub.again') })).toBeInTheDocument()
  })

  test('a failed video render shows the log and starts again on retry', async () => {
    signInAsAdmin()
    const p = seedAssembled()
    const user = userEvent.setup()
    renderApp(`/music/playlists/${p.id}?step=publication`)

    const go = (await screen.findAllByRole('button', { name: t('music.pub.go') }))[0] as HTMLElement
    await waitFor(() => {
      expect(go).toBeEnabled()
    })
    await user.click(go)
    await screen.findByRole('progressbar', { name: t('music.job.progress') })
    await pushTask(p.publication.video.taskId ?? '', { state: 'Failed', error: 'ffmpeg exited with code 1\n[aac @ 0x55] Error while opening encoder' })

    expect(await screen.findByRole('heading', { name: t('music.job.failed') })).toBeInTheDocument()
    expect(screen.getByText(/Error while opening encoder/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: t('music.job.retry') }))
    await waitFor(() => {
      expect(musicMock().calls.filter((c) => c.kind === 'video')).toHaveLength(2)
    })
    expect(await screen.findByRole('progressbar', { name: t('music.job.progress') })).toBeInTheDocument()
  })
})
