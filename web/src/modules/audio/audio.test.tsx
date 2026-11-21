import { act, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test, vi } from 'vitest'
import { db } from '../../mocks/db'
import { renderApp, signInAsAdmin } from '../../test/render'
import { emitSse, FakeEventSource } from '../../test/fakeEventSource'
import { t } from '../../test/t'
import { audioMock, completeAudioTask, sampleTranscription } from './mocks'
import { installNodeFormData } from './testFormData'
import { computePeaks } from './util'

installNodeFormData()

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

const seedTranscription = (id = 'tr-a', title = 'Réunion.wav') => {
  const rec = sampleTranscription(id, 'task-x', title)
  audioMock().transcriptions.push(rec)
  return rec
}

test('uploading a file shows progress, then the transcript with its speakers', async () => {
  signInAsAdmin()
  const user = userEvent.setup()
  renderApp('/audio/transcriptions')

  await screen.findByText(t('audio.list.empty'))
  // jsdom has no MediaRecorder: the recorder explains itself instead of failing.
  expect(screen.getByText(t('audio.recorder.unsupported'))).toBeInTheDocument()
  const submit = screen.getByRole('button', { name: t('audio.upload.submit') })
  expect(submit).toBeDisabled()

  await user.upload(
    screen.getByLabelText(t('audio.upload.file')),
    new File([new Uint8Array([1, 2, 3])], 'meeting.wav', { type: 'audio/wav' }),
  )
  await user.click(submit)

  const bar = await screen.findByRole('progressbar', { name: t('audio.progress.label') })
  const taskId = audioMock().transcriptions[0]?.taskId ?? ''
  await pushTask(taskId, { progressDone: 40, stage: 'asr' })
  await waitFor(() => {
    expect(bar).toHaveAttribute('aria-valuenow', '40')
  })

  await pushTask(taskId, { state: 'Succeeded', progressDone: 100 })
  await user.click(await screen.findByRole('link', { name: t('audio.progress.open') }))

  expect(await screen.findByRole('heading', { level: 1, name: 'meeting.wav' })).toBeInTheDocument()
  expect(await screen.findByText('Bonjour à tous.')).toBeInTheDocument()
  expect(screen.getByText('Merci d’être venus.')).toBeInTheDocument()
  expect(screen.getAllByText('SPEAKER_00').length).toBeGreaterThanOrEqual(3)
  // The new row is also in the list.
  expect(audioMock().transcriptions[0]?.status).toBe('Succeeded')
})

test('speaker bounds are sent instead of an exact count, which stays optional and exclusive', async () => {
  signInAsAdmin()
  const user = userEvent.setup()
  renderApp('/audio/transcriptions')

  await screen.findByText(t('audio.list.empty'))
  await user.upload(
    screen.getByLabelText(t('audio.upload.file')),
    new File([new Uint8Array([1, 2, 3])], 'meeting.wav', { type: 'audio/wav' }),
  )
  await user.type(screen.getByLabelText(t('audio.upload.minSpeakers')), '3')
  expect(screen.getByLabelText(t('audio.upload.numSpeakers'))).toBeDisabled()
  await user.type(screen.getByLabelText(t('audio.upload.maxSpeakers')), '6')
  await user.click(screen.getByRole('button', { name: t('audio.upload.submit') }))

  await waitFor(() => {
    expect(audioMock().uploads).toHaveLength(1)
  })
  const fields = audioMock().uploads[0] ?? {}
  expect(fields['minSpeakers']).toBe('3')
  expect(fields['maxSpeakers']).toBe('6')
  expect(fields['numSpeakers']).toBeUndefined()
})

test('assigning a speaker to a new person with consent keeps a voice print', async () => {
  signInAsAdmin()
  seedTranscription()
  const user = userEvent.setup()
  renderApp('/audio/transcriptions/tr-a')

  await user.click(await screen.findByRole('button', { name: t('audio.speakers.assignAria', { speaker: 'SPEAKER_00' }) }))
  const dialog = await screen.findByRole('dialog', { name: t('audio.assign.title', { speaker: 'SPEAKER_00' }) })
  await user.type(within(dialog).getByLabelText(t('audio.assign.newName')), 'Alice')
  await user.click(within(dialog).getByRole('checkbox', { name: new RegExp(t('audio.assign.consent')) }))
  await user.click(within(dialog).getByRole('checkbox', { name: new RegExp(t('audio.assign.learn')) }))
  await user.click(within(dialog).getByRole('button', { name: t('audio.assign.submit') }))

  expect(await screen.findByText(t('audio.assign.done'))).toBeInTheDocument()
  const [alice] = audioMock().persons
  expect(alice?.name).toBe('Alice')
  expect(alice?.prints).toHaveLength(1)
  // The speaker is now shown by name, with its label kept as a detail.
  await waitFor(() => {
    expect(screen.getAllByText('Alice').length).toBeGreaterThan(0)
  })
})

test('a voice cannot be learned without consent, nor from too little speech', async () => {
  signInAsAdmin()
  seedTranscription()
  const user = userEvent.setup()
  renderApp('/audio/transcriptions/tr-a')

  await user.click(await screen.findByRole('button', { name: t('audio.speakers.assignAria', { speaker: 'SPEAKER_00' }) }))
  let dialog = await screen.findByRole('dialog')
  const learn = () => within(dialog).getByRole('checkbox', { name: new RegExp(t('audio.assign.learn')) })
  expect(learn()).toBeDisabled()
  await user.click(within(dialog).getByRole('checkbox', { name: new RegExp(t('audio.assign.consent')) }))
  expect(learn()).toBeEnabled()
  // Taking the consent back blocks learning again.
  await user.click(learn())
  await user.click(within(dialog).getByRole('checkbox', { name: new RegExp(t('audio.assign.consent')) }))
  expect(learn()).toBeDisabled()
  expect(learn()).not.toBeChecked()
  await user.type(within(dialog).getByLabelText(t('audio.assign.newName')), 'Bob')
  await user.click(within(dialog).getByRole('button', { name: t('audio.assign.submit') }))
  await screen.findByText(t('audio.assign.done'))
  expect(audioMock().persons[0]?.prints).toHaveLength(0)

  // SPEAKER_01 has too little speech: even with consent the option stays off.
  await user.click(screen.getByRole('button', { name: t('audio.speakers.assignAria', { speaker: 'SPEAKER_01' }) }))
  dialog = await screen.findByRole('dialog', { name: t('audio.assign.title', { speaker: 'SPEAKER_01' }) })
  await user.click(within(dialog).getByRole('checkbox', { name: new RegExp(t('audio.assign.consent')) }))
  expect(learn()).toBeDisabled()
  expect(within(dialog).getByText(t('audio.assign.cannotLearn'))).toBeInTheDocument()
})

test('export offers the five formats as download links', async () => {
  signInAsAdmin()
  seedTranscription()
  renderApp('/audio/transcriptions/tr-a')

  const card = (await screen.findByRole('region', { name: t('audio.detail.exportTitle') }))
  for (const format of ['json', 'text', 'srt', 'vtt', 'dialogue']) {
    const link = within(card).getByRole('link', { name: t(`audio.detail.export.${format}`) })
    expect(link).toHaveAttribute('href', `/api/audio/transcriptions/tr-a/export?format=${format}`)
    expect(link).toHaveAttribute('download')
  }
})

test('generating a summary shows its progress, then the text', async () => {
  signInAsAdmin()
  seedTranscription()
  const user = userEvent.setup()
  renderApp('/audio/transcriptions/tr-a')

  expect(await screen.findByText(t('audio.summary.empty'))).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: t('audio.summary.generate') }))
  await screen.findByRole('progressbar', { name: t('audio.summary.generating') })
  const pending = audioMock().pendingSummaries[0]
  expect(pending).toMatchObject({ transcriptionId: 'tr-a', style: 'structured', language: 'fr' })

  await pushTask(pending?.taskId ?? '', { progressDone: 50 })
  completeAudioTask(pending?.taskId ?? '')
  act(() => {
    emitSse(taskUrl(pending?.taskId ?? ''), db.tasks.find((x) => x.id === pending?.taskId))
  })
  expect(await screen.findByText(/Greetings/)).toBeInTheDocument()
  expect(screen.getByRole('button', { name: t('audio.summary.copy') })).toBeInTheDocument()
  expect(screen.queryByRole('progressbar', { name: t('audio.summary.generating') })).not.toBeInTheDocument()
})

test('without Web Audio the waveform degrades to the clickable speaker timeline', async () => {
  signInAsAdmin()
  seedTranscription()
  const user = userEvent.setup()
  expect(typeof AudioContext).toBe('undefined')
  renderApp('/audio/transcriptions/tr-a')

  expect(await screen.findByText(t('audio.waveform.unavailable'))).toBeInTheDocument()
  const band = screen.getByRole('button', {
    name: t('audio.waveform.bandAria', { name: 'SPEAKER_01', start: '0:04', end: '0:09' }),
  })
  // Speaker is named in text, not only coloured.
  expect(band).toHaveTextContent('SPEAKER_01')
  await user.click(band)
  expect(document.querySelector('audio')).toHaveProperty('currentTime', 4)
})

test('computePeaks keeps the loudest sample of each slice, normalised', () => {
  const peaks = computePeaks(new Float32Array([0.1, -0.2, 0.5, 0.25]), 2)
  expect(peaks[0]).toBeCloseTo(0.4)
  expect(peaks[1]).toBe(1)
  expect(computePeaks(new Float32Array(4), 2)).toEqual([0, 0])
})

test('persons can be created, renamed, merged and deleted after confirmation', async () => {
  signInAsAdmin()
  const st = audioMock()
  st.persons.push(
    { id: 'p-a', name: 'Alice', aliases: ['Al'], prints: [], createdAt: new Date().toISOString() },
    {
      id: 'p-b',
      name: 'Bob',
      aliases: [],
      prints: [{ id: 'pr-1', modelId: 'm', speechSeconds: 6, source: 'x · SPEAKER_00', consentAt: new Date().toISOString(), createdAt: new Date().toISOString() }],
      createdAt: new Date().toISOString(),
    },
  )
  const user = userEvent.setup()
  renderApp('/audio/persons')

  // Create
  await user.click(await screen.findByRole('button', { name: t('audio.persons.new') }))
  let dialog = await screen.findByRole('dialog', { name: t('audio.persons.createTitle') })
  await user.type(within(dialog).getByLabelText(t('audio.persons.name')), 'Carol')
  await user.type(within(dialog).getByLabelText(t('audio.persons.aliases')), 'Caro, C.')
  await user.click(within(dialog).getByRole('button', { name: t('audio.persons.create') }))
  expect(await screen.findByText('Carol')).toBeInTheDocument()
  expect(st.persons.find((p) => p.name === 'Carol')?.aliases).toEqual(['Caro', 'C.'])

  // Rename
  await user.click(screen.getByRole('button', { name: t('audio.persons.editAria', { name: 'Alice' }) }))
  dialog = await screen.findByRole('dialog')
  const name = within(dialog).getByLabelText(t('audio.persons.name'))
  await user.clear(name)
  await user.type(name, 'Alicia')
  await user.click(within(dialog).getByRole('button', { name: t('common.save') }))
  expect(await screen.findByText('Alicia')).toBeInTheDocument()

  // Merge Bob into Alicia: Bob goes away, his print moves over.
  await user.click(screen.getByRole('button', { name: t('audio.persons.mergeAria', { name: 'Bob' }) }))
  dialog = await screen.findByRole('dialog', { name: t('audio.persons.mergeTitle', { name: 'Bob' }) })
  await user.selectOptions(within(dialog).getByLabelText(t('audio.persons.mergeInto')), 'Alicia')
  await user.click(within(dialog).getByRole('button', { name: t('audio.persons.mergeConfirm') }))
  await waitFor(() => {
    expect(screen.queryByText('Bob')).not.toBeInTheDocument()
  })
  expect(st.persons.find((p) => p.id === 'p-a')?.prints).toHaveLength(1)

  // Delete asks first: cancelling keeps the person.
  await user.click(screen.getByRole('button', { name: t('audio.persons.deleteAria', { name: 'Carol' }) }))
  dialog = await screen.findByRole('dialog', { name: t('audio.persons.deleteTitle', { name: 'Carol' }) })
  await user.click(within(dialog).getByRole('button', { name: t('common.cancel') }))
  expect(st.persons.some((p) => p.name === 'Carol')).toBe(true)
  await user.click(screen.getByRole('button', { name: t('audio.persons.deleteAria', { name: 'Carol' }) }))
  dialog = await screen.findByRole('dialog', { name: t('audio.persons.deleteTitle', { name: 'Carol' }) })
  await user.click(within(dialog).getByRole('button', { name: t('common.delete') }))
  await waitFor(() => {
    expect(screen.queryByText('Carol')).not.toBeInTheDocument()
  })
  expect(st.persons.map((p) => p.name)).toEqual(['Alicia'])
})

test('deleting all voice prints of a person asks for confirmation', async () => {
  signInAsAdmin()
  const now = new Date().toISOString()
  audioMock().persons.push({
    id: 'p-a',
    name: 'Alice',
    aliases: [],
    prints: [{ id: 'pr-1', modelId: 'm', speechSeconds: 6, source: 'x · SPEAKER_00', consentAt: now, createdAt: now }],
    createdAt: now,
  })
  const user = userEvent.setup()
  renderApp('/audio/persons')

  await user.click(await screen.findByRole('button', { name: t('audio.persons.printsAria', { name: 'Alice' }) }))
  const prints = await screen.findByRole('dialog', { name: t('audio.persons.printsTitle', { name: 'Alice' }) })
  await user.click(within(prints).getByRole('button', { name: t('audio.persons.purge') }))
  const confirm = await screen.findByRole('dialog', { name: t('audio.persons.purgeTitle', { name: 'Alice' }) })
  await user.click(within(confirm).getByRole('button', { name: t('common.delete') }))
  await waitFor(() => {
    expect(audioMock().persons[0]?.prints).toHaveLength(0)
  })
  expect(await within(prints).findByText(t('audio.persons.noPrints'))).toBeInTheDocument()
})

test('a reference voice needs a sample, a transcript and the consent', async () => {
  signInAsAdmin()
  const user = userEvent.setup()
  renderApp('/audio/voices')

  await screen.findByText(t('audio.voices.empty'))
  const add = screen.getByRole('button', { name: t('audio.voices.add') })
  await user.type(screen.getByLabelText(t('audio.voices.name')), 'Narrator')
  await user.type(screen.getByLabelText(t('audio.voices.text')), 'Hello there.')
  await user.upload(
    screen.getByLabelText(t('audio.voices.file')),
    new File([new Uint8Array([1, 2])], 'sample.wav', { type: 'audio/wav' }),
  )
  expect(add).toBeDisabled()

  await user.click(screen.getByRole('checkbox', { name: new RegExp(t('audio.voices.consent')) }))
  expect(add).toBeEnabled()
  await user.click(add)

  expect(await screen.findByText('Narrator', { selector: 'th' })).toBeInTheDocument()
  expect(audioMock().voices[0]).toMatchObject({ name: 'Narrator', text: 'Hello there.' })

  // Deleting goes through a confirmation.
  await user.click(screen.getByRole('button', { name: t('audio.voices.deleteAria', { name: 'Narrator' }) }))
  const dialog = await screen.findByRole('dialog')
  await user.click(within(dialog).getByRole('button', { name: t('common.delete') }))
  await waitFor(() => {
    expect(audioMock().voices).toHaveLength(0)
  })
})

test('generating speech posts to /v1/audio/speech and offers the result', async () => {
  signInAsAdmin()
  const createObjectURL = vi.fn(() => 'blob:speech')
  Object.assign(URL, { createObjectURL, revokeObjectURL: vi.fn() })
  audioMock().voices.push({
    id: 'v-1',
    name: 'Narrator',
    text: 'Hi',
    language: 'en',
    durationSeconds: 6,
    consentAt: new Date().toISOString(),
    createdAt: new Date().toISOString(),
  })
  const user = userEvent.setup()
  renderApp('/audio/speech')

  const voice = await screen.findByLabelText(t('audio.speech.voice'))
  await screen.findByRole('option', { name: 'Narrator (en)' })
  expect(screen.queryByRole('option', { name: 'qwen3-clone (auto)' })).not.toBeInTheDocument()
  await user.type(screen.getByLabelText(t('audio.speech.text')), 'Bonjour le monde')
  await user.click(screen.getByRole('button', { name: t('audio.speech.generate') }))

  expect(await screen.findByLabelText(t('audio.speech.result'))).toHaveAttribute('src', 'blob:speech')
  expect(audioMock().speechCalls[0]).toEqual({
    model: 'qwen3-tts',
    input: 'Bonjour le monde',
    voice: 'vivian',
    response_format: 'wav',
    speed: 1,
    language: 'auto',
  })
  expect(screen.getByRole('link', { name: t('audio.speech.download') })).toHaveAttribute('href', 'blob:speech')

  // A reference voice is cloned too.
  await user.selectOptions(voice, 'Narrator (en)')
  await user.click(screen.getByRole('button', { name: t('audio.speech.generate') }))
  await waitFor(() => {
    expect(audioMock().speechCalls).toHaveLength(2)
  })
  expect(audioMock().speechCalls[1]).toMatchObject({ voice: 'ref:v-1', model: 'qwen3-tts', language: 'en' })
})

test('Drama 3 offers its default voice and the reference voices, takes no speed, and the choice is remembered', async () => {
  signInAsAdmin()
  Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:speech'), revokeObjectURL: vi.fn() })
  audioMock().voices.push({
    id: 'v-1',
    name: 'Narrator',
    text: 'Hi',
    language: 'fr',
    durationSeconds: 6,
    consentAt: new Date().toISOString(),
    createdAt: new Date().toISOString(),
  })
  const user = userEvent.setup()
  const view = renderApp('/audio/speech')

  // Qwen3-TTS is the default: built-in voices and a speed.
  const model = await screen.findByLabelText(t('audio.speech.model'))
  expect(model).toHaveValue('qwen3-tts')
  await screen.findByRole('option', { name: 'vivian (auto)' })
  expect(screen.getByLabelText(t('audio.speech.speed'))).toBeInTheDocument()

  await user.selectOptions(model, 'Drama 3')
  expect(screen.queryByRole('option', { name: 'vivian (auto)' })).not.toBeInTheDocument()
  expect(screen.getByRole('option', { name: t('audio.speech.defaultVoice') })).toBeInTheDocument()
  expect(screen.getByRole('option', { name: 'Narrator (fr)' })).toBeInTheDocument()
  expect(screen.queryByLabelText(t('audio.speech.speed'))).not.toBeInTheDocument()

  await user.type(screen.getByLabelText(t('audio.speech.text')), 'Bonjour')
  await user.click(screen.getByRole('button', { name: t('audio.speech.generate') }))
  await waitFor(() => {
    expect(audioMock().speechCalls).toHaveLength(1)
  })
  expect(audioMock().speechCalls[0]).toEqual({ model: 'drama-3', input: 'Bonjour', voice: 'drama-3', response_format: 'wav' })

  await user.selectOptions(screen.getByLabelText(t('audio.speech.voice')), 'Narrator (fr)')
  await user.click(screen.getByRole('button', { name: t('audio.speech.generate') }))
  await waitFor(() => {
    expect(audioMock().speechCalls).toHaveLength(2)
  })
  expect(audioMock().speechCalls[1]).toEqual({ model: 'drama-3', input: 'Bonjour', voice: 'ref:v-1', response_format: 'wav', language: 'fr' })

  // Back on the page later, the model is still Drama 3.
  view.unmount()
  renderApp('/audio/speech')
  expect(await screen.findByLabelText(t('audio.speech.model'))).toHaveValue('drama-3')
})

test('/audio lands on the transcriptions tab', async () => {
  signInAsAdmin()
  const { router } = renderApp('/audio')
  await waitFor(() => {
    expect(screen.getByRole('link', { name: t('audio.tabs.transcriptions') })).toHaveAttribute('aria-current', 'page')
  })
  expect(router.state.location.pathname).toBe('/audio/transcriptions')
  expect(screen.getAllByRole('link', { name: /./ }).some((l) => l.textContent === t('audio.tabs.speech'))).toBe(true)
})
