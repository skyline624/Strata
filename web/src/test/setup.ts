import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterAll, afterEach, beforeAll, beforeEach, expect } from 'vitest'
import { setTheme } from '../app/theme'
import i18n from '../i18n'
import { resetDb } from '../mocks/db'
import { server } from '../mocks/server'
import { FakeEventSource } from './fakeEventSource'

// Node's fetch needs absolute URLs; the app uses relative ones.
const nativeFetch = globalThis.fetch.bind(globalThis)
globalThis.fetch = (input, init) =>
  nativeFetch(typeof input === 'string' && input.startsWith('/') ? `${location.origin}${input}` : input, init)

Object.defineProperty(globalThis, 'EventSource', { value: FakeEventSource, writable: true, configurable: true })

/** i18n keys looked up during a test but absent from the active locale. */
export const missingKeys: string[] = []
i18n.options.saveMissing = true
i18n.options.missingKeyHandler = (_lngs, _ns, key) => {
  missingKeys.push(key)
}

beforeAll(() => {
  server.listen({ onUnhandledFrame: 'error' })
})
beforeEach(async () => {
  resetDb()
  FakeEventSource.reset()
  missingKeys.length = 0
  localStorage.clear()
  setTheme('system')
  await i18n.changeLanguage('fr')
})
afterEach(() => {
  cleanup()
  server.resetHandlers()
  expect(missingKeys, 'missing i18n keys').toEqual([])
})
afterAll(() => {
  server.close()
})
