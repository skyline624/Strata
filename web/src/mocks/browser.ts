import { getResponse } from 'msw'
import { setupWorker } from 'msw/browser'
import { createSseHandlers, handlers } from './handlers'

/**
 * Start the mocked API. Normally through MSW's service worker (streams included).
 * Where service workers cannot register (embedded browsers, some privacy modes),
 * fall back to answering fetch() in the page; streams are not mocked then.
 */
export async function startMocks(): Promise<void> {
  try {
    await setupWorker(...handlers, ...createSseHandlers()).start({ onUnhandledFrame: 'bypass' })
  } catch {
    const realFetch = window.fetch.bind(window)
    window.fetch = async (input, init) => {
      const request = new Request(input, init)
      return (await getResponse(handlers, request)) ?? realFetch(request)
    }
  }
}
