/// <reference types="node" />
import { File as NodeFile } from 'node:buffer'
import { beforeAll } from 'vitest'

/**
 * jsdom's FormData/File are not Node's: handing them to Node's fetch (what MSW intercepts) breaks the
 * multipart body. Call this in a test file that uploads: it re-packs the form with Node's own classes.
 */
export function installNodeFormData(): void {
  beforeAll(() => {
    const previous = globalThis.fetch
    globalThis.fetch = async (input, init) => {
      if (init?.body instanceof FormData) {
        // Response.formData() hands back an instance of Node's FormData class.
        const probe = await new Response('a=1', {
          headers: { 'content-type': 'application/x-www-form-urlencoded' },
        }).formData()
        const NodeFormData = probe.constructor as new () => FormData
        const form = new NodeFormData()
        for (const [key, value] of init.body.entries()) {
          if (typeof value === 'string') form.append(key, value)
          else {
            const bytes = await value.arrayBuffer()
            form.append(key, new NodeFile([new Uint8Array(bytes)], value.name, { type: value.type }) as unknown as File)
          }
        }
        return previous(input, { ...init, body: form })
      }
      return previous(input, init)
    }
  })
}
