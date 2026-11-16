/** jsdom has no EventSource. Tests drive streams by hand with emitSse(). */
export class FakeEventSource {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSED = 2
  static instances: FakeEventSource[] = []

  readonly url: string
  readyState = FakeEventSource.CONNECTING
  onopen: (() => void) | null = null
  onerror: (() => void) | null = null
  onmessage: ((ev: MessageEvent<string>) => void) | null = null

  constructor(url: string, _init?: EventSourceInit) {
    this.url = url
    FakeEventSource.instances.push(this)
    queueMicrotask(() => {
      if (this.readyState === FakeEventSource.CLOSED) return
      this.readyState = FakeEventSource.OPEN
      this.onopen?.()
    })
  }

  close(): void {
    this.readyState = FakeEventSource.CLOSED
  }

  static reset(): void {
    FakeEventSource.instances = []
  }

  /** URLs of streams currently open. */
  static openUrls(): string[] {
    return FakeEventSource.instances.filter((i) => i.readyState !== FakeEventSource.CLOSED).map((i) => i.url)
  }
}

/** Push one JSON message to every open stream on `url`. */
export function emitSse(url: string, data: unknown): void {
  for (const es of FakeEventSource.instances) {
    if (es.url === url && es.readyState !== FakeEventSource.CLOSED) {
      es.onmessage?.(new MessageEvent('message', { data: JSON.stringify(data) }))
    }
  }
}
