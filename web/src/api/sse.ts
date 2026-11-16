import { useEffect, useRef, useState } from 'react'

export type StreamStatus = 'connecting' | 'open' | 'closed'

/**
 * Subscribe to a server-sent event stream whose messages are JSON.
 * Returns a function that closes it. EventSource reconnects by itself.
 */
export function openStream<T>(
  url: string,
  onData: (data: T) => void,
  onStatus?: (status: StreamStatus) => void,
): () => void {
  const source = new EventSource(url, { withCredentials: true })
  onStatus?.('connecting')
  source.onopen = () => onStatus?.('open')
  source.onerror = () => onStatus?.(source.readyState === EventSource.CLOSED ? 'closed' : 'connecting')
  source.onmessage = (ev: MessageEvent<string>) => {
    try {
      onData(JSON.parse(ev.data) as T)
    } catch {
      /* ignore keep-alive or malformed frames */
    }
  }
  return () => {
    source.close()
    onStatus?.('closed')
  }
}

/** React hook around openStream; pass null to stay disconnected. */
export function useEventStream<T>(url: string | null, onData: (data: T) => void): StreamStatus {
  const [status, setStatus] = useState<StreamStatus>('closed')
  const handler = useRef(onData)
  useEffect(() => {
    handler.current = onData
  })
  useEffect(() => {
    if (!url) return
    return openStream<T>(url, (d) => {
      handler.current(d)
    }, setStatus)
  }, [url])
  return url ? status : 'closed'
}
