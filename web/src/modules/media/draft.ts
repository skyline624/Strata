import { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ApiError, api } from '../../api/client'
import { useMe } from '../../api/queries'
import { useToast } from '../../ui/Toast'

interface Draft<T> {
  revision: number
  content: T
  dirty: boolean
}

export function useDraft<T extends object>(
  key: string,
  initial: T,
): readonly [T, (next: T | ((prev: T) => T)) => void, Date | null] {
  const { t } = useTranslation()
  const toast = useToast()
  const accountId = useMe().data?.id
  const [value, setValue] = useState(initial)
  const [savedAt, setSavedAt] = useState<Date | null>(null)
  const writer = useRef<((next: T | ((prev: T) => T)) => void) | null>(null)
  useEffect(() => {
    setValue(initial)
    setSavedAt(null)
    if (!accountId) return
    const [, module, ...parts] = key.split('.')
    const endpoint = `/api/${module}/drafts/${parts.join('.')}`
    const cacheKey = `${key}.${accountId}`
    let open = true
    let loaded = false
    let saving = false
    let conflict = false
    let timer: ReturnType<typeof setTimeout> | undefined
    let draft: Draft<T> = { revision: 0, content: initial, dirty: false }
    try {
      const raw = localStorage.getItem(cacheKey)
      if (raw) {
        const cached = JSON.parse(raw) as Draft<T>
        if (Number.isSafeInteger(cached.revision) && cached.content && typeof cached.content === 'object') {
          draft = { ...cached, content: { ...initial, ...cached.content } }
          setValue(draft.content)
        }
      }
    } catch { /* An unavailable browser cache leaves the server copy authoritative. */ }
    const cache = () => {
      try { localStorage.setItem(cacheKey, JSON.stringify(draft)) } catch { /* Server saving still works. */ }
    }
    const read = () => api<{ revision: number; content: Partial<T> | null }>(endpoint)
    function reportConflict() {
      conflict = true
      if (!open) return
      toast.show(t('draft.conflict'), 'danger', { label: t('draft.useServer'), run: () => {
        if (!open) return
        void read().then(remote => {
          if (!open) return
          draft = { revision: remote.revision, content: { ...initial, ...remote.content }, dirty: false }
          conflict = false
          cache()
          setValue(draft.content)
        }).catch(() => toast.show(t('draft.offline'), 'danger'))
      } })
    }
    async function flush() {
      if (!loaded || saving || conflict || !draft.dirty) return
      saving = true
      const sent = draft.content
      try {
        const reply = await api<{ revision: number }>(endpoint, {
          method: 'PUT', body: { accountId, revision: draft.revision, content: sent },
        })
        draft = { ...draft, revision: reply.revision, dirty: sent !== draft.content }
        // A later mount may already have its own unsaved edit in the browser.
        if (open) {
          cache()
          setSavedAt(new Date())
        }
        saving = false
        if (draft.dirty && open) await flush()
      } catch (error) {
        saving = false
        if (error instanceof ApiError && error.status === 409) reportConflict()
        else if (open) toast.show(t('draft.offline'), 'danger')
      }
    }
    async function load() {
      try {
        const remote = await read()
        if (!open) return
        loaded = true
        if (draft.dirty && remote.revision !== draft.revision) {
          if (JSON.stringify(remote.content) !== JSON.stringify(draft.content)) {
            reportConflict()
            return
          }
          draft.dirty = false
        }
        if (!draft.dirty) {
          draft = { revision: remote.revision, content: { ...initial, ...remote.content }, dirty: false }
          cache()
          setValue(draft.content)
        } else await flush()
      } catch { /* Local edits are retried when connectivity returns. */ }
    }
    writer.current = next => {
      const content = typeof next === 'function' ? (next as (prev: T) => T)(draft.content) : next
      draft = { ...draft, content, dirty: true }
      cache()
      setValue(content)
      clearTimeout(timer)
      timer = setTimeout(() => { void (loaded ? flush() : load()) }, 300)
    }
    void load()
    const online = () => { void load() }
    window.addEventListener('online', online)
    return () => {
      open = false
      clearTimeout(timer)
      writer.current = null
      window.removeEventListener('online', online)
      void flush()
    }
  }, [accountId, key, initial, t, toast])
  const set = useCallback((next: T | ((prev: T) => T)) => { writer.current?.(next) }, [])
  return [value, set, savedAt]
}
