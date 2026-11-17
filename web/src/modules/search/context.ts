import { useOutletContext } from 'react-router'
import type { FetchRequest, RawQueryRequest, SearchLanguage, SearchMode, SourceKind } from './api'

/** What the question form remembers (kept in the browser, like the studios' forms). */
export interface AskDraft {
  q: string
  mode: SearchMode
  sources: SourceKind[]
  lang: SearchLanguage
  instr: string
}

export const INITIAL_ASK: AskDraft = { q: '', mode: 'balanced', sources: ['web', 'academic', 'discussions'], lang: 'auto', instr: '' }

export interface RawState {
  q: string
  sources: SourceKind[]
  /** The search that was sent (its results stay in the cache while the reader visits other tabs). */
  sent: RawQueryRequest | null
  shown: number
}

export const INITIAL_RAW: RawState = { q: '', sources: ['web', 'academic', 'discussions'], sent: null, shown: 10 }

export interface ReadState {
  url: string
  render: boolean
  sent: FetchRequest | null
  view: 'text' | 'md'
}

export const INITIAL_READ: ReadState = { url: '', render: false, sent: null, view: 'text' }

/** Shared by the pages of the module through the outlet. */
export interface SearchContext {
  ask: AskDraft
  setAsk: (patch: Partial<AskDraft>) => void
  raw: RawState
  setRaw: (patch: Partial<RawState>) => void
  read: ReadState
  setRead: (patch: Partial<ReadState>) => void
}

export const useSearchContext = () => useOutletContext<SearchContext>()
