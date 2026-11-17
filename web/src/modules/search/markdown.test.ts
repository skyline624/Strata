import { describe, expect, test } from 'vitest'
import { citesNothing, durationSeconds, otherWarnings, removedCount, searxState, browserState, llmState, unsourcedCount, type SearchHealth } from './api'
import { normalizeUrl } from './format'
import { citedText, parseMarkdown } from './markdown'
import { parseStage } from './stage'

const valid = new Set([1, 2, 3])
const LONG = 'Une phrase assez longue pour que la source soit attendue par le contrôle des citations du serveur.'

describe('parseMarkdown', () => {
  test('reads [n] and [n, m] and counts each citation of a valid source', () => {
    const p = parseMarkdown('Un fait [1] puis un autre [1, 3].', valid)
    expect([...p.cites]).toEqual([
      [1, 2],
      [3, 1],
    ])
    expect(p.removed).toBe(0)
    const inline = p.blocks[0]?.items[0]?.inl ?? []
    expect(inline.filter((x) => x.t === 'cite')).toHaveLength(3)
  })

  test('drops a citation of an unknown source and counts it', () => {
    const p = parseMarkdown('Texte [2][9] fin.', valid)
    expect(p.removed).toBe(1)
    expect(p.cites.has(9)).toBe(false)
  })

  test('headings, bullets, numbered lists and paragraphs', () => {
    const p = parseMarkdown('## Titre\n\nIntro\nsuite [1]\n\n- un [1]\n- deux [2]\n\n1. a [3]\n2. b [3]', valid)
    expect(p.blocks.map((b) => b.kind)).toEqual(['h', 'p', 'ul', 'ol'])
    expect(p.blocks[2]?.items).toHaveLength(2)
  })

  test('flags a long paragraph without a source only when the answer cites something', () => {
    const cited = parseMarkdown(`${LONG} [1]\n\n${LONG}`, valid)
    expect(cited.unsourced).toBe(1)
    expect(cited.blocks[1]?.items[0]?.unsourced).toBe(true)
    // Short labels are never flagged, and an answer without any citation is not flagged paragraph by paragraph.
    expect(parseMarkdown(`${LONG} [1]\n\nCourt.`, valid).unsourced).toBe(0)
    expect(parseMarkdown(`${LONG}\n\n${LONG}`, valid).unsourced).toBe(0)
  })

  test('the paragraph being written is not judged yet', () => {
    expect(parseMarkdown(`${LONG} [1]\n\n${LONG}`, valid, { streaming: true }).unsourced).toBe(0)
  })

  test('plain mode keeps brackets and judges nothing', () => {
    const p = parseMarkdown(`${LONG} [1]`, valid, { plain: true })
    expect(p.cites.size).toBe(0)
    expect(p.unsourced).toBe(0)
  })

  test('inline code and bold', () => {
    const inl = parseMarkdown('**gras** et `code`', valid).blocks[0]?.items[0]?.inl ?? []
    expect(inl.map((x) => x.t)).toEqual(['strong', 'text', 'code'])
  })
})

describe('citedText', () => {
  test('keeps the valid numbers of a group and removes the others', () => {
    expect(citedText('A [1, 9] B [8] C [2].', valid)).toBe('A [1] B C [2].')
  })
})

describe('what the brain says about a research', () => {
  const warnings = ['Paragraph 2 has no source.', 'Paragraph 5 has no source.', 'Citations of unknown sources were removed: [4], [7].', '2 of 8 pages could not be read (a.org: HTTP 403).']

  test('counts unsourced paragraphs and removed citations from the warnings', () => {
    expect(unsourcedCount({ warnings })).toBe(2)
    expect(removedCount({ warnings })).toBe(2)
    expect(otherWarnings({ warnings })).toEqual(['2 of 8 pages could not be read (a.org: HTTP 403).'])
    expect(citesNothing({ warnings: ['The answer cites no source.'] })).toBe(true)
  })

  test('duration: the total of the timings, else end minus start', () => {
    expect(durationSeconds({ timings: { total: 196_000 }, createdAt: '2026-11-17T10:00:00Z' })).toBe(196)
    expect(durationSeconds({ timings: {}, createdAt: '2026-11-17T10:00:00Z', endedAt: '2026-11-17T10:01:30Z' })).toBe(90)
    expect(durationSeconds({ timings: {}, createdAt: '2026-11-17T10:00:00Z' })).toBeNull()
  })
})

describe('health', () => {
  const health = (over: Partial<SearchHealth> = {}): SearchHealth => ({
    status: 'ok',
    searxng: { configured: true, reachable: true, engines: ['a'] },
    browser: { configured: true, reachable: true, state: 'Ready' },
    llm: { model: 'test-model', state: 'Ready' },
    recentUnresponsiveEngines: [],
    ...over,
  })

  test('SearXNG is down when absent or unreachable, degraded when engines failed lately', () => {
    expect(searxState(health())).toBe('ok')
    expect(searxState(health({ recentUnresponsiveEngines: ['bing: timeout'] }))).toBe('degraded')
    expect(searxState(health({ searxng: { configured: true, reachable: false, engines: [] } }))).toBe('down')
    expect(searxState(health({ searxng: { configured: false, reachable: false, engines: [] } }))).toBe('down')
  })

  test('the model is ready, starting, unloaded or unavailable', () => {
    expect(llmState(health())).toBe('ready')
    expect(llmState(health({ llm: { state: 'Starting' } }))).toBe('loading')
    expect(llmState(health({ llm: { state: 'NotLoaded' } }))).toBe('idle')
    expect(llmState(health({ llm: { state: 'Unavailable' } }))).toBe('down')
  })

  test('the browser is ready, stopped or not installed', () => {
    expect(browserState(health())).toBe('ok')
    expect(browserState(health({ browser: { configured: true, reachable: false, state: 'Unreachable' } }))).toBe('down')
    expect(browserState(health({ browser: { configured: false, reachable: false, state: 'NotConfigured' } }))).toBe('absent')
  })
})

describe('small helpers', () => {
  test('normalizeUrl adds https and refuses what is not a public-looking http address', () => {
    expect(normalizeUrl('exemple.org/a')).toBe('https://exemple.org/a')
    expect(normalizeUrl('http://localhost:3000/x')).toBe('http://localhost:3000/x')
    expect(normalizeUrl('ftp://exemple.org')).toBeNull()
    expect(normalizeUrl('pasuneadresse')).toBeNull()
  })

  test('parseStage reads the stage of the task', () => {
    expect(parseStage('plan')).toEqual({ key: 'plan', n: null, total: null })
    expect(parseStage('read 3/8')).toEqual({ key: 'read', n: 3, total: 8 })
    expect(parseStage('done')).toBeNull()
  })
})
