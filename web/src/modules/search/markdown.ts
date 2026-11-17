/**
 * The small markdown subset the answers use (headings, lists, paragraphs, **bold**, `code`) and the
 * `[n]` citations. The brain already drops unknown indexes; this does it again so that nothing
 * invalid is ever shown, and counts the paragraphs no source backs.
 */

export type Inline =
  | { t: 'text'; s: string }
  | { t: 'code'; s: string }
  | { t: 'strong'; s: string }
  | { t: 'cite'; n: number }

export interface Item {
  inl: Inline[]
  /** No valid citation: shown with a "no source" tag. */
  unsourced: boolean
}

export interface Block {
  kind: 'h' | 'p' | 'ul' | 'ol'
  items: Item[]
}

export interface Parsed {
  blocks: Block[]
  /** Source index -> number of citations of it. */
  cites: Map<number, number>
  /** Paragraphs and list items without a valid citation. */
  unsourced: number
  /** Citations of an index that does not exist. */
  removed: number
}

export interface ParseOptions {
  /** The text is still being written: its last block is not judged yet. */
  streaming?: boolean
  /** Plain text of a page: no citations, nothing judged. */
  plain?: boolean
}

// The brain writes "[1]" and "[1, 3]"; a group of them keeps the space before it.
const CITES = /(\s*(?:\[\d{1,4}(?:\s*[,;]\s*\d{1,4})*\])+)/
const ONE_CITE = /\[(\d{1,4}(?:\s*[,;]\s*\d{1,4})*)\]/g
/** Shorter paragraphs are labels and one-liners: no source is expected (same rule as the brain's check). */
const MIN_CITED_CHARS = 60
const SPAN = /(`[^`]+`|\*\*[^*]+\*\*)/
const HEADING = /^#{1,6}\s+/
const BULLET = /^[-*]\s+/
const NUMBERED = /^\d+[.)]\s+/

function spans(s: string): Inline[] {
  return s
    .split(SPAN)
    .filter((x) => x !== '')
    .map((x): Inline => {
      if (x.length > 2 && x.startsWith('`') && x.endsWith('`')) return { t: 'code', s: x.slice(1, -1) }
      if (x.length > 4 && x.startsWith('**') && x.endsWith('**')) return { t: 'strong', s: x.slice(2, -2) }
      return { t: 'text', s: x }
    })
}

export function parseMarkdown(src: string, valid: ReadonlySet<number>, options: ParseOptions = {}): Parsed {
  const cites = new Map<number, number>()
  let removed = 0
  let unsourced = 0

  const inline = (text: string): Inline[] => {
    if (options.plain) return spans(text)
    return text.split(CITES).flatMap((part, i): Inline[] => {
      if (i % 2 === 0) return spans(part)
      return [...part.matchAll(ONE_CITE)].flatMap((m): Inline[] =>
        (m[1] ?? '').split(/[,;]/).flatMap((num): Inline[] => {
          const n = Number(num)
          if (!valid.has(n)) {
            removed++
            return []
          }
          cites.set(n, (cites.get(n) ?? 0) + 1)
          return [{ t: 'cite', n }]
        }),
      )
    })
  }

  const blocks: Block[] = []
  const lines = src.trim() === '' ? [] : src.trim().split('\n')
  let para: string[] = []
  let inList = false
  const flush = () => {
    if (para.length > 0) blocks.push({ kind: 'p', items: [{ inl: inline(para.join(' ')), unsourced: false }] })
    para = []
  }
  for (const raw of lines) {
    const line = raw.trim()
    if (line === '') {
      flush()
      inList = false
    } else if (HEADING.test(line)) {
      flush()
      inList = false
      blocks.push({ kind: 'h', items: [{ inl: inline(line.replace(HEADING, '')), unsourced: false }] })
    } else if (BULLET.test(line) || NUMBERED.test(line)) {
      flush()
      const kind: Block['kind'] = BULLET.test(line) ? 'ul' : 'ol'
      let target = blocks.at(-1)
      if (!inList || target?.kind !== kind) {
        target = { kind, items: [] }
        blocks.push(target)
      }
      inList = true
      target.items.push({ inl: inline(line.replace(kind === 'ul' ? BULLET : NUMBERED, '')), unsourced: false })
    } else {
      inList = false
      para.push(line)
    }
  }
  flush()

  if (!options.plain) {
    blocks.forEach((b, bi) => {
      if (b.kind === 'h') return
      b.items.forEach((item, ii) => {
        const last = options.streaming === true && bi === blocks.length - 1 && ii === b.items.length - 1
        const length = item.inl.reduce((n, x) => n + (x.t === 'cite' ? 0 : x.s.length), 0)
        if (!last && cites.size > 0 && length >= MIN_CITED_CHARS && !item.inl.some((x) => x.t === 'cite')) {
          item.unsourced = true
          unsourced++
        }
      })
    })
  }
  return { blocks, cites, unsourced, removed }
}

/** The text of a copy: citations of a source that does not exist are left out, the others kept. */
export function citedText(src: string, valid: ReadonlySet<number>): string {
  return src.replace(new RegExp(CITES.source, 'g'), (group) => {
    const kept = [...group.matchAll(ONE_CITE)].flatMap((m) => (m[1] ?? '').split(/[,;]/).map(Number)).filter((n) => valid.has(n))
    return kept.length > 0 ? ` [${kept.join(', ')}]` : ''
  })
}
