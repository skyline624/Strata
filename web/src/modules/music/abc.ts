/** A small reader of ABC notation, enough for the simplified staff preview and the facts shown above it (tempo, key, bars). */

export interface AbcNote {
  rest: boolean
  /** Diatonic steps from C0 (C4 = 28, middle C): the height on the staff. */
  step: number
  acc: string
  /** Length in whole notes (1/4 = a quarter). */
  dur: number
  chord: string | null
}
export interface AbcBar {
  notes: AbcNote[]
  /** `:` when a repeat starts the bar. */
  start: string
  /** The bar line that ends it. */
  end: string
}
export interface Abc {
  head: Record<string, string>
  bars: AbcBar[]
  notes: number
}

export function parseAbc(src: string): Abc {
  const head: Record<string, string> = {}
  const body: string[] = []
  let inBody = false
  for (const raw of src.split(/\r?\n/)) {
    const l = raw.trim()
    if (!l || l.startsWith('%')) continue
    const m = /^([A-Za-z]):\s*(.*)$/.exec(l)
    if (m?.[1] !== undefined && !inBody) {
      head[m[1]] = m[2] ?? ''
      if (m[1] === 'K') inBody = true
      continue
    }
    if (/^[wWsS]:/.test(l)) continue
    if (inBody || !m) body.push(l)
  }
  const lm = /(\d+)\/(\d+)/.exec(head['L'] ?? '1/8')
  const unit = lm?.[1] && lm[2] ? Number(lm[1]) / Number(lm[2]) : 0.125
  const re = /"([^"]*)"|\|\]|:\||\|:|\|\||\||(\^\^|__|\^|_|=)?([A-Ga-gz])([,']*)(\d*)(\/\d*)?/g
  const bars: AbcBar[] = []
  let cur: AbcBar = { notes: [], start: '', end: '|' }
  let chord: string | null = null
  const push = (end: string) => {
    cur.end = end
    if (cur.notes.length) bars.push(cur)
    cur = { notes: [], start: '', end: '|' }
  }
  const text = body.join(' ')
  for (let m = re.exec(text); m; m = re.exec(text)) {
    const t = m[0]
    if (m[1] !== undefined) {
      chord = m[1]
      continue
    }
    if (t === '|:') {
      if (cur.notes.length) push('|')
      cur.start = ':'
      continue
    }
    if (t === ':|' || t === '|]' || t === '||' || t === '|') {
      push(t)
      continue
    }
    const letter = m[3] ?? 'z'
    const rest = letter === 'z'
    const up = letter === letter.toLowerCase()
    const oct = (m[4] ?? '').split('').reduce((o, c) => o + (c === "'" ? 1 : -1), 0)
    const mult = m[5] ? Number(m[5]) : 1
    const div = m[6] ? (m[6] === '/' ? 2 : Number(m[6].slice(1))) : 1
    const idx = 'CDEFGAB'.indexOf(letter.toUpperCase())
    cur.notes.push({
      rest,
      step: rest ? 0 : idx + 7 * (4 + (up ? 1 : 0) + oct),
      acc: m[2] ?? '',
      dur: (unit * mult) / div,
      chord,
    })
    chord = null
  }
  if (cur.notes.length) push('|')
  return { head, bars, notes: bars.reduce((a, b) => a + b.notes.length, 0) }
}

export interface AbcFacts {
  meter: string | null
  tempo: string | null
  /** Tonic letter and sign of the K: line; null when there is no K:. */
  key: { note: string; acc: '' | '#' | 'b'; minor: boolean } | null
  bars: number
  problems: ('noKey' | 'noNotes')[]
}

/** What the header and the body say, for the badges above the staff. Null when there is nothing written. */
export function abcFacts(src: string): AbcFacts | null {
  if (!src.trim()) return null
  const p = parseAbc(src)
  const k = /^([A-G])([#b]?)\s*(m|min|minor|maj|major)?/i.exec(p.head['K'] ?? '')
  const q = p.head['Q']
  const problems: AbcFacts['problems'] = []
  if (!p.head['K']) problems.push('noKey')
  else if (!p.notes) problems.push('noNotes')
  return {
    meter: p.head['M'] ?? null,
    tempo: q ? (q.split('=')[1] ?? q).trim() : null,
    key: k?.[1] ? { note: k[1].toUpperCase(), acc: (k[2] ?? '') as '' | '#' | 'b', minor: /^m(in|inor)?$/i.test(k[3] ?? '') } : null,
    bars: p.bars.length,
    problems,
  }
}

/** A short example in A minor, for the "Exemple" button. */
export const abcExample = (title: string) => `X:1
T:${title}
M:4/4
L:1/8
Q:1/4=108
K:Am
|:"Am"A2 c2 e2 c2|"F"A2 c2 f2 c2|"C"G2 c2 e2 g2|"G"d2 B2 G4:|
"Am"e2 a2 c'2 a2|"F"f2 a2 c'2 a2|"G"d2 g2 b2 g2|"Am"a8|]`
