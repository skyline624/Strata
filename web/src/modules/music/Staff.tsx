import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { parseAbc, type Abc } from './abc'
import c from './Songs.module.css'

const X0 = 40
const TOP = 38
const BOT = 70
const SYSTEM = 128
const noteWidth = (d: number) => 10 + 18 * Math.sqrt(Math.max(0.0625, d) * 4)
const clamp = (step: number) => Math.max(22, Math.min(44, step))
const yOf = (step: number) => BOT - (clamp(step) - 30) * 4

/** Width of an element, kept up to date (a fixed width where ResizeObserver is missing, as in tests). */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(640)
  useEffect(() => {
    const el = ref.current
    if (!el || typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(() => {
      if (el.clientWidth > 0) setWidth(el.clientWidth)
    })
    ro.observe(el)
    return () => {
      ro.disconnect()
    }
  }, [])
  return [ref, Math.max(240, Math.floor(width - 26))] as const
}

/** Draws the bars on staves of the given width: notes, rests, chords above, repeats and the final bar. */
function draw(p: Abc, W: number, label: string): { svg: ReactNode; height: number } {
  const bars = p.bars
  const widths = bars.map((b) => b.notes.reduce((a, n) => a + noteWidth(n.dur), 0) + 18)
  const systems: number[][] = [[]]
  let cx = X0
  bars.forEach((_, i) => {
    const w = Math.min(widths[i] ?? 0, W - X0 - 8)
    const last = systems[systems.length - 1]
    if (cx + w > W - 8 && last?.length) {
      systems.push([])
      cx = X0
    }
    systems[systems.length - 1]?.push(i)
    cx += w
  })
  const [mn = '', md = ''] = (p.head['M'] ?? '4/4').split('/')
  const out: ReactNode[] = []
  let k = 0
  const key = () => `e${String(k++)}`

  systems.forEach((row, si) => {
    const parts: ReactNode[] = []
    for (let l = 0; l < 5; l++) parts.push(<line key={key()} className={c.ln} x1={6} x2={W - 6} y1={TOP + l * 8} y2={TOP + l * 8} />)
    parts.push(<line key={key()} className={c.ln} x1={6} x2={6} y1={TOP} y2={BOT} style={{ opacity: 1 }} />)
    parts.push(
      <text key={key()} x={10} y={BOT - 1} fontSize={38} fontFamily="'Segoe UI Symbol','Noto Music','Apple Symbols',serif" aria-hidden="true">
        {'\u{1D11E}'}
      </text>,
    )
    let x = X0
    if (si === 0 && md) {
      parts.push(
        <text key={key()} x={x - 4} y={TOP + 14} fontSize={15} fontWeight={700} textAnchor="middle">
          {mn}
        </text>,
        <text key={key()} x={x - 4} y={TOP + 30} fontSize={15} fontWeight={700} textAnchor="middle">
          {md}
        </text>,
      )
      x += 14
    }
    const avail = W - 8 - x
    const total = row.reduce((a, i) => a + (widths[i] ?? 0), 0)
    const scale = Math.min(1.35, avail / total)
    for (const i of row) {
      const bar = bars[i]
      if (!bar) continue
      const w = (widths[i] ?? 0) * scale
      let px = x + 9 * scale
      if (bar.start === ':') {
        parts.push(
          <line key={key()} className={c.st} x1={x + 1} x2={x + 1} y1={TOP} y2={BOT} style={{ strokeWidth: 2.6 }} />,
          <circle key={key()} className={c.nt} cx={x + 7} cy={TOP + 12} r={1.6} />,
          <circle key={key()} className={c.nt} cx={x + 7} cy={TOP + 20} r={1.6} />,
        )
        px += 8
      }
      for (const n of bar.notes) {
        const nw = noteWidth(n.dur) * scale
        const cxn = px + nw / 2
        if (n.chord)
          parts.push(
            <text key={key()} className={c.ch} x={cxn - 4} y={TOP - 12}>
              {n.chord}
            </text>,
          )
        if (n.rest) {
          parts.push(
            n.dur >= 0.5 ? (
              <rect key={key()} className={c.nt} x={cxn - 4} y={TOP + (n.dur >= 1 ? 8 : 12)} width={8} height={4} />
            ) : (
              <path key={key()} className={c.st} d={`M${String(cxn - 2)} ${String(TOP + 10)}l4 5-4 5 4 5`} fill="none" />
            ),
          )
        } else {
          const y = yOf(n.step)
          const st = clamp(n.step)
          // Ledger lines for the notes outside the five lines.
          for (let s = 22; s <= 44; s += 2) {
            if ((st <= 28 && s >= st && s <= 28) || (st >= 40 && s <= st && s >= 40)) {
              const ly = yOf(s)
              parts.push(<line key={key()} className={c.st} x1={cxn - 8} x2={cxn + 8} y1={ly} y2={ly} />)
            }
          }
          if (n.acc)
            parts.push(
              <text key={key()} x={cxn - 15} y={y + 4} fontSize={12}>
                {n.acc === '=' ? '♮' : n.acc.startsWith('_') ? '♭' : '♯'}
              </text>,
            )
          parts.push(<ellipse key={key()} className={n.dur < 0.5 ? c.nt : c.hol} cx={cxn} cy={y} rx={4.6} ry={3.4} transform={`rotate(-20 ${String(cxn)} ${String(y)})`} />)
          if (n.dur < 1) {
            const up = n.step < 34
            parts.push(
              up ? (
                <line key={key()} className={c.st} x1={cxn + 4.3} x2={cxn + 4.3} y1={y - 1} y2={y - 25} />
              ) : (
                <line key={key()} className={c.st} x1={cxn - 4.3} x2={cxn - 4.3} y1={y + 1} y2={y + 25} />
              ),
            )
            if (n.dur <= 0.125)
              parts.push(
                up ? (
                  <path key={key()} className={c.st} d={`M${String(cxn + 4.3)} ${String(y - 25)}q6 6 3 14`} fill="none" />
                ) : (
                  <path key={key()} className={c.st} d={`M${String(cxn - 4.3)} ${String(y + 25)}q-6-6-3-14`} fill="none" />
                ),
              )
          }
        }
        px += nw
      }
      x += w
      const bx = x - 1
      if (bar.end === ':|')
        parts.push(
          <line key={key()} className={c.st} x1={bx - 2} x2={bx - 2} y1={TOP} y2={BOT} style={{ strokeWidth: 2.6 }} />,
          <line key={key()} className={c.st} x1={bx - 7} x2={bx - 7} y1={TOP} y2={BOT} />,
          <circle key={key()} className={c.nt} cx={bx - 12} cy={TOP + 12} r={1.6} />,
          <circle key={key()} className={c.nt} cx={bx - 12} cy={TOP + 20} r={1.6} />,
        )
      else if (bar.end === '|]')
        parts.push(
          <line key={key()} className={c.st} x1={bx - 5} x2={bx - 5} y1={TOP} y2={BOT} />,
          <line key={key()} className={c.st} x1={bx - 1} x2={bx - 1} y1={TOP} y2={BOT} style={{ strokeWidth: 3 }} />,
        )
      else parts.push(<line key={key()} className={c.st} x1={bx} x2={bx} y1={TOP} y2={BOT} />)
    }
    out.push(
      <g key={`s${String(si)}`} transform={`translate(0 ${String(si * SYSTEM + 14)})`}>
        {parts}
      </g>,
    )
  })
  const height = systems.length * SYSTEM
  return {
    height,
    svg: (
      <svg viewBox={`0 0 ${String(W)} ${String(height)}`} width={W} height={height} role="img" aria-label={label}>
        {out}
      </svg>
    ),
  }
}

/** Simplified preview of an ABC score (no beams, no key signature): enough to check the melody by eye. */
export function Staff({ src, id }: { src: string; id?: string }) {
  const { t } = useTranslation()
  const [ref, width] = useWidth()
  const p = parseAbc(src)
  return (
    <div ref={ref} id={id} className={c.staff} tabIndex={0} aria-label={t('music.song.abc.staffAria')}>
      {p.bars.length === 0 ? (
        <p className={c.staffEmpty}>{t('music.song.abc.nothing')}</p>
      ) : (
        draw(p, width, t('music.song.abc.staffLabel', { notes: p.notes, bars: p.bars.length })).svg
      )}
    </div>
  )
}
