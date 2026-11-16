import type { CSSProperties } from 'react'
import { hueOf } from '../media/util'
import m from './Music.module.css'

/** Record-sleeve art tinted from a name: stands in for a cover until the playlist has a thumbnail. */
export function Cover({ seed, image }: { seed: string; image?: string | null }) {
  const hue = hueOf(seed)
  const bars = Array.from({ length: 28 }, (_, i) => {
    const v = 0.2 + 0.8 * Math.abs(Math.sin(i * 0.52 + ((hue * (i + 3)) % 7) * 0.45)) * (0.6 + ((i * 37 + hue) % 10) / 25)
    return <rect key={i} x={i * 14 + 2} y={(100 - v * 100).toFixed(1)} width={10} height={(v * 100).toFixed(1)} rx={3} />
  })
  return (
    <span className={m.cover} style={{ '--h': hue } as CSSProperties}>
      <i className={m.disc} />
      <svg className={m.eq} viewBox="0 0 392 100" preserveAspectRatio="none" aria-hidden="true">
        {bars}
      </svg>
      {image && <img className={m.coverImg} src={image} alt="" loading="lazy" />}
    </span>
  )
}
