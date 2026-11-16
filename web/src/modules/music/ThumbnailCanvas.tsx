import { useEffect, useRef, useState } from 'react'
import m from './Music.module.css'

const THUMB_W = 1280
const THUMB_H = 720
const MARGIN_X = 90
const MARGIN_Y = 56
const MAX_TITLE = 150
const MIN_SIZE = 12

interface ThumbSpec {
  title: string
  subtitle: string
  color: string
  position: 'top' | 'center' | 'bottom'
}

const face = (size: number) => `${String(size)}px Audiowide, 'Hanken Grotesk Variable', sans-serif`

/** Widest line of the cut that makes the two lines most even. */
function twoLines(ctx: CanvasRenderingContext2D, words: string[], size: number): string[] {
  ctx.font = face(size)
  let best: string[] = [words.join(' ')]
  let bestWidth = Infinity
  for (let cut = 1; cut < words.length; cut++) {
    const lines = [words.slice(0, cut).join(' '), words.slice(cut).join(' ')]
    const width = Math.max(...lines.map((l) => ctx.measureText(l).width))
    if (width < bestWidth) {
      bestWidth = width
      best = lines
    }
  }
  return best
}

/** The biggest title that fits on one or two lines (one line wins unless it is much smaller): same rule as the brain. */
function titleLayout(ctx: CanvasRenderingContext2D, title: string, maxWidth: number): { lines: string[]; size: number } {
  const words = title.split(' ').filter(Boolean)
  const fit = (two: boolean) => {
    for (let size = MAX_TITLE; size >= MIN_SIZE; size -= 2) {
      const lines = two && words.length > 1 ? twoLines(ctx, words, size) : [title]
      ctx.font = face(size)
      if (Math.max(...lines.map((l) => ctx.measureText(l).width)) <= maxWidth) return { lines, size }
    }
    return null
  }
  const one = fit(false)
  const two = words.length > 1 ? fit(true) : null
  return one && (!two || one.size >= 0.75 * two.size) ? one : (two ?? one ?? { lines: [title], size: MIN_SIZE })
}

const capHeight = (ctx: CanvasRenderingContext2D, size: number) => {
  ctx.font = face(size)
  return Math.round(ctx.measureText('H').actualBoundingBoxAscent || size * 0.72)
}

/**
 * Draws the thumbnail the way the brain does (ThumbnailRenderer.cs): the image cropped to fill, a dark veil on the side of
 * the text, a neon halo, the title in Audiowide capitals (white, dark outline), a smaller subtitle. Only a preview:
 * the file to upload is the one the brain renders.
 */
function drawThumbnail(ctx: CanvasRenderingContext2D, image: CanvasImageSource | null, imageSize: { w: number; h: number } | null, spec: ThumbSpec): void {
  ctx.clearRect(0, 0, THUMB_W, THUMB_H)
  const base = ctx.createLinearGradient(0, 0, THUMB_W, THUMB_H)
  base.addColorStop(0, '#2b2650')
  base.addColorStop(1, '#14112b')
  ctx.fillStyle = base
  ctx.fillRect(0, 0, THUMB_W, THUMB_H)
  if (image && imageSize) {
    const scale = Math.max(THUMB_W / imageSize.w, THUMB_H / imageSize.h)
    const cw = THUMB_W / scale
    const ch = THUMB_H / scale
    ctx.drawImage(image, (imageSize.w - cw) / 2, (imageSize.h - ch) / 2, cw, ch, 0, 0, THUMB_W, THUMB_H)
  }

  // Veil: full on the side of the text, melting into the image (smoothstep).
  const veil = ctx.createLinearGradient(0, 0, 0, THUMB_H)
  for (let i = 0; i <= 24; i++) {
    const y = i / 24
    const raw = spec.position === 'bottom' ? (y - 0.3) / 0.55 : spec.position === 'top' ? (0.7 - y) / 0.55 : 1 - Math.abs(y - 0.5) / 0.32
    const c = Math.min(1, Math.max(0, raw))
    veil.addColorStop(y, `rgba(6,4,16,${String((c * c * (3 - 2 * c) * 0.78).toFixed(3))})`)
  }
  ctx.fillStyle = veil
  ctx.fillRect(0, 0, THUMB_W, THUMB_H)

  const title = spec.title.trim().toUpperCase()
  if (!title) return
  const { lines, size } = titleLayout(ctx, title, THUMB_W - 2 * MARGIN_X)
  const cap = capHeight(ctx, size)
  const leading = Math.round(cap * 0.3)
  let block = lines.length * cap + (lines.length - 1) * leading
  const sub = spec.subtitle.trim()
  let subSize = 0
  let gap = 0
  let subCap = 0
  if (sub) {
    subSize = Math.max(24, Math.round(size * 0.32))
    ctx.font = face(subSize)
    while (subSize > MIN_SIZE && ctx.measureText(sub).width > THUMB_W - 2 * MARGIN_X) {
      subSize--
      ctx.font = face(subSize)
    }
    gap = Math.round(cap * 0.45)
    subCap = capHeight(ctx, subSize)
    block += gap + subCap
  }
  let y = spec.position === 'top' ? MARGIN_Y : spec.position === 'center' ? (THUMB_H - block) / 2 : THUMB_H - MARGIN_Y - block
  const texts: { text: string; size: number; baseline: number }[] = []
  for (const line of lines) {
    y += cap
    texts.push({ text: line, size, baseline: y })
    y += leading
  }
  if (sub) texts.push({ text: sub, size: subSize, baseline: y - leading + gap + subCap })

  ctx.textAlign = 'center'
  ctx.textBaseline = 'alphabetic'
  ctx.lineJoin = 'round'
  // Halo: the glyphs are drawn off the canvas and only their blurred shadow lands on it (two scales, the wide one twice).
  const OFF = 4000
  for (const blur of [Math.max(8, size * 0.18), Math.max(8, size * 0.18), Math.max(3, size * 0.06)]) {
    ctx.save()
    ctx.shadowColor = spec.color
    ctx.shadowBlur = blur * 2
    ctx.shadowOffsetX = OFF
    ctx.fillStyle = spec.color
    for (const x of texts) {
      ctx.font = face(x.size)
      ctx.fillText(x.text, THUMB_W / 2 - OFF, x.baseline)
    }
    ctx.restore()
  }
  for (const x of texts) {
    ctx.font = face(x.size)
    ctx.lineWidth = 2 * Math.max(3, Math.round(x.size / 12))
    ctx.strokeStyle = '#0c081c'
    ctx.strokeText(x.text, THUMB_W / 2, x.baseline)
    ctx.fillStyle = '#fff'
    ctx.fillText(x.text, THUMB_W / 2, x.baseline)
  }
}

interface Props extends ThumbSpec {
  /** Picture to put behind (any image URL: the thumbnail of the background file). */
  imageUrl: string | null
  label: string
}

/** Live preview of the thumbnail, drawn on a canvas as the fields change. */
export function ThumbnailCanvas({ imageUrl, label, title, subtitle, color, position }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [image, setImage] = useState<{ el: HTMLImageElement; w: number; h: number } | null>(null)
  const [fontReady, setFontReady] = useState(false)

  useEffect(() => {
    // The font loads on first use: draw again once it is there.
    let live = true
    const ready = () => {
      if (live) setFontReady(true)
    }
    void (document.fonts?.load(face(40)) ?? Promise.resolve()).then(ready, ready)
    return () => {
      live = false
    }
  }, [])

  useEffect(() => {
    if (!imageUrl) return
    let live = true
    const el = new Image()
    el.onload = () => {
      if (live) setImage({ el, w: el.naturalWidth, h: el.naturalHeight })
    }
    el.src = imageUrl
    return () => {
      live = false
    }
  }, [imageUrl])

  useEffect(() => {
    const ctx = canvas.current?.getContext('2d')
    if (ctx) drawThumbnail(ctx, imageUrl && image ? image.el : null, imageUrl && image ? image : null, { title, subtitle, color, position })
  }, [image, imageUrl, title, subtitle, color, position, fontReady])

  return <canvas ref={canvas} className={m.thumb} width={THUMB_W} height={THUMB_H} role="img" aria-label={label} />
}
