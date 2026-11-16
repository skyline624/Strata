import { useState, type CSSProperties, type ReactNode } from 'react'
import { Icon, type IconName } from '../../ui/Icon'
import { thumbnailUrl } from './api'
import { hueOf } from './util'
import s from './Studio.module.css'

/** 16:9 box showing a media thumbnail; a tinted placeholder stands in while it is missing. */
export function MediaThumb({
  mediaId,
  seed,
  ratio,
  failed = false,
  icon = 'film',
  children,
}: {
  mediaId?: string | null | undefined
  /** Stable text the placeholder colour comes from. */
  seed: string
  /** CSS aspect-ratio of the box (default 16 / 9). */
  ratio?: string
  failed?: boolean
  icon?: IconName
  children?: ReactNode
}) {
  const [broken, setBroken] = useState<string | null>(null)
  const show = mediaId && broken !== mediaId && !failed
  return (
    <span className={s.th} style={ratio === 'auto' ? { aspectRatio: 'auto', height: '100%' } : ratio ? { aspectRatio: ratio } : undefined}>
      {failed ? (
        <span className={s.thFail} />
      ) : show ? (
        <img
          className={s.thImg}
          src={thumbnailUrl(mediaId)}
          alt=""
          loading="lazy"
          onError={() => {
            setBroken(mediaId)
          }}
        />
      ) : (
        <span className={s.thFallback} style={{ '--h': hueOf(seed) } as CSSProperties}>
          <Icon name={icon} size={26} />
        </span>
      )}
      {children}
    </span>
  )
}
