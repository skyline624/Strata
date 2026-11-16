import type { AudioHTMLAttributes, Ref } from 'react'
import s from './Audio.module.css'

/** Native audio player. Captions do not apply: the transcript is shown as text next to it. */
export function Player(props: AudioHTMLAttributes<HTMLAudioElement> & { ref?: Ref<HTMLAudioElement> }) {
  // oxlint-disable-next-line jsx-a11y/media-has-caption
  return <audio controls className={s.player} {...props} />
}
