import { useId, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Icon } from '../../ui/Icon'
import s from './Llm.module.css'

interface MessageItemProps {
  author: 'user' | 'assistant'
  content: string
  reasoning?: string | null | undefined
  images?: string[]
  /** The answer is still being written. */
  live?: boolean
}

export function MessageItem({ author, content, reasoning, images = [], live = false }: MessageItemProps) {
  const { t } = useTranslation()
  return (
    <article className={`${s.message} ${author === 'user' ? s.fromUser : s.fromModel}`} aria-label={t(`llm.role.${author}`)}>
      <p className={s.who}>{t(`llm.role.${author}`)}</p>
      {images.length > 0 && (
        <ul className={s.thumbs}>
          {images.map((src, i) => (
            <li key={i}>
              <img src={src} alt={t('llm.attachment', { n: i + 1 })} className={s.thumb} />
            </li>
          ))}
        </ul>
      )}
      {reasoning && <Reasoning text={reasoning} streaming={live && content === ''} />}
      {content !== '' && <div className={s.text}>{content}</div>}
      {live && content === '' && !reasoning && <p className={s.wait}>{t('llm.waiting')}</p>}
    </article>
  )
}

/** The model's thinking, folded away once the answer starts; the reader can open it. */
function Reasoning({ text, streaming }: { text: string; streaming: boolean }) {
  const { t } = useTranslation()
  const [opened, setOpened] = useState<boolean | null>(null)
  const open = opened ?? streaming
  const bodyId = useId()
  return (
    <div className={s.reasoning}>
      <button
        type="button"
        className={s.reasoningToggle}
        aria-expanded={open}
        aria-controls={bodyId}
        onClick={() => {
          setOpened(!open)
        }}
      >
        <Icon name="chevron" size={14} className={open ? s.chevronOpen : undefined} />
        {streaming ? t('llm.thinking') : t('llm.reasoning')}
      </button>
      <div id={bodyId} className={s.reasoningBody} hidden={!open}>
        {text}
      </div>
    </div>
  )
}
