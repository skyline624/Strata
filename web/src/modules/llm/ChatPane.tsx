import { useEffect, useRef, useState, type ChangeEvent, type KeyboardEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import { EmptyState } from '../../ui/EmptyState'
import { SelectField } from '../../ui/Fields'
import { Notice } from '../../ui/Notice'
import { MessageItem } from './MessageItem'
import { MediaPicker } from '../media/MediaPicker'
import {
  useConversation,
  useCreateConversation,
  useLlmModels,
  useSaveMessage,
  useSetConversationModel,
} from './queries'
import { ChatError, streamChat } from './stream'
import type { ReasoningEffort } from './types'
import s from './Llm.module.css'

const MAX_IMAGES = 8
const MAX_IMAGE_BYTES = 20 * 1024 * 1024
const EFFORTS: ReasoningEffort[] = ['off', 'low', 'medium', 'high']
const MODEL_KEY = 'sia.llm.model'
const EFFORT_KEY = 'sia.llm.effort'

function stored(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}

function remember(key: string, value: string): void {
  try {
    localStorage.setItem(key, value)
  } catch {
    /* private mode: the choice just does not last */
  }
}

const readAsDataUrl = (file: File) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      resolve(reader.result as string)
    }
    reader.onerror = () => {
      reject(reader.error ?? new Error('read failed'))
    }
    reader.readAsDataURL(file)
  })

interface ChatPaneProps {
  conversationId: string | null
  /** A first message created the conversation. */
  onCreated: (id: string) => void
}

interface LiveAnswer {
  text: string
  reasoning: string
}

export function ChatPane({ conversationId, onCreated }: ChatPaneProps) {
  const { t } = useTranslation()
  const models = useLlmModels()
  const detail = useConversation(conversationId)
  const create = useCreateConversation()
  const save = useSaveMessage()
  const setConversationModel = useSetConversationModel()

  const [chosenModel, setChosenModel] = useState<string | null>(null)
  const [effort, setEffort] = useState<ReasoningEffort>(() => {
    const value = stored(EFFORT_KEY)
    return EFFORTS.find((e) => e === value) ?? 'off'
  })
  const [draft, setDraft] = useState('')
  const [images, setImages] = useState<string[]>([])
  const [picker, setPicker] = useState(false)
  const [live, setLive] = useState<LiveAnswer | null>(null)
  const [error, setError] = useState<string | null>(null)
  const abort = useRef<AbortController | null>(null)
  const end = useRef<HTMLDivElement>(null)

  const available = models.data?.data ?? []
  const model =
    [chosenModel, detail.data?.model, stored(MODEL_KEY)].find((m) => m && available.some((a) => a.id === m)) ??
    available[0]?.id ??
    ''
  const messages = detail.data?.messages ?? []
  const busy = live !== null

  // Leaving the conversation (or the page) stops its generation; what was written is still saved.
  useEffect(
    () => () => {
      abort.current?.abort()
    },
    [],
  )
  useEffect(() => {
    end.current?.scrollIntoView?.({ block: 'end' })
  }, [messages.length, live])

  const chooseModel = (id: string) => {
    setChosenModel(id)
    remember(MODEL_KEY, id)
    if (conversationId) setConversationModel.mutate({ id: conversationId, model: id })
  }

  const attach = async (event: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.target.files ?? [])
    event.target.value = ''
    if (images.length + files.length > MAX_IMAGES) {
      setError(t('llm.tooManyImages', { max: MAX_IMAGES }))
      return
    }
    const bad = files.find((f) => !f.type.startsWith('image/') || f.size > MAX_IMAGE_BYTES)
    if (bad) {
      setError(t('llm.badImage', { name: bad.name }))
      return
    }
    setError(null)
    const urls = await Promise.all(files.map(readAsDataUrl))
    setImages((current) => [...current, ...urls])
  }

  const send = async () => {
    const text = draft.trim()
    if ((text === '' && images.length === 0) || model === '' || busy) return
    const sentImages = images
    const controller = new AbortController()
    abort.current = controller
    const answer: LiveAnswer = { text: '', reasoning: '' }
    let id = conversationId
    let userSaved = false

    setError(null)
    setDraft('')
    setImages([])
    setLive({ ...answer })
    try {
      if (!id) {
        id = (await create.mutateAsync({ model })).id
        onCreated(id)
      } else if (detail.data?.model !== model) {
        setConversationModel.mutate({ id, model })
      }
      const sent = await save.mutateAsync({ id, message: { role: 'user', content: text, images: sentImages } })
      userSaved = true
      await streamChat(
        { model, history: [...messages, sent], effort, signal: controller.signal },
        {
          onText: (delta) => {
            answer.text += delta
            setLive({ ...answer })
          },
          onReasoning: (delta) => {
            answer.reasoning += delta
            setLive({ ...answer })
          },
        },
      )
    } catch (e) {
      if ((e as { name?: string }).name !== 'AbortError') {
        setError(t('llm.failed', { message: e instanceof ChatError ? e.message : t('common.brainUnreachable') }))
      }
      if (!userSaved) {
        setDraft(text)
        setImages(sentImages)
      }
    } finally {
      abort.current = null
      if (id && userSaved && (answer.text !== '' || answer.reasoning !== '')) {
        await save
          .mutateAsync({
            id,
            message: { role: 'assistant', content: answer.text, ...(answer.reasoning ? { reasoning: answer.reasoning } : {}) },
            // The saved answer takes the place of the live one without both showing.
            onCached: () => {
              setLive(null)
            },
          })
          .catch(() => {
            setError(t('llm.saveFailed'))
          })
      }
      setLive(null)
    }
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      void send()
    }
  }

  return (
    <section className={s.chat} aria-label={t('llm.title')}>
      <div className={s.toolbar}>
        <SelectField
          label={t('llm.model')}
          value={model}
          disabled={available.length === 0 || busy}
          onChange={(e) => {
            chooseModel(e.target.value)
          }}
        >
          {available.length === 0 && <option value="">{t('llm.noModels')}</option>}
          {available.map((m) => (
            <option key={m.id} value={m.id}>
              {m.id}
            </option>
          ))}
        </SelectField>
        <SelectField
          label={t('llm.effort')}
          value={effort}
          disabled={busy}
          onChange={(e) => {
            const value = e.target.value as ReasoningEffort
            setEffort(value)
            remember(EFFORT_KEY, value)
          }}
        >
          {EFFORTS.map((e) => (
            <option key={e} value={e}>
              {t(`llm.efforts.${e}`)}
            </option>
          ))}
        </SelectField>
      </div>

      {models.isError ? (
        <Notice tone="danger" alert>
          {t('llm.modelsFailed')}
        </Notice>
      ) : (
        models.isSuccess &&
        available.length === 0 && (
          <Notice tone="warn" title={t('llm.noModels')}>
            {t('llm.noModelsHelp')}
          </Notice>
        )
      )}

      <div className={s.messages} role="log" aria-live="polite" aria-label={t('llm.messages')}>
        {messages.length === 0 && !busy ? (
          <EmptyState icon="chat" title={t('llm.empty')}>
            {t('llm.emptyHelp')}
          </EmptyState>
        ) : (
          messages.map((m) => m.role === 'system' ? null : (
            <MessageItem key={m.id} author={m.role} content={m.content} reasoning={m.reasoning} images={m.images} />
          ))
        )}
        {live && <MessageItem author="assistant" content={live.text} reasoning={live.reasoning} live />}
        <div ref={end} />
      </div>

      {error && (
        <Notice tone="danger" alert>
          {error}
        </Notice>
      )}

      <form
        className={s.composer}
        onSubmit={(e) => {
          e.preventDefault()
          void send()
        }}
      >
        {images.length > 0 && (
          <ul className={s.thumbs}>
            {images.map((src, i) => (
              <li key={i} className={s.pending}>
                <img src={src} alt={t('llm.attachment', { n: i + 1 })} className={s.thumb} />
                <button
                  type="button"
                  className={s.removeImage}
                  aria-label={t('llm.removeImage', { n: i + 1 })}
                  onClick={() => {
                    setImages((current) => current.filter((_, j) => j !== i))
                  }}
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
        )}
        <label className={s.srOnly} htmlFor="llm-draft">
          {t('llm.message')}
        </label>
        {messages.some(m => m.role === 'system') && <>
          {messages.length === 1 && <p>{t('promptGuide.start')}</p>}
          <Button type="button" disabled={busy || images.length >= MAX_IMAGES} onClick={() => setPicker(true)}>{t('promptGuide.reference')}</Button>
          <MediaPicker open={picker} onClose={() => setPicker(false)} kind="image" title={t('promptGuide.reference')} onPick={item => {
            setPicker(false)
            if (item.bytes > MAX_IMAGE_BYTES) { setError(t('llm.badImage', { name: item.originalName })); return }
            void fetch(item.url).then(async res => {
              if (!res.ok) throw new Error(String(res.status))
              const blob = await res.blob()
              if (!blob.type.startsWith('image/') || blob.size > MAX_IMAGE_BYTES) throw new Error('image')
              const url = await readAsDataUrl(new File([blob], item.originalName ?? 'reference', { type: blob.type }))
              setImages(current => current.length < MAX_IMAGES ? [...current, url] : current)
            }).catch(() => setError(t('llm.badImage', { name: item.originalName })))
          }} />
        </>}
        <textarea
          id="llm-draft"
          className={s.draft}
          rows={3}
          value={draft}
          placeholder={t('llm.placeholder')}
          disabled={busy}
          onChange={(e) => {
            setDraft(e.target.value)
          }}
          onKeyDown={onKeyDown}
        />
        <div className={s.actions}>
          <label className={s.attach}>
            <span>{t('llm.attach')}</span>
            <input
              type="file"
              accept="image/*"
              multiple
              className={s.srOnly}
              disabled={busy}
              onChange={(e) => void attach(e)}
            />
          </label>
          {busy ? (
            <Button
              variant="danger"
              icon="x"
              onClick={() => {
                abort.current?.abort()
              }}
            >
              {t('llm.stop')}
            </Button>
          ) : (
            <Button type="submit" variant="primary" disabled={model === '' || (draft.trim() === '' && images.length === 0)}>
              {t('llm.send')}
            </Button>
          )}
        </div>
      </form>
    </section>
  )
}
