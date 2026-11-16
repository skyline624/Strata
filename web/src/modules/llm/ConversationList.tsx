import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import { Dialog } from '../../ui/Dialog'
import { Icon } from '../../ui/Icon'
import { Skeleton } from '../../ui/Skeleton'
import { useConversations, useDeleteConversation } from './queries'
import type { Conversation } from './types'
import s from './Llm.module.css'

interface ConversationListProps {
  activeId: string | null
  onSelect: (id: string | null) => void
}

export function ConversationList({ activeId, onSelect }: ConversationListProps) {
  const { t } = useTranslation()
  const conversations = useConversations()
  const remove = useDeleteConversation()
  const [doomed, setDoomed] = useState<Conversation | null>(null)
  const nameOf = (c: Conversation) => c.title || t('llm.untitled')

  return (
    <aside className={s.list} aria-label={t('llm.conversations')}>
      <Button variant="primary" icon="plus" onClick={() => { onSelect(null) }}>
        {t('llm.new')}
      </Button>
      {conversations.isPending ? (
        <div role="status" aria-busy="true" aria-label={t('common.loading')}>
          <Skeleton height="2.25rem" />
        </div>
      ) : conversations.isError ? (
        <p className={s.muted} role="alert">
          {t('llm.listFailed')}
        </p>
      ) : conversations.data.length === 0 ? (
        <p className={s.muted}>{t('llm.noConversations')}</p>
      ) : (
        <ul className={s.items}>
          {conversations.data.map((c) => (
            <li key={c.id} className={c.id === activeId ? `${s.item} ${s.active}` : s.item}>
              <button
                type="button"
                className={s.itemOpen}
                aria-current={c.id === activeId ? 'true' : undefined}
                onClick={() => { onSelect(c.id) }}
              >
                {nameOf(c)}
              </button>
              <button
                type="button"
                className={s.itemDelete}
                aria-label={t('llm.deleteAria', { title: nameOf(c) })}
                onClick={() => { setDoomed(c) }}
              >
                <Icon name="trash" size={16} />
              </button>
            </li>
          ))}
        </ul>
      )}

      <Dialog
        open={doomed !== null}
        onClose={() => { setDoomed(null) }}
        title={t('llm.deleteTitle')}
        footer={
          <>
            <Button onClick={() => { setDoomed(null) }}>{t('common.cancel')}</Button>
            <Button
              variant="danger"
              loading={remove.isPending}
              onClick={() => {
                if (!doomed) return
                remove.mutate(doomed.id, {
                  onSuccess: () => {
                    if (doomed.id === activeId) onSelect(null)
                    setDoomed(null)
                  },
                })
              }}
            >
              {t('llm.deleteConfirm')}
            </Button>
          </>
        }
      >
        <p>{t('llm.deleteBody', { title: doomed ? nameOf(doomed) : '' })}</p>
      </Dialog>
    </aside>
  )
}
