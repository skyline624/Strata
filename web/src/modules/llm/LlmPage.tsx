import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useSearchParams } from 'react-router'
import { PageHeader } from '../../ui/PageHeader'
import { ChatPane } from './ChatPane'
import { ConversationList } from './ConversationList'
import { useCreateConversation } from './queries'
import { Button } from '../../ui/Button'
import { Notice } from '../../ui/Notice'
import s from './Llm.module.css'

/** Chat: the conversations of the signed-in account and one open conversation (`?c=<id>`). */
export function LlmPage() {
  const { t } = useTranslation()
  const [params, setParams] = useSearchParams()
  const activeId = params.get('c')
  const guide = useCreateConversation()
  // A new key resets the pane (draft, live answer). Creating a conversation from the first message must not.
  const [paneKey, setPaneKey] = useState(0)

  const setActive = (id: string | null) => {
    setParams(id ? { c: id } : {}, { replace: true })
  }

  return (
    <>
      <PageHeader title={t('llm.title')} description={t('llm.subtitle')} actions={<>
        <Link to="/llm/translation">{t('translation.title')}</Link>
        <Button loading={guide.isPending} onClick={() => guide.mutate({ guidePrompt: true, title: t('promptGuide.title') }, { onSuccess: created => {
          setPaneKey(k => k + 1)
          setActive(created.id)
        } })}>{t('promptGuide.title')}</Button>
      </>} />
      {guide.isError && <Notice tone="danger" alert>{t('common.saveFailed')}</Notice>}
      <div className={s.layout}>
        <ConversationList
          activeId={activeId}
          onSelect={(id) => {
            setPaneKey((k) => k + 1)
            setActive(id)
          }}
        />
        <ChatPane key={paneKey} conversationId={activeId} onCreated={setActive} />
      </div>
    </>
  )
}
