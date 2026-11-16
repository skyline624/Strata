import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Dialog } from '../../ui/Dialog'
import { Notice } from '../../ui/Notice'

export interface Confirm {
  title: string
  body: string
  label: string
  run: () => Promise<unknown>
}

/** Destructive-action confirmation; stays open and shows the error when the call fails. */
export function ConfirmDialog({ target, onClose }: { target: Confirm | null; onClose: () => void }) {
  const { t } = useTranslation()
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const close = () => {
    setError(null)
    onClose()
  }

  const confirm = () => {
    if (!target) return
    setPending(true)
    target
      .run()
      .then(close)
      .catch((e: unknown) => {
        setError(errorMessage(e, t('common.saveFailed')))
      })
      .finally(() => {
        setPending(false)
      })
  }

  return (
    <Dialog
      open={target !== null}
      onClose={close}
      title={target?.title ?? ''}
      footer={
        <>
          <Button variant="ghost" onClick={close}>
            {t('common.cancel')}
          </Button>
          <Button variant="danger" loading={pending} onClick={confirm}>
            {target?.label}
          </Button>
        </>
      }
    >
      {error && (
        <Notice tone="danger" alert>
          {error}
        </Notice>
      )}
      <p>{target?.body}</p>
    </Dialog>
  )
}
