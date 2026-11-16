import { useCallback } from 'react'
import { useTranslation } from 'react-i18next'
import { useToast } from '../../ui/Toast'

/** Copies a text and says so (or says the browser refused). `what` is the already translated name of the text. */
export function useCopy(): (text: string, what: string) => void {
  const { t } = useTranslation()
  const toast = useToast()
  return useCallback(
    (text, what) => {
      void (async () => {
        try {
          await navigator.clipboard.writeText(text)
          toast.show(t('music.copied', { what }), 'ok')
        } catch {
          toast.show(t('music.copyFailed', { what }), 'danger')
        }
      })()
    },
    [t, toast],
  )
}
