import { useTranslation } from 'react-i18next'
import { useToast } from '../../ui/Toast'

/** Copies to the clipboard and says so (or says the browser refused). */
export function useCopy() {
  const { t } = useTranslation()
  const toast = useToast()
  return (text: string, done: string) => {
    ;(navigator.clipboard?.writeText(text) ?? Promise.reject(new Error('no clipboard'))).then(
      () => {
        toast.show(done, 'ok')
      },
      () => {
        toast.show(t('search.copyFailed'), 'danger')
      },
    )
  }
}
