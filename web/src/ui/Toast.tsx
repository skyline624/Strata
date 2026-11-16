import { createContext, useCallback, useContext, useMemo, useRef, useState, type ReactNode } from 'react'
import { Icon } from './Icon'
import s from './Toast.module.css'

type ToastTone = 'ok' | 'danger' | 'neutral'
interface ToastItem {
  id: number
  tone: ToastTone
  text: string
  action?: ToastAction
}

/** A button in the toast, for "Undo". */
export interface ToastAction {
  label: string
  run: () => void
}

interface ToastApi {
  show: (text: string, tone?: ToastTone, action?: ToastAction) => void
}

const ToastContext = createContext<ToastApi | null>(null)

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([])
  const nextId = useRef(1)

  const dismiss = useCallback((id: number) => {
    setItems((l) => l.filter((t) => t.id !== id))
  }, [])

  const show = useCallback(
    (text: string, tone: ToastTone = 'neutral', action?: ToastAction) => {
      const id = nextId.current++
      setItems((l) => [...l, { id, tone, text, ...(action ? { action } : {}) }])
      // A toast with a button stays longer: there is something to decide.
      setTimeout(() => {
        dismiss(id)
      }, action ? 10000 : 6000)
    },
    [dismiss],
  )

  const api = useMemo(() => ({ show }), [show])

  return (
    <ToastContext value={api}>
      {children}
      <div className={s.region} role="status" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} className={`${s.toast} ${s[t.tone]}`}>
            <Icon name={t.tone === 'danger' ? 'warn' : t.tone === 'ok' ? 'check' : 'info'} />
            <span>{t.text}</span>
            {t.action && (
              <button
                type="button"
                className={s.action}
                onClick={() => {
                  t.action?.run()
                  dismiss(t.id)
                }}
              >
                {t.action.label}
              </button>
            )}
          </div>
        ))}
      </div>
    </ToastContext>
  )
}

// eslint-disable-next-line react/only-export-components
export function useToast(): ToastApi {
  const ctx = useContext(ToastContext)
  if (!ctx) throw new Error('useToast outside ToastProvider')
  return ctx
}
