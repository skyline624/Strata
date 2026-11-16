import { createContext, useCallback, useContext, useMemo, useRef, useState, type ReactNode } from 'react'
import { Icon } from './Icon'
import s from './Toast.module.css'

type ToastTone = 'ok' | 'danger' | 'neutral'
interface ToastItem {
  id: number
  tone: ToastTone
  text: string
}

interface ToastApi {
  show: (text: string, tone?: ToastTone) => void
}

const ToastContext = createContext<ToastApi | null>(null)

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([])
  const nextId = useRef(1)

  const show = useCallback((text: string, tone: ToastTone = 'neutral') => {
    const id = nextId.current++
    setItems((l) => [...l, { id, tone, text }])
    setTimeout(() => {
      setItems((l) => l.filter((t) => t.id !== id))
    }, 6000)
  }, [])

  const api = useMemo(() => ({ show }), [show])

  return (
    <ToastContext value={api}>
      {children}
      <div className={s.region} role="status" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} className={`${s.toast} ${s[t.tone]}`}>
            <Icon name={t.tone === 'danger' ? 'warn' : t.tone === 'ok' ? 'check' : 'info'} />
            <span>{t.text}</span>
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
