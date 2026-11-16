import { QueryClientProvider, type QueryClient } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { I18nextProvider } from 'react-i18next'
import { createQueryClient } from '../api/queries'
import i18n from '../i18n'
import { ToastProvider } from '../ui/Toast'

const defaultClient = createQueryClient()

export function AppProviders({ client = defaultClient, children }: { client?: QueryClient; children: ReactNode }) {
  return (
    <I18nextProvider i18n={i18n}>
      <QueryClientProvider client={client}>
        <ToastProvider>{children}</ToastProvider>
      </QueryClientProvider>
    </I18nextProvider>
  )
}
