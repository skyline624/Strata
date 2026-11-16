import type { QueryClient } from '@tanstack/react-query'
import { render } from '@testing-library/react'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { createQueryClient } from '../api/queries'
import { AppProviders } from '../app/providers'
import { routes } from '../app/routes'
import { db } from '../mocks/db'

/** Sign in as an administrator without going through the form. */
export function signInAsAdmin(): void {
  const admin = { id: 'a1', userName: 'ada', role: 'Admin' as const, createdAt: new Date().toISOString() }
  db.accounts.push({ ...admin, password: 'correct horse battery' })
  db.session = admin
}

export function renderApp(path: string, client: QueryClient = createQueryClient()) {
  const router = createMemoryRouter(routes, { initialEntries: [path] })
  const view = render(
    <AppProviders client={client}>
      <RouterProvider router={router} />
    </AppProviders>,
  )
  return { ...view, router, client }
}
