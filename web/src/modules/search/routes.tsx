import { Navigate, type RouteObject } from 'react-router'
import { AskPage } from './AskPage'
import { HistoryPage } from './HistoryPage'
import { RawPage } from './RawPage'
import { ReadPage } from './ReadPage'
import { ResearchPage } from './ResearchPage'
import { SearchPage } from './SearchPage'
import { SettingsPage } from './SettingsPage'

/** Everything under /search, plugged into the app routes with one line. */
export const searchRoute: RouteObject = {
  path: 'search',
  element: <SearchPage />,
  children: [
    { index: true, element: <Navigate to="ask" replace /> },
    { path: 'ask', element: <AskPage /> },
    { path: 'ask/:id', element: <ResearchPage /> },
    { path: 'history', element: <HistoryPage /> },
    { path: 'raw', element: <RawPage /> },
    { path: 'read', element: <ReadPage /> },
    { path: 'settings', element: <SettingsPage /> },
  ],
}
