import { CharactersPage } from './CharactersPage'
import { Navigate, type RouteObject } from 'react-router'
import { CreatePage } from './CreatePage'
import { ImagePage } from './ImagePage'
import { LibraryPage } from './LibraryPage'

/** Everything under /image, plugged into the app routes with one line. */
export const imageRoute: RouteObject = {
  path: 'image',
  element: <ImagePage />,
  children: [
    { path: 'scene', lazy: async () => ({ Component: (await import('./ScenePage')).default }) },
    { path: 'characters', element: <CharactersPage /> },
    { index: true, element: <Navigate to="create" replace /> },
    { path: 'create', element: <CreatePage /> },
    { path: 'library', element: <LibraryPage /> },
  ],
}
