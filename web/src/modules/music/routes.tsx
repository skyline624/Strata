import { ListenPage } from './ListenPage'
import { Navigate, type RouteObject } from 'react-router'
import { NewPlaylistPage } from './NewPlaylistPage'
import { PlaylistPage } from './PlaylistPage'
import { PlaylistsPage } from './PlaylistsPage'
import { SongCreatePage } from './SongCreatePage'

/** Everything under /music, plugged into the app routes with one line. */
export const musicRoute: RouteObject = {
  path: 'music',
  children: [
    { path: 'listen', element: <ListenPage /> },
    { index: true, element: <Navigate to="playlists" replace /> },
    { path: 'playlists', element: <PlaylistsPage /> },
    { path: 'playlists/new', element: <NewPlaylistPage /> },
    { path: 'playlists/:id', element: <PlaylistPage /> },
    { path: 'create', element: <SongCreatePage /> },
  ],
}
