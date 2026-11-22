import { GuidedPage } from './GuidedPage'
import { Navigate, type RouteObject } from 'react-router'
import { CreatePage } from './CreatePage'
import { LibraryPage } from './LibraryPage'
import { MontagePage } from './MontagePage'
import { TrainPage } from './TrainPage'
import { VideoPage } from './VideoPage'

/** Everything under /video, plugged into the app routes with one line. */
export const videoRoute: RouteObject = {
  path: 'video',
  element: <VideoPage />,
  children: [
    { path: 'guided', element: <GuidedPage /> },
    { index: true, element: <Navigate to="create" replace /> },
    { path: 'create', element: <CreatePage /> },
    { path: 'library', element: <LibraryPage /> },
    { path: 'montage', element: <MontagePage /> },
    { path: 'train', element: <TrainPage /> },
  ],
}
