import { Navigate, type RouteObject } from 'react-router'
import { AudioPage } from './AudioPage'
import { PersonsPage } from './PersonsPage'
import { SpeechPage } from './SpeechPage'
import { TranscriptionDetailPage } from './TranscriptionDetailPage'
import { TranscriptionsPage } from './TranscriptionsPage'
import { VoicesPage } from './VoicesPage'

/** Everything under /audio, plugged into the app routes with one line. */
export const audioRoute: RouteObject = {
  path: 'audio',
  element: <AudioPage />,
  children: [
    { index: true, element: <Navigate to="transcriptions" replace /> },
    { path: 'transcriptions', element: <TranscriptionsPage /> },
    { path: 'transcriptions/:id', element: <TranscriptionDetailPage /> },
    { path: 'persons', element: <PersonsPage /> },
    { path: 'voices', element: <VoicesPage /> },
    { path: 'speech', element: <SpeechPage /> },
  ],
}
