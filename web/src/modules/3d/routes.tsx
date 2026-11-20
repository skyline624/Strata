import { Navigate, type RouteObject } from 'react-router'
import { Model3dLayout } from './Model3dLayout'

/** The 3D module at /3d, plugged into the app routes with one line (three.js loads with the pages). */
export const model3dRoute: RouteObject = {
  path: '3d',
  element: <Model3dLayout />,
  children: [
    { index: true, element: <Navigate to="create" replace /> },
    { path: 'create', lazy: async () => ({ Component: (await import('./Model3dPage')).default }) },
    { path: 'library', lazy: async () => ({ Component: (await import('./ModelLibraryPage')).default }) },
  ],
}
