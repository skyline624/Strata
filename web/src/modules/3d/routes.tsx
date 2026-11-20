import type { RouteObject } from 'react-router'

/** The 3D module at /3d, plugged into the app routes with one line (three.js loads with the page). */
export const model3dRoute: RouteObject = {
  path: '3d',
  lazy: async () => ({ Component: (await import('./Model3dPage')).default }),
}
