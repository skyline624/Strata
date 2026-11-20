import { Navigate, type RouteObject } from 'react-router'
import { AccountsPage } from '../core/admin/AccountsPage'
import { AdminLayout } from '../core/admin/AdminLayout'
import { KeysPage } from '../core/admin/KeysPage'
import { ModelsAdminPage } from '../core/admin/ModelsAdminPage'
import { ModulesPage } from '../core/admin/ModulesPage'
import { ProfilesPage } from '../core/admin/ProfilesPage'
import { DashboardPage } from '../core/dashboard/DashboardPage'
import { IntegrationsPage } from '../core/integrations/IntegrationsPage'
import { LoginPage } from '../core/LoginPage'
import { SetupPage } from '../core/setup/SetupPage'
import { TaskDetailPage } from '../core/tasks/TaskDetailPage'
import { TasksPage } from '../core/tasks/TasksPage'
import { audioRoute } from '../modules/audio/routes'
import { model3dRoute } from '../modules/3d/routes'
import { imageRoute } from '../modules/image/routes'
import { LlmPage } from '../modules/llm/LlmPage'
import { TranslationPage } from '../modules/llm/TranslationPage'
import { musicRoute } from '../modules/music/routes'
import { GroupsPage } from '../modules/media/GroupsPage'
import { OsintPage } from '../modules/osint/OsintPage'
import { searchRoute } from '../modules/search/routes'
import { videoRoute } from '../modules/video/routes'
import { RequireAdmin, RequireAuth } from './Guards'
import { NotFound } from './NotFound'
import { Shell } from './Shell'

export const routes: RouteObject[] = [
  { path: '/login', element: <LoginPage /> },
  { path: '/setup', element: <SetupPage /> },
  {
    element: <RequireAuth />,
    children: [
      {
        element: <Shell />,
        children: [
          { index: true, element: <DashboardPage /> },
          { path: 'tasks', element: <TasksPage /> },
          { path: 'integrations', element: <IntegrationsPage /> },
          { path: 'tasks/:id', element: <TaskDetailPage /> },
          { path: 'llm', element: <LlmPage /> },
          { path: 'llm/translation', element: <TranslationPage /> },
          audioRoute,
          videoRoute,
          imageRoute,
          model3dRoute,
          { path: 'media/groups', element: <GroupsPage /> },
          musicRoute,
          searchRoute,
          { path: 'osint', element: <RequireAdmin />, children: [{ index: true, element: <OsintPage /> }] },
          {
            path: 'admin',
            element: <RequireAdmin />,
            children: [
              {
                element: <AdminLayout />,
                children: [
                  { index: true, element: <Navigate to="accounts" replace /> },
                  { path: 'accounts', element: <AccountsPage /> },
                  { path: 'keys', element: <KeysPage /> },
                  { path: 'profiles', element: <ProfilesPage /> },
                  { path: 'modules', element: <ModulesPage /> },
                  { path: 'models', element: <ModelsAdminPage /> },
                ],
              },
            ],
          },
          { path: '*', element: <NotFound /> },
        ],
      },
    ],
  },
]
