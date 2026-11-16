import { Navigate, type RouteObject } from 'react-router'
import { AccountsPage } from '../core/admin/AccountsPage'
import { AdminLayout } from '../core/admin/AdminLayout'
import { KeysPage } from '../core/admin/KeysPage'
import { ModelsAdminPage } from '../core/admin/ModelsAdminPage'
import { ModulesPage } from '../core/admin/ModulesPage'
import { ProfilesPage } from '../core/admin/ProfilesPage'
import { DashboardPage } from '../core/dashboard/DashboardPage'
import { LoginPage } from '../core/LoginPage'
import { SetupPage } from '../core/setup/SetupPage'
import { TaskDetailPage } from '../core/tasks/TaskDetailPage'
import { TasksPage } from '../core/tasks/TasksPage'
import { AudioPage } from '../modules/audio/AudioPage'
import { LlmPage } from '../modules/llm/LlmPage'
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
          { path: 'tasks/:id', element: <TaskDetailPage /> },
          { path: 'llm', element: <LlmPage /> },
          { path: 'audio', element: <AudioPage /> },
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
