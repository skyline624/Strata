import {
  QueryCache,
  QueryClient,
  useMutation,
  useQuery,
  useQueryClient,
  type QueryKey,
} from '@tanstack/react-query'
import { useCallback } from 'react'
import { api, ApiError, resetCsrf } from './client'
import { useEventStream } from './sse'
import type {
  Account,
  ApiKeyInfo,
  CreateAccountRequest,
  CreatedKey,
  CreateKeyRequest,
  CreateProfileRequest,
  Credentials,
  EngineManifestInfo,
  HostInfo,
  Me,
  ModelInfo,
  ModelsResponse,
  ModuleInfo,
  Profile,
  SchedulerSettings,
  SchedulerSnapshot,
  SelftestResult,
  SetupState,
  TaskInfo,
} from './types'

export const keys = {
  setup: ['setup'] as const,
  me: ['me'] as const,
  host: ['host'] as const,
  engines: ['engines'] as const,
  modules: ['modules'] as const,
  models: ['models'] as const,
  profiles: ['profiles'] as const,
  accounts: ['accounts'] as const,
  keys: ['keys'] as const,
  scheduler: ['scheduler'] as const,
  schedulerSettings: ['scheduler-settings'] as const,
  tasks: ['tasks'] as const,
  task: (id: string) => ['tasks', id] as const,
}

export function createQueryClient(): QueryClient {
  const client: QueryClient = new QueryClient({
    queryCache: new QueryCache({
      onError: (error, query) => {
        // Session expired while on a page: let the auth guard send us to /login.
        if (error instanceof ApiError && error.status === 401 && query.queryKey[0] !== 'me') {
          client.setQueryData(keys.me, null)
        }
      },
    }),
    defaultOptions: {
      queries: {
        retry: (count, error) => !(error instanceof ApiError && error.status < 500) && count < 2,
        refetchOnWindowFocus: false,
        staleTime: 5_000,
      },
    },
  })
  return client
}

// ---- Auth & setup ----

export const useSetupState = () =>
  useQuery({ queryKey: keys.setup, queryFn: () => api<SetupState>('/api/setup/state'), staleTime: 0 })

/** Current account, or null when signed out. */
export const useMe = () =>
  useQuery({
    queryKey: keys.me,
    queryFn: async () => {
      try {
        return await api<Me>('/api/auth/me')
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) return null
        throw e
      }
    },
    staleTime: 60_000,
  })

export function useLogin() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (c: Credentials) => api<Account>('/api/auth/login', { method: 'POST', body: c }),
    onSuccess: (account) => {
      resetCsrf()
      qc.setQueryData(keys.me, account)
    },
  })
}

export function useLogout() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: () => api<void>('/api/auth/logout', { method: 'POST' }),
    onSettled: () => {
      resetCsrf()
      qc.clear()
      qc.setQueryData(keys.me, null)
    },
  })
}

export function useCreateAdmin() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (c: Credentials) => {
      await api<void>('/api/setup/admin', { method: 'POST', body: c })
      resetCsrf()
      // Sign in right away so the wizard can go on with admin rights.
      return api<Account>('/api/auth/login', { method: 'POST', body: c })
    },
    onSuccess: async (account) => {
      qc.setQueryData(keys.me, account)
      await qc.invalidateQueries({ queryKey: keys.setup })
    },
  })
}

// ---- Host, engines, scheduler ----

export const useHost = (refetchMs?: number) =>
  useQuery({
    queryKey: keys.host,
    queryFn: () => api<HostInfo>('/api/host'),
    staleTime: 0,
    ...(refetchMs ? { refetchInterval: refetchMs } : {}),
  })

export const useEngines = () =>
  useQuery({ queryKey: keys.engines, queryFn: () => api<EngineManifestInfo[]>('/api/engines') })

export const useScheduler = () =>
  useQuery({ queryKey: keys.scheduler, queryFn: () => api<SchedulerSnapshot>('/api/scheduler') })

/** Scheduler snapshot kept fresh by the SSE stream. Returns the stream status. */
export function useSchedulerLive() {
  const qc = useQueryClient()
  const onData = useCallback(
    (s: SchedulerSnapshot) => {
      qc.setQueryData(keys.scheduler, s)
    },
    [qc],
  )
  return useEventStream<SchedulerSnapshot>('/api/scheduler/events', onData)
}

export const useSchedulerSettings = () =>
  useQuery({ queryKey: keys.schedulerSettings, queryFn: () => api<SchedulerSettings>('/api/scheduler/settings') })

export function useSetSchedulerSettings() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (settings: SchedulerSettings) =>
      api<SchedulerSettings>('/api/scheduler/settings', { method: 'PUT', body: settings }),
    onSuccess: (data) => {
      qc.setQueryData(keys.schedulerSettings, data)
    },
  })
}

/** Unloads an idle engine (the brain answers 409 when it has a request). The next snapshot shows the result. */
export const useStopInstance = () =>
  useInvalidating(
    (id: string) => api<void>(`/api/scheduler/instances/${id}/stop`, { method: 'POST' }),
    keys.scheduler,
  )

// ---- Modules, profiles ----

export const useModules = () =>
  useQuery({ queryKey: keys.modules, queryFn: () => api<ModuleInfo[]>('/api/modules') })

export function useSetModules() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (enabled: string[]) =>
      api<ModuleInfo[]>('/api/modules', { method: 'PUT', body: { enabled } }),
    onSuccess: (data) => {
      qc.setQueryData(keys.modules, data)
    },
  })
}

export const useProfiles = () =>
  useQuery({ queryKey: keys.profiles, queryFn: () => api<Profile[]>('/api/profiles') })

function useInvalidating<TArg, TRes = unknown>(
  fn: (arg: TArg) => Promise<TRes>,
  ...invalidate: QueryKey[]
) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: fn,
    onSuccess: async () => {
      await Promise.all(invalidate.map((queryKey) => qc.invalidateQueries({ queryKey })))
    },
  })
}

export const useCreateProfile = () =>
  useInvalidating(
    (p: CreateProfileRequest) => api<Profile>('/api/profiles', { method: 'POST', body: p }),
    keys.profiles,
  )

export const useDeleteProfile = () =>
  useInvalidating(
    (name: string) => api<void>(`/api/profiles/${encodeURIComponent(name)}`, { method: 'DELETE' }),
    keys.profiles,
  )

export const useActivateProfile = () =>
  useInvalidating(
    (name: string) =>
      api<void>(`/api/profiles/${encodeURIComponent(name)}/activate`, { method: 'POST' }),
    keys.profiles,
    keys.scheduler,
  )

// ---- Accounts, keys ----

export const useAccounts = () =>
  useQuery({ queryKey: keys.accounts, queryFn: () => api<Account[]>('/api/accounts') })

export const useCreateAccount = () =>
  useInvalidating(
    (a: CreateAccountRequest) => api<Account>('/api/accounts', { method: 'POST', body: a }),
    keys.accounts,
  )

export const useDisableAccount = () =>
  useInvalidating(
    (id: string) => api<Account>(`/api/accounts/${id}`, { method: 'PUT', body: { disabled: true } }),
    keys.accounts,
  )

export const useApiKeys = () =>
  useQuery({ queryKey: keys.keys, queryFn: () => api<ApiKeyInfo[]>('/api/keys') })

export const useCreateKey = () =>
  useInvalidating(
    (k: CreateKeyRequest) => api<CreatedKey>('/api/keys', { method: 'POST', body: k }),
    keys.keys,
  )

export const useRevokeKey = () =>
  useInvalidating((id: string) => api<void>(`/api/keys/${id}`, { method: 'DELETE' }), keys.keys)

// ---- Models ----

export const useModels = () =>
  useQuery({ queryKey: keys.models, queryFn: () => api<ModelsResponse>('/api/models'), staleTime: 0 })

const modelPath = (m: Pick<ModelInfo, 'engineId' | 'modelId'>) =>
  `/api/models/${encodeURIComponent(m.engineId)}/${encodeURIComponent(m.modelId)}`

export const modelEventsUrl = (m: Pick<ModelInfo, 'engineId' | 'modelId'>) => `${modelPath(m)}/events`

export const useAcceptLicense = () =>
  useInvalidating(
    (m: Pick<ModelInfo, 'engineId' | 'modelId'>) =>
      api<void>(`${modelPath(m)}/accept-license`, { method: 'POST' }),
    keys.models,
  )

export const useDownloadModel = () =>
  useInvalidating(
    (m: Pick<ModelInfo, 'engineId' | 'modelId'>) =>
      api<void>(`${modelPath(m)}/download`, { method: 'POST' }),
    keys.models,
  )

/** Patch one model in the cached list from a progress event. */
export function useModelPatch() {
  const qc = useQueryClient()
  return useCallback(
    (m: ModelInfo) => {
      qc.setQueryData<ModelsResponse>(keys.models, (old) =>
        old
          ? {
              ...old,
              items: old.items.map((x) =>
                x.engineId === m.engineId && x.modelId === m.modelId ? m : x,
              ),
            }
          : old,
      )
    },
    [qc],
  )
}

// ---- Tasks ----

export const useTasks = () =>
  useQuery({ queryKey: keys.tasks, queryFn: () => api<TaskInfo[]>('/api/tasks'), refetchInterval: 10_000 })

export const useTask = (id: string) =>
  useQuery({ queryKey: keys.task(id), queryFn: () => api<TaskInfo>(`/api/tasks/${id}`) })

export function useTaskLive(id: string, active: boolean) {
  const qc = useQueryClient()
  const onData = useCallback(
    (t: TaskInfo) => {
      qc.setQueryData(keys.task(id), t)
    },
    [qc, id],
  )
  return useEventStream<TaskInfo>(active ? `/api/tasks/${id}/events` : null, onData)
}

export const useCancelTask = () =>
  useInvalidating(
    (id: string) => api<void>(`/api/tasks/${id}/cancel`, { method: 'POST' }),
    keys.tasks,
  )

// ---- Engine install ----

/** Starts the install of an engine from its release artifact; the answer names the task to follow. */
export const useInstallEngine = () =>
  useMutation({
    mutationFn: (engineId: string) =>
      api<{ taskId: string }>(`/api/engines/${encodeURIComponent(engineId)}/install`, { method: 'POST', body: {} }),
  })

/** Polls an install task until it ends, then refreshes the engine list. */
export function useInstallTask(taskId: string | undefined) {
  const qc = useQueryClient()
  return useQuery({
    queryKey: ['install', taskId ?? ''],
    enabled: taskId !== undefined,
    queryFn: async () => {
      const task = await api<TaskInfo>(`/api/tasks/${taskId ?? ''}`)
      if (task.state === 'Succeeded') await qc.invalidateQueries({ queryKey: keys.engines })
      return task
    },
    refetchInterval: (q) => (q.state.data && ['Succeeded', 'Failed', 'Cancelled'].includes(q.state.data.state) ? false : 1500),
  })
}

// ---- Selftest ----

export const useSelftest = () =>
  useMutation({
    mutationFn: (moduleId: string) =>
      api<SelftestResult>(`/api/modules/${encodeURIComponent(moduleId)}/selftest`, { method: 'POST' }),
  })
