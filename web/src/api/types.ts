/**
 * Hand-written from docs/plan-implementation.md and the phase 3 spec.
 * `npm run gen:api` will later generate src/api/schema.d.ts from
 * /openapi/v1.json; this file is then reduced to aliases over it.
 * Shapes marked (assumed) are not pinned by the spec yet.
 */

export interface ProblemDetails {
  type?: string
  title?: string
  status?: number
  detail?: string
  errors?: Record<string, string[]>
}

export type Role = 'Admin' | 'User'
export type Scope = 'llm' | 'audio' | 'mcp' | 'admin'
export const ALL_SCOPES: readonly Scope[] = ['llm', 'audio', 'mcp', 'admin']

export interface SetupState {
  needsAdmin: boolean
}

export interface Account {
  id: string
  userName: string
  role: Role
  createdAt: string
  disabledAt?: string | null
}

export interface Credentials {
  userName: string
  password: string
}

export interface CreateAccountRequest extends Credentials {
  role: Role
}

// ---- Host ----

export interface GpuInfo {
  index: number
  uuid: string
  name: string
  vramTotalMib: number
  vramUsedMib: number
  temperatureC: number
  computeCapability: string
}

export interface HostInfo {
  osDescription: string
  isWsl: boolean
  cpuCores: number
  ramTotalMib: number
  ramAvailableMib: number
  gpus: GpuInfo[]
}

// ---- Engines (manifests) ----

export interface EngineRequirements {
  gpus: { min: number; max: number }
  vramMibPerGpu: number
  hostRamMib: number
  minComputeCapability?: string | null
  startupTimeoutSeconds: number
}

export interface EngineManifestInfo {
  id: string
  module: string
  version: string
  requirements: EngineRequirements
}

export type InstanceState = 'Starting' | 'Ready' | 'Busy' | 'Stopping' | 'Failed' | 'Exited'

// ---- Scheduler ----

export interface EngineInstanceInfo {
  id: string
  engineId: string
  state: InstanceState
  gpuIndexes: number[]
  activeLeases: number
  exitCode?: number | null
  /** Last lines of the engine log (ring buffer, 200 max). */
  logTail: string[]
}

export interface QueueItem {
  id: string
  module: string
  engineId?: string | null
  priority: 'Interactive' | 'Batch'
  waitingSince: string
  /** Why it still waits (assumed). */
  reason?: string | null
}

export interface SchedulerSnapshot {
  queue: QueueItem[]
  instances: EngineInstanceInfo[]
  /** gpu index -> owner instance ids */
  gpus: { index: number; owners: string[] }[]
}

// ---- Modules / profiles ----

export interface ModuleInfo {
  id: string
  enabled: boolean
}

export interface Profile {
  name: string
  /** "any" or gpu index -> engine ids. */
  allowedEngines: 'any' | Record<string, string[]>
  engineArgsProfile: string
  active: boolean
}

export interface CreateProfileRequest {
  name: string
  engineArgsProfile: string
}

// ---- Models ----

export type ModelState = 'None' | 'Pending' | 'Downloading' | 'Verifying' | 'Ready' | 'Failed'

export interface ModelInfo {
  engineId: string
  modelId: string
  module: string
  licenseId: string
  licenseUrl?: string | null
  licenseAccepted: boolean
  state: ModelState
  /** Expected total size (sum of the manifest files). */
  bytes: number
  downloadedBytes: number
  error?: string | null
}

export interface DiskInfo {
  modelsDir: string
  usedBytes: number
  freeBytes: number
  totalBytes: number
}

export interface ModelsResponse {
  items: ModelInfo[]
  disk: DiskInfo
}

// ---- Keys ----

export interface ApiKeyInfo {
  id: string
  name: string
  prefix: string
  scopes: Scope[]
  createdAt: string
  lastUsedAt?: string | null
  revokedAt?: string | null
}

export interface CreateKeyRequest {
  name: string
  scopes: Scope[]
}

export interface CreatedKey {
  key: ApiKeyInfo
  /** Plaintext secret, returned once. */
  secret: string
}

// ---- Tasks ----

export type TaskState = 'Queued' | 'Running' | 'Succeeded' | 'Failed' | 'Cancelled'

export interface TaskInfo {
  id: string
  module: string
  kind: string
  priority: 'Interactive' | 'Batch'
  state: TaskState
  progressDone: number
  progressTotal: number
  stage?: string | null
  resultJson?: string | null
  error?: string | null
  createdAt: string
  startedAt?: string | null
  endedAt?: string | null
}

// ---- Selftest (assumed: POST /api/modules/{id}/selftest) ----

export interface SelftestResult {
  ok: boolean
  detail?: string | null
}
