/**
 * Hand-written view of the brain's responses (src/ServeurIa.Brain/Endpoints/Views.cs and friends).
 * `npm run gen:api` writes src/api/schema.d.ts from /openapi/v1.json; schema.check.ts fails the build
 * when a response there is no longer assignable to the type here.
 */

export interface ProblemDetails {
  type?: string
  title?: string
  status?: number
  detail?: string
  errors?: Record<string, string[]>
}

export type Role = 'Admin' | 'User'
export type Scope = 'llm' | 'audio' | 'video' | 'image' | 'music' | '3d' | 'search' | 'mcp' | 'admin'
export const ALL_SCOPES: readonly Scope[] = ['llm', 'audio', 'video', 'image', 'music', '3d', 'search', 'mcp', 'admin']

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

/** Who is signed in (`GET /api/auth/me`). */
export type Me = Pick<Account, 'id' | 'userName' | 'role'>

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
  maxConcurrency: number
  /** Own idle timeout of the engine (0 = never unloaded); absent: the server setting. */
  idleTimeoutSeconds?: number | null
}

export interface EngineManifestInfo {
  id: string
  module: string
  version: string
  requirements: EngineRequirements
  /** Names of the engine's own argument profiles. */
  profiles: string[]
  models: string[]
  /** False when only the manifest ships with the brain: the engine still has to be installed. */
  installed: boolean
}

export type InstanceState = 'Starting' | 'Ready' | 'Busy' | 'Stopping' | 'Failed' | 'Exited' | 'Sleeping'

/** Why an engine in the `Stopping` state is being stopped. */
export type StopReason = 'Eviction' | 'Idle' | 'Manual'

// ---- Scheduler ----

export interface EngineInstanceInfo {
  id: string
  engineId: string
  modelId?: string | null
  /** `Busy` is a ready engine with a lease, `Exited` a stopped one. */
  state: InstanceState
  gpuIndexes: number[]
  activeLeases: number
  maxConcurrency: number
  processId?: number | null
  exitCode?: number | null
  failureReason?: string | null
  /** Last lines of the engine log. */
  logTail: string[]
  stopReason?: StopReason | null
}

/** `GET/PUT /api/scheduler/settings`: an engine without a request for this long is unloaded; 0 = never. */
export interface SchedulerSettings {
  idleTimeoutSeconds: number
}

export interface QueueItem {
  id: string
  module: string
  engineId?: string | null
  modelId?: string | null
  priority: 'Interactive' | 'Batch'
  waitingSince: string
  /** Why it still waits. */
  reason?: string | null
}

export interface GpuUsage {
  index: number
  name: string
  vramTotalMib: number
  vramFreeMib: number
  temperatureC: number
  /** Ids of the engine instances on this card. */
  owners: string[]
}

/** One complete snapshot, also each message of `GET /api/scheduler/events`. */
export interface SchedulerSnapshot {
  at: string
  activeProfile: string
  queue: QueueItem[]
  instances: EngineInstanceInfo[]
  gpus: GpuUsage[]
}

// ---- Modules / profiles ----

export interface ModuleInfo {
  id: string
  enabled: boolean
}

export interface Profile {
  name: string
  /** Card index (or `any`) -> engine ids that may use it (`*` is every engine). */
  allowedEngines: Record<string, string[]>
  engineArgsProfile: string
  active: boolean
}

export interface CreateProfileRequest {
  name: string
  engineArgsProfile: string
  allowedEngines?: Record<string, string[]>
}

// ---- Models ----

export type ModelState = 'None' | 'Downloading' | 'Verifying' | 'Ready' | 'Failed'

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
  repo: string
  revision: string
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

// ---- Selftest (POST /api/modules/{id}/selftest) ----

export interface SelftestResult {
  ok: boolean
  detail: string
}
