import type {
  Account,
  ApiKeyInfo,
  EngineManifestInfo,
  HostInfo,
  ModelInfo,
  ModuleInfo,
  Profile,
  SchedulerSettings,
  SchedulerSnapshot,
  TaskInfo,
} from '../api/types'

const GIB = 1024 ** 3
const now = Date.now()
const ago = (min: number) => new Date(now - min * 60_000).toISOString()

export interface MockDb {
  drafts: Record<string, { revision: number; content: Record<string, unknown> }>
  session: Account | null
  accounts: (Account & { password: string })[]
  host: HostInfo
  engines: EngineManifestInfo[]
  modules: ModuleInfo[]
  models: ModelInfo[]
  profiles: Profile[]
  keys: ApiKeyInfo[]
  tasks: TaskInfo[]
  scheduler: SchedulerSnapshot
  schedulerSettings: SchedulerSettings
  /** Module ids whose selftest answers "failed". */
  failingSelftests: Set<string>
  secretCounter: number
}

export function createDb(): MockDb {
  return {
    session: null,
    drafts: {},
    accounts: [],
    host: {
      osDescription: 'Ubuntu 24.04 (WSL2)',
      isWsl: true,
      cpuCores: 16,
      ramTotalMib: 64 * 1024,
      ramAvailableMib: 48 * 1024,
      gpus: [
        {
          index: 0,
          uuid: 'GPU-0001',
          name: 'NVIDIA GeForce RTX 3090',
          vramTotalMib: 24576,
          vramUsedMib: 21200,
          temperatureC: 67,
          computeCapability: '8.6',
        },
        {
          index: 1,
          uuid: 'GPU-0002',
          name: 'NVIDIA GeForce RTX 3090',
          vramTotalMib: 24576,
          vramUsedMib: 1100,
          temperatureC: 41,
          computeCapability: '8.6',
        },
      ],
    },
    engines: [
      {
        id: 'inkling',
        module: 'llm',
        version: '0.1.0',
        requirements: { gpus: { min: 1, max: 2 }, vramMibPerGpu: 20000, hostRamMib: 8192, minComputeCapability: '8.0', startupTimeoutSeconds: 180, maxConcurrency: 1 },
        profiles: ['normal', 'jeu'],
        models: ['inkling-2-mini'],
        installed: true,
      },
      {
        id: 'maya',
        module: 'llm',
        version: '0.1.0',
        requirements: { gpus: { min: 1, max: 1 }, vramMibPerGpu: 16000, hostRamMib: 6144, minComputeCapability: '8.0', startupTimeoutSeconds: 120, maxConcurrency: 1 },
        profiles: ['normal', 'jeu'],
        models: ['glm-huihui'],
        installed: true,
      },
      {
        id: 'voice',
        module: 'audio',
        version: '0.1.0',
        requirements: { gpus: { min: 1, max: 1 }, vramMibPerGpu: 6000, hostRamMib: 4096, minComputeCapability: null, startupTimeoutSeconds: 60, maxConcurrency: 1 },
        profiles: ['normal', 'jeu'],
        models: ['kokoro-82m'],
        installed: true,
      },
    ],
    modules: [
      { id: 'llm', enabled: false },
      { id: 'audio', enabled: false },
    ],
    models: [
      { engineId: 'inkling', modelId: 'inkling-2-mini', module: 'llm', licenseId: 'apache-2.0', licenseUrl: 'https://www.apache.org/licenses/LICENSE-2.0', licenseAccepted: false, state: 'None', bytes: 13.4 * GIB, downloadedBytes: 0, repo: 'thinkingmachines/Inkling-2-Mini', revision: 'main' },
      { engineId: 'maya', modelId: 'glm-huihui', module: 'llm', licenseId: 'mit', licenseUrl: 'https://opensource.org/license/mit', licenseAccepted: true, state: 'Ready', bytes: 9.1 * GIB, downloadedBytes: 9.1 * GIB, repo: 'acme/glm-huihui', revision: 'main' },
      { engineId: 'voice', modelId: 'kokoro-82m', module: 'audio', licenseId: 'apache-2.0', licenseUrl: 'https://www.apache.org/licenses/LICENSE-2.0', licenseAccepted: false, state: 'None', bytes: 0.33 * GIB, downloadedBytes: 0, repo: 'hexgrad/Kokoro-82M', revision: 'main' },
    ],
    profiles: [
      { name: 'normal', allowedEngines: { any: ['*'] }, engineArgsProfile: 'normal', active: true },
      { name: 'jeu', allowedEngines: { any: ['*'], '0': ['voice'] }, engineArgsProfile: 'jeu', active: false },
    ],
    keys: [
      { id: 'k1', name: 'SillyTavern', prefix: 'sia_Zk3q', scopes: ['llm'], createdAt: ago(60 * 24 * 3), lastUsedAt: ago(12) },
    ],
    tasks: [
      { id: 't1', module: 'llm', kind: 'model-download', priority: 'Batch', state: 'Running', progressDone: 42, progressTotal: 100, stage: 'inkling/inkling-2-mini', createdAt: ago(8), startedAt: ago(8) },
      { id: 't2', module: 'audio', kind: 'speech', priority: 'Interactive', state: 'Succeeded', progressDone: 1, progressTotal: 1, resultJson: '{"seconds":4.2}', createdAt: ago(90), startedAt: ago(90), endedAt: ago(89) },
    ],
    scheduler: {
      at: ago(0),
      activeProfile: 'normal',
      queue: [{ id: 'q1', module: 'llm', engineId: 'inkling', priority: 'Batch', waitingSince: ago(2), reason: 'VRAM' }],
      instances: [
        {
          id: 'i1',
          engineId: 'inkling',
          state: 'Ready',
          gpuIndexes: [0],
          activeLeases: 0,
          maxConcurrency: 1,
          logTail: ['model loaded in 41.2 s', 'ctx=32768 kv=q8_0', 'listening on unix socket'],
        },
      ],
      gpus: [
        { index: 0, name: 'NVIDIA GeForce RTX 3090', vramTotalMib: 24576, vramFreeMib: 3376, temperatureC: 67, owners: ['i1'] },
        { index: 1, name: 'NVIDIA GeForce RTX 3090', vramTotalMib: 24576, vramFreeMib: 23476, temperatureC: 41, owners: [] },
      ],
    },
    schedulerSettings: { idleTimeoutSeconds: 900 },
    failingSelftests: new Set(),
    secretCounter: 0,
  }
}

export let db: MockDb = createDb()

export function resetDb(): void {
  db = createDb()
}
