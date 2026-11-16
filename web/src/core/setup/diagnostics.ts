import type { EngineManifestInfo, HostInfo } from '../../api/types'

export type Level = 'ok' | 'warn' | 'fail'

export interface Diagnostic {
  /** i18n key suffix: setup.host.diag.<id>.<level>.{title,help} */
  id: 'gpu' | 'platform' | 'ram' | 'vram' | 'temperature'
  level: Level
  params: Record<string, string | number>
}

export const MIN_RAM_MIB = 16 * 1024
export const MIN_TOTAL_VRAM_MIB = 8 * 1024
export const HOT_C = 85

export function diagnoseHost(h: HostInfo): Diagnostic[] {
  const out: Diagnostic[] = []

  out.push({
    id: 'gpu',
    level: h.gpus.length > 0 ? 'ok' : 'fail',
    params: { count: h.gpus.length },
  })

  const windowsNative = /windows/i.test(h.osDescription) && !h.isWsl
  out.push({
    id: 'platform',
    level: windowsNative ? 'warn' : 'ok',
    params: { os: h.osDescription, wsl: h.isWsl ? 'wsl' : 'native' },
  })

  const ramGiB = Math.round(h.ramTotalMib / 1024)
  out.push({
    id: 'ram',
    level: h.ramTotalMib < MIN_RAM_MIB / 2 ? 'fail' : h.ramTotalMib < MIN_RAM_MIB ? 'warn' : 'ok',
    params: { gib: ramGiB, min: MIN_RAM_MIB / 1024 },
  })

  if (h.gpus.length > 0) {
    const totalVram = h.gpus.reduce((n, g) => n + g.vramTotalMib, 0)
    out.push({
      id: 'vram',
      level: totalVram < MIN_TOTAL_VRAM_MIB ? 'warn' : 'ok',
      params: { gib: Math.round(totalVram / 1024), min: MIN_TOTAL_VRAM_MIB / 1024 },
    })
    const hot = h.gpus.filter((g) => g.temperatureC >= HOT_C)
    out.push({
      id: 'temperature',
      level: hot.length > 0 ? 'warn' : 'ok',
      params: { max: Math.max(...h.gpus.map((g) => g.temperatureC)), limit: HOT_C },
    })
  }
  return out
}

export type FitIssue = 'gpus' | 'vram' | 'cc' | 'ram'

export interface EngineFit {
  engine: EngineManifestInfo
  issues: FitIssue[]
}

export interface ModuleFit {
  engines: EngineFit[]
  /** ok: every engine fits; partial: some do; none: no engine fits; unknown: no engine declared */
  status: 'ok' | 'partial' | 'none' | 'unknown'
}

export function fitEngine(h: HostInfo, e: EngineManifestInfo): EngineFit {
  const r = e.requirements
  const issues: FitIssue[] = []
  const min = r.gpus.min
  if (min > 0) {
    const minCc = r.minComputeCapability ? parseFloat(r.minComputeCapability) : 0
    const bigEnough = h.gpus.filter((g) => g.vramTotalMib >= r.vramMibPerGpu)
    const capable = bigEnough.filter((g) => parseFloat(g.computeCapability) >= minCc)
    if (h.gpus.length < min) issues.push('gpus')
    else if (bigEnough.length < min) issues.push('vram')
    else if (capable.length < min) issues.push('cc')
  }
  if (h.ramTotalMib < r.hostRamMib) issues.push('ram')
  return { engine: e, issues }
}

export function fitModule(h: HostInfo, engines: EngineManifestInfo[]): ModuleFit {
  const fits = engines.map((e) => fitEngine(h, e))
  const okCount = fits.filter((f) => f.issues.length === 0).length
  const status: ModuleFit['status'] =
    fits.length === 0 ? 'unknown' : okCount === fits.length ? 'ok' : okCount > 0 ? 'partial' : 'none'
  return { engines: fits, status }
}
