import { describe, expect, test } from 'vitest'
import type { HostInfo } from '../../api/types'
import { createDb } from '../../mocks/db'
import { diagnoseHost, fitModule } from './diagnostics'

const base = (): HostInfo => createDb().host
const engines = createDb().engines

describe('diagnoseHost', () => {
  test('healthy WSL host: everything ok', () => {
    expect(diagnoseHost(base()).every((d) => d.level === 'ok')).toBe(true)
  })

  test('no card is a failure', () => {
    const d = diagnoseHost({ ...base(), gpus: [] })
    expect(d.find((x) => x.id === 'gpu')?.level).toBe('fail')
  })

  test('native Windows warns about WSL2', () => {
    const d = diagnoseHost({ ...base(), isWsl: false, osDescription: 'Microsoft Windows 11' })
    expect(d.find((x) => x.id === 'platform')?.level).toBe('warn')
  })

  test('low memory and hot cards are flagged', () => {
    const host = base()
    host.ramTotalMib = 12 * 1024
    host.gpus[0]!.temperatureC = 88
    const d = diagnoseHost(host)
    expect(d.find((x) => x.id === 'ram')?.level).toBe('warn')
    expect(d.find((x) => x.id === 'temperature')?.level).toBe('warn')
  })
})

describe('fitModule', () => {
  const llm = engines.filter((e) => e.module === 'llm')

  test('fits on two 24 GiB cards', () => {
    expect(fitModule(base(), llm).status).toBe('ok')
  })

  test('partial when only the smaller engine fits', () => {
    const host = base()
    host.gpus = host.gpus.map((g) => ({ ...g, vramTotalMib: 18000 }))
    const fit = fitModule(host, llm)
    expect(fit.status).toBe('partial')
    expect(fit.engines.find((f) => f.engine.id === 'inkling')?.issues).toEqual(['vram'])
  })

  test('none without any card; unknown without engines', () => {
    expect(fitModule({ ...base(), gpus: [] }, llm).status).toBe('none')
    expect(fitModule(base(), []).status).toBe('unknown')
  })
})
