import { describe, expect, test } from 'vitest'
import en from './en.json'
import fr from './fr.json'

function flatten(obj: object, prefix = ''): string[] {
  return Object.entries(obj).flatMap(([k, v]) =>
    typeof v === 'object' && v !== null ? flatten(v, `${prefix}${k}.`) : [`${prefix}${k}`],
  )
}

describe('locales', () => {
  const frKeys = flatten(fr).sort()
  const enKeys = flatten(en).sort()

  test('fr and en declare exactly the same keys', () => {
    expect(frKeys.filter((k) => !enKeys.includes(k)), 'only in fr').toEqual([])
    expect(enKeys.filter((k) => !frKeys.includes(k)), 'only in en').toEqual([])
  })

  test('no untranslated copy: fr and en differ for sentences', () => {
    const f = fr as unknown as Record<string, unknown>
    const e = en as unknown as Record<string, unknown>
    const get = (o: Record<string, unknown>, path: string) =>
      path.split('.').reduce<unknown>((acc, k) => (acc as Record<string, unknown>)[k], o)
    const same = frKeys.filter((k) => {
      const a = get(f, k)
      return typeof a === 'string' && a.length > 40 && a === get(e, k)
    })
    expect(same).toEqual([])
  })
})
