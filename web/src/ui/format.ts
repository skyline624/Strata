const UNITS_EN = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
const UNITS_FR = ['o', 'Kio', 'Mio', 'Gio', 'Tio']

/** Mebibytes -> "24.0 GiB" (or "24,0 Gio" in French). */
export function formatMib(mib: number, locale: string): string {
  return formatBytes(mib * 1024 * 1024, locale)
}

export function formatBytes(bytes: number, locale: string): string {
  const units = locale.startsWith('fr') ? UNITS_FR : UNITS_EN
  let v = bytes
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i++
  }
  const digits = i === 0 || v >= 100 ? 0 : 1
  const n = new Intl.NumberFormat(locale, { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(v)
  return `${n} ${units[i] ?? 'B'}`
}

export function formatDateTime(iso: string, locale: string): string {
  return new Intl.DateTimeFormat(locale, { dateStyle: 'short', timeStyle: 'short' }).format(new Date(iso))
}
