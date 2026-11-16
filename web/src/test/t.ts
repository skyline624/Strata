import i18n from '../i18n'

/** Translate with the active locale, for assertions that must not hard-code copy. */
export const t = (key: string, options?: Record<string, unknown>): string =>
  options ? i18n.t(key, options) : i18n.t(key)
