import { useTranslation } from 'react-i18next'

/** i18n keys cannot hold dots: "ltx-2.5" -> "ltx_2_5". */
export const modelKey = (id: string) => id.replace(/[^a-z0-9]+/gi, '_')

export interface ModelText {
  name: string
  description: string
  badge: string | null
}

/** Name, description and badge of a model, from the strings keyed by id, with a generic fallback for unknown ones. */
export function useModelText(): (id: string) => ModelText {
  const { t, i18n } = useTranslation()
  return (id) => {
    const key = `video.models.${modelKey(id)}`
    if (!i18n.exists(`${key}.name`)) return { name: id, description: t('video.models.generic.description'), badge: null }
    return {
      name: t(`${key}.name`),
      description: t(`${key}.description`),
      badge: i18n.exists(`${key}.badge`) ? t(`${key}.badge`) : null,
    }
  }
}
