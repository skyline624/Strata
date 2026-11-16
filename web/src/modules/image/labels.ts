import { useTranslation } from 'react-i18next'

/** i18n keys cannot hold dots: "qwen-image-2.1" -> "qwen_image_2_1". */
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
    const key = `image.models.${modelKey(id)}`
    if (!i18n.exists(`${key}.name`)) return { name: id, description: t('image.models.generic.description'), badge: null }
    return {
      name: t(`${key}.name`),
      description: t(`${key}.description`),
      badge: i18n.exists(`${key}.badge`) ? t(`${key}.badge`) : null,
    }
  }
}
