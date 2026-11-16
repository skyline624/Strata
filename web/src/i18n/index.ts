import i18n from 'i18next'
import { initReactI18next } from 'react-i18next'
import en from '../locales/en.json'
import fr from '../locales/fr.json'

export const LANGS = ['fr', 'en'] as const
export type Lang = (typeof LANGS)[number]
const STORAGE_KEY = 'sia.lang'

function isLang(v: unknown): v is Lang {
  return v === 'fr' || v === 'en'
}

function initialLang(): Lang {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    if (isLang(stored)) return stored
  } catch {
    /* storage blocked */
  }
  return navigator.language.toLowerCase().startsWith('en') ? 'en' : 'fr'
}

export async function setLang(lang: Lang): Promise<void> {
  await i18n.changeLanguage(lang)
  try {
    localStorage.setItem(STORAGE_KEY, lang)
  } catch {
    /* storage blocked */
  }
}

// Resources are bundled, so init completes synchronously.
void i18n.use(initReactI18next).init({
  resources: { fr: { translation: fr }, en: { translation: en } },
  lng: initialLang(),
  fallbackLng: 'fr',
  initAsync: false,
  interpolation: { escapeValue: false },
})
i18n.on('languageChanged', (lng) => {
  document.documentElement.lang = lng
})
document.documentElement.lang = i18n.language

export default i18n
