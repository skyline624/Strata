import { useTranslation } from 'react-i18next'
import { LANGS, setLang, type Lang } from '../i18n'
import { Icon, type IconName } from '../ui/Icon'
import { useTheme, type ThemePref } from './theme'
import s from './Switchers.module.css'

const THEMES: { value: ThemePref; icon: IconName }[] = [
  { value: 'system', icon: 'system' },
  { value: 'light', icon: 'sun' },
  { value: 'dark', icon: 'moon' },
]

export function ThemeSwitch() {
  const { t } = useTranslation()
  const [pref, setPref] = useTheme()
  return (
    <div className={s.seg} role="group" aria-label={t('theme.label')}>
      {THEMES.map(({ value, icon }) => (
        <button
          key={value}
          type="button"
          className={s.segBtn}
          aria-pressed={pref === value}
          aria-label={t(`theme.${value}`)}
          title={t(`theme.${value}`)}
          onClick={() => {
            setPref(value)
          }}
        >
          <Icon name={icon} size={16} />
        </button>
      ))}
    </div>
  )
}

export function LangSwitch() {
  const { t, i18n } = useTranslation()
  return (
    <div className={s.seg} role="group" aria-label={t('lang.label')}>
      {LANGS.map((l: Lang) => (
        <button
          key={l}
          type="button"
          className={`${s.segBtn} ${s.text}`}
          aria-pressed={i18n.language === l}
          lang={l}
          aria-label={t(`lang.${l}`)}
          title={t(`lang.${l}`)}
          onClick={() => {
            void setLang(l)
          }}
        >
          {l.toUpperCase()}
        </button>
      ))}
    </div>
  )
}
