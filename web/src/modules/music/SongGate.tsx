import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { useAcceptLicense } from '../../api/queries'
import type { ModelInfo } from '../../api/types'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Checkbox } from '../../ui/Fields'
import { formatBytes } from '../../ui/format'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { KeyValue } from '../media/kit'
import s from '../media/Studio.module.css'
import { LICENCE_URL } from './songs-api'
import c from './Songs.module.css'

/** Link to the official licence text, opened in a new tab. */
export function LicenceLink({ children }: { children: string }) {
  const { t } = useTranslation()
  return (
    <a className={c.licLink} href={LICENCE_URL} target="_blank" rel="noreferrer">
      {children}
      <span className="sr-only"> {t('common.newTab')}</span>
    </a>
  )
}

/** First visit: the licence of the model is accepted once per account (through the model store) before the form shows. */
export function SongGate({ pending, installed }: { pending: ModelInfo[]; installed: ModelInfo[] }) {
  const { t, i18n } = useTranslation()
  const accept = useAcceptLicense()
  const [ok, setOk] = useState(false)
  const ready = installed.filter((m) => m.state === 'Ready')
  const bytes = ready.reduce((n, m) => n + m.bytes, 0)

  const go = async () => {
    for (const m of pending) await accept.mutateAsync({ engineId: m.engineId, modelId: m.modelId })
  }

  return (
    <section className={`${s.card} ${c.gate}`} aria-labelledby="song-gate-h">
      <span className={c.gateIco}>
        <Icon name="lock" size={24} />
      </span>
      <div>
        <h2 id="song-gate-h">{t('music.song.gate.title')}</h2>
        <p className={s.muted}>{t('music.song.gate.text')}</p>
      </div>
      <Badge tone="warn">{t('music.song.licence')}</Badge>
      <KeyValue
        rows={[
          [t('music.song.gate.models'), installed.map((m) => m.modelId).join(', ')],
          [t('music.song.gate.weights'), ready.length === installed.length && bytes > 0 ? formatBytes(bytes, i18n.language) : t('music.song.gate.weightsMissing')],
          [t('music.song.gate.fullText'), <LicenceLink key="l">{t('music.song.gate.read')}</LicenceLink>],
        ]}
      />
      <Checkbox
        label={t('music.song.gate.accept')}
        description={t('music.song.gate.acceptHint')}
        checked={ok}
        onChange={(e) => {
          setOk(e.target.checked)
        }}
      />
      {accept.isError && (
        <Notice tone="danger" alert>
          {errorMessage(accept.error, t('common.saveFailed'))}
        </Notice>
      )}
      <div className={s.row}>
        <Button variant="primary" size="lg" disabled={!ok} loading={accept.isPending} onClick={() => {
            void go().catch(() => undefined)
          }}>
          {t('music.song.gate.go')}
        </Button>
      </div>
    </section>
  )
}
