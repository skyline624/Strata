import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { PageHeader } from '../../ui/PageHeader'
import { useToast } from '../../ui/Toast'
import s from './Integrations.module.css'

function CodeBox({ label, value }: { label: string; value: string }) {
  const { t } = useTranslation()
  const toast = useToast()
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value)
      toast.show(t('integrations.copied'), 'ok')
    } catch {
      toast.show(t('integrations.copyFailed'), 'danger')
    }
  }
  return (
    <div className={s.box}>
      <pre className={s.code} aria-label={label}>
        {value}
      </pre>
      <Button icon="copy" onClick={() => void copy()}>
        {t('integrations.copy')}
      </Button>
    </div>
  )
}

export function IntegrationsPage() {
  const { t } = useTranslation()
  // The console is served by the brain, so the address in the bar is the one clients must use.
  const origin = window.location.origin
  const key = t('integrations.keyPlaceholder')
  return (
    <>
      <PageHeader title={t('integrations.title')} description={t('integrations.subtitle')} />
      <div className={s.stack}>
        <Card title={t('integrations.mcp.title')}>
          <div className={s.stack}>
            <p className={s.muted}>{t('integrations.mcp.intro')}</p>
            <CodeBox label={t('integrations.mcp.url')} value={`${origin}/mcp`} />
            <p className={s.muted}>{t('integrations.mcp.claudeCode')}</p>
            <CodeBox
              label={t('integrations.mcp.command')}
              value={`claude mcp add --transport http serveur-ia ${origin}/mcp --header "Authorization: Bearer ${key}"`}
            />
            <p className={s.muted}>{t('integrations.mcp.scopes')}</p>
          </div>
        </Card>
        <Card title={t('integrations.openai.title')}>
          <div className={s.stack}>
            <p className={s.muted}>{t('integrations.openai.intro')}</p>
            <CodeBox label={t('integrations.openai.baseUrl')} value={`${origin}/v1`} />
            <CodeBox
              label={t('integrations.openai.example')}
              value={`from openai import OpenAI\n\nclient = OpenAI(base_url="${origin}/v1", api_key="${key}")`}
            />
          </div>
        </Card>
      </div>
    </>
  )
}
