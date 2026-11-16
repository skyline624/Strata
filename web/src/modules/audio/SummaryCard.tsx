import { useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { SelectField } from '../../ui/Fields'
import { formatDateTime } from '../../ui/format'
import { Notice } from '../../ui/Notice'
import { SkeletonRows } from '../../ui/Skeleton'
import { useToast } from '../../ui/Toast'
import { audioKeys, useCreateSummary, useDeleteSummary, useSummaries } from './audioApi'
import { TaskProgress } from './TaskProgress'
import type { SummaryLanguage, SummaryStyle } from './types'
import s from './Audio.module.css'

export function SummaryCard({ transcriptionId }: { transcriptionId: string }) {
  const { t, i18n } = useTranslation()
  const qc = useQueryClient()
  const toast = useToast()
  const summaries = useSummaries(transcriptionId)
  const create = useCreateSummary()
  const del = useDeleteSummary(transcriptionId)
  const [style, setStyle] = useState<SummaryStyle>('structured')
  const [language, setLanguage] = useState<SummaryLanguage>(i18n.language.startsWith('fr') ? 'fr' : 'en')
  const [taskId, setTaskId] = useState<string | null>(null)

  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text)
      toast.show(t('audio.summary.copied'), 'ok')
    } catch {
      toast.show(t('audio.summary.copyFailed'), 'danger')
    }
  }

  return (
    <Card title={t('audio.summary.title')}>
      <div className={s.form}>
        <div className={s.formRow}>
          <SelectField
            label={t('audio.summary.style')}
            value={style}
            onChange={(e) => {
              setStyle(e.target.value as SummaryStyle)
            }}
          >
            <option value="structured">{t('audio.summary.structured')}</option>
            <option value="narrative">{t('audio.summary.narrative')}</option>
          </SelectField>
          <SelectField
            label={t('audio.summary.language')}
            value={language}
            onChange={(e) => {
              setLanguage(e.target.value as SummaryLanguage)
            }}
          >
            <option value="fr">{t('audio.languages.fr')}</option>
            <option value="en">{t('audio.languages.en')}</option>
          </SelectField>
        </div>
        {create.isError && (
          <Notice tone="danger" alert>
            {errorMessage(create.error, t('audio.summary.failed'))}
          </Notice>
        )}
        <div>
          <Button
            variant="primary"
            loading={create.isPending}
            disabled={taskId !== null}
            onClick={() => {
              create.mutate(
                { transcriptionId, style, language },
                {
                  onSuccess: (r) => {
                    setTaskId(r.taskId)
                  },
                },
              )
            }}
          >
            {t('audio.summary.generate')}
          </Button>
        </div>
        {taskId && (
          <TaskProgress
            taskId={taskId}
            label={t('audio.summary.generating')}
            onDone={() => {
              setTaskId(null)
              void qc.invalidateQueries({ queryKey: audioKeys.summaries(transcriptionId) })
            }}
          />
        )}
        {summaries.isPending ? (
          <SkeletonRows count={1} label={t('common.loading')} />
        ) : summaries.isError ? (
          <Notice tone="danger" alert>
            {errorMessage(summaries.error, t('common.brainUnreachableHelp'))}
          </Notice>
        ) : summaries.data.length === 0 ? (
          <p className={s.muted}>{t('audio.summary.empty')}</p>
        ) : (
          summaries.data.map((x) => (
            <article key={x.id} className={s.summaryItem} aria-label={t(`audio.summary.${x.style}`)}>
              <p className={s.muted}>
                {t(`audio.summary.${x.style}`)} · {x.language.toUpperCase()}
                {x.model ? ` · ${x.model}` : ''} · {formatDateTime(x.createdAt, i18n.language)}
              </p>
              <p className={s.summaryText}>{x.text}</p>
              <div className={s.exports}>
                <Button
                  size="sm"
                  icon="copy"
                  onClick={() => void copy(x.text)}
                >
                  {t('audio.summary.copy')}
                </Button>
                <Button
                  size="sm"
                  variant="danger"
                  icon="trash"
                  loading={del.isPending && del.variables === x.id}
                  onClick={() => {
                    del.mutate(x.id, {
                      onError: (e) => {
                        toast.show(errorMessage(e, t('common.saveFailed')), 'danger')
                      },
                    })
                  }}
                >
                  {t('common.delete')}
                </Button>
              </div>
            </article>
          ))
        )}
      </div>
    </Card>
  )
}
