import { useQueryClient } from '@tanstack/react-query'
import { useRef, useState, type CSSProperties } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useParams } from 'react-router'
import { ApiError } from '../../api/client'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { PageHeader } from '../../ui/PageHeader'
import { Skeleton } from '../../ui/Skeleton'
import { audioKeys, exportUrl, useTranscription } from './audioApi'
import { Player } from './Player'
import { SpeakerDialog } from './SpeakerDialog'
import { SummaryCard } from './SummaryCard'
import { TaskProgress } from './TaskProgress'
import { EXPORT_FORMATS, type Speaker } from './types'
import { formatClock, isActive, speakerHue, speakerName, STATUS_TONES } from './util'
import { Waveform } from './Waveform'
import s from './Audio.module.css'

export function TranscriptionDetailPage() {
  const { id = '' } = useParams()
  const { t } = useTranslation()
  const qc = useQueryClient()
  const tr = useTranscription(id)
  const audio = useRef<HTMLAudioElement>(null)
  const [time, setTime] = useState(0)
  const [assigning, setAssigning] = useState<Speaker | null>(null)

  const back = (
    <Link to="/audio/transcriptions" className={s.back}>
      <Icon name="back" size={16} /> {t('audio.detail.back')}
    </Link>
  )

  if (tr.isPending) {
    return (
      <>
        {back}
        <Skeleton height="2rem" width="40%" />
      </>
    )
  }
  if (tr.isError) {
    const notFound = tr.error instanceof ApiError && tr.error.status === 404
    return (
      <>
        {back}
        <Notice tone="danger" alert title={notFound ? t('audio.detail.notFound') : t('common.brainUnreachable')}>
          {notFound ? t('audio.detail.notFoundHelp') : t('common.brainUnreachableHelp')}
        </Notice>
      </>
    )
  }

  const x = tr.data
  const duration = x.durationSeconds ?? x.turns.at(-1)?.end ?? 0
  const seek = (seconds: number) => {
    if (audio.current) audio.current.currentTime = seconds
    setTime(seconds)
  }

  return (
    <>
      {back}
      <PageHeader
        title={x.title}
        description={t('audio.detail.subtitle', { language: x.language ?? '—', count: x.speakerCount })}
        actions={<Badge tone={STATUS_TONES[x.status]}>{t(`audio.status.${x.status}`)}</Badge>}
      />

      <div className={s.section}>
        {isActive(x.status) && (
          <Card title={t('audio.progress.title')}>
            <TaskProgress
              taskId={x.taskId}
              label={t('audio.progress.label')}
              onDone={() => {
                void qc.invalidateQueries({ queryKey: audioKeys.transcription(id) })
                void qc.invalidateQueries({ queryKey: audioKeys.transcriptions })
              }}
            />
          </Card>
        )}
        {(x.status === 'Failed' || x.status === 'Cancelled') && (
          <Notice tone="danger" alert title={t(`audio.status.${x.status}`)}>
            {x.error}
          </Notice>
        )}

        <Card title={t('audio.detail.player')}>
          <Player
            ref={audio}
            preload="metadata"
            src={x.mediaUrl}
            aria-label={t('audio.detail.player')}
            onTimeUpdate={(e) => {
              setTime(e.currentTarget.currentTime)
            }}
          />
          {x.status === 'Succeeded' && (
            <Waveform
              mediaUrl={x.mediaUrl}
              duration={duration}
              turns={x.turns}
              speakers={x.speakers}
              currentTime={time}
              onSeek={seek}
            />
          )}
        </Card>

        {x.status === 'Succeeded' && (
          <>
            <Card title={t('audio.speakers.title')}>
              {x.speakers.length === 0 ? (
                <p className={s.muted}>{t('audio.speakers.none')}</p>
              ) : (
                <ul className={s.speakerList}>
                  {x.speakers.map((sp, i) => (
                    <li key={sp.label} className={s.speaker}>
                      <div>
                        <span className={s.speakerName}>
                          <span
                            className={s.swatch}
                            style={{ '--hue': speakerHue(i) } as CSSProperties}
                            aria-hidden="true"
                          />
                          {sp.name ?? sp.label}
                        </span>
                        <p className={s.muted}>
                          {sp.name ? `${sp.label} · ` : ''}
                          {t('audio.speakers.speech', { time: formatClock(sp.speechSeconds) })}
                          {sp.score !== null && ` · ${t('audio.speakers.recognised', { score: sp.score.toFixed(2) })}`}
                        </p>
                      </div>
                      <Button
                        size="sm"
                        icon="users"
                        aria-label={t('audio.speakers.assignAria', { speaker: sp.label })}
                        onClick={() => {
                          setAssigning(sp)
                        }}
                      >
                        {t('audio.speakers.assign')}
                      </Button>
                    </li>
                  ))}
                </ul>
              )}
            </Card>

            <Card title={t('audio.detail.turns')}>
              {x.turns.length === 0 ? (
                <p className={s.muted}>{t('audio.detail.noTurns')}</p>
              ) : (
                <ol className={s.turnList}>
                  {x.turns.map((turn, i) => (
                    <li key={i} className={s.turn}>
                      <button
                        type="button"
                        className={s.turnTime}
                        aria-label={t('audio.detail.seekAria', { time: formatClock(turn.start) })}
                        onClick={() => {
                          seek(turn.start)
                        }}
                      >
                        {formatClock(turn.start)}
                      </button>
                      <span className={s.turnSpeaker}>
                        {turn.speaker === null ? t('audio.waveform.unknownSpeaker') : speakerName(x.speakers, turn.speaker)}
                      </span>
                      <span>{turn.text}</span>
                    </li>
                  ))}
                </ol>
              )}
            </Card>

            <Card title={t('audio.detail.exportTitle')}>
              <div className={s.exports}>
                {EXPORT_FORMATS.map((f) => (
                  <a key={f} className={s.exportLink} href={exportUrl(x.id, f)} download>
                    <Icon name="download" size={16} />
                    {t(`audio.detail.export.${f}`)}
                  </a>
                ))}
              </div>
            </Card>

            <SummaryCard transcriptionId={x.id} />
          </>
        )}
      </div>

      <SpeakerDialog
        transcriptionId={x.id}
        speaker={assigning}
        onClose={() => {
          setAssigning(null)
        }}
      />
    </>
  )
}
