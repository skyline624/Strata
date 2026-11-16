import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Button } from '../../ui/Button'
import { formatClock } from './util'
import s from './Audio.module.css'

const extensionOf = (mime: string) => (mime.includes('ogg') ? 'ogg' : mime.includes('mp4') ? 'm4a' : 'webm')

/** Microphone recorder (MediaRecorder). Renders a short note instead when the browser lacks it. */
export function Recorder({ onRecorded, disabled = false }: { onRecorded: (file: File) => void; disabled?: boolean }) {
  const { t } = useTranslation()
  // mediaDevices is missing in insecure contexts (plain http on a LAN address).
  const supported = typeof MediaRecorder !== 'undefined' && 'mediaDevices' in navigator
  const [recording, setRecording] = useState(false)
  const [seconds, setSeconds] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const recorder = useRef<MediaRecorder | null>(null)
  const stream = useRef<MediaStream | null>(null)

  useEffect(() => {
    if (!recording) return
    const timer = setInterval(() => {
      setSeconds((n) => n + 1)
    }, 1000)
    return () => {
      clearInterval(timer)
    }
  }, [recording])

  useEffect(
    () => () => {
      if (recorder.current?.state === 'recording') recorder.current.stop()
      stream.current?.getTracks().forEach((track) => {
        track.stop()
      })
    },
    [],
  )

  if (!supported) return <p className={s.muted}>{t('audio.recorder.unsupported')}</p>

  const start = async () => {
    setError(null)
    try {
      const media = await navigator.mediaDevices.getUserMedia({ audio: true })
      const rec = new MediaRecorder(media)
      const chunks: Blob[] = []
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data)
      }
      rec.onstop = () => {
        media.getTracks().forEach((track) => {
          track.stop()
        })
        const type = rec.mimeType || 'audio/webm'
        onRecorded(new File(chunks, `recording.${extensionOf(type)}`, { type }))
        setRecording(false)
      }
      stream.current = media
      recorder.current = rec
      rec.start()
      setSeconds(0)
      setRecording(true)
    } catch {
      setError(t('audio.recorder.denied'))
    }
  }

  return (
    <div className={s.recorder}>
      {recording ? (
        <Button
          variant="danger"
          onClick={() => {
            recorder.current?.stop()
          }}
        >
          {t('audio.recorder.stop')}
        </Button>
      ) : (
        <Button disabled={disabled} onClick={() => void start()}>
          {t('audio.recorder.start')}
        </Button>
      )}
      {recording && <span role="status">{t('audio.recorder.recording', { time: formatClock(seconds) })}</span>}
      {error && (
        <span role="alert" className={s.errorText}>
          {error}
        </span>
      )}
    </div>
  )
}
