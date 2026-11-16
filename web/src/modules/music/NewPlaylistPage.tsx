import { useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router'
import { useQueryClient } from '@tanstack/react-query'
import { errorMessage } from '../../api/client'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import { Notice } from '../../ui/Notice'
import { Progress } from '../../ui/Progress'
import { useToast } from '../../ui/Toast'
import { KeyValue } from '../media/kit'
import s from '../media/Studio.module.css'
import { musicKeys, uploadTracks, useCreatePlaylist } from './api'
import { MobileBar } from './Bits'
import { DropZone } from './FilePicker'
import { isAudioFile, isDescriptionFile, previewTracks } from './names'
import { MusicHeader } from './MusicHeader'
import m from './Music.module.css'

/** `/music/playlists/new`: name, original video, and the folder of original tracks to import right away. */
export function NewPlaylistPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const toast = useToast()
  const create = useCreatePlaylist()
  const [name, setName] = useState('')
  const [source, setSource] = useState('')
  const [files, setFiles] = useState<File[]>([])
  const [tried, setTried] = useState(false)
  const [sent, setSent] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const qc = useQueryClient()

  const audio = files.filter(isAudioFile)
  const description = files.find((f) => isDescriptionFile(f.name))
  const ignored = files.filter((f) => !isAudioFile(f) && !isDescriptionFile(f.name))
  const preview = previewTracks(audio.map((f) => f.name))
  const busy = create.isPending || sent !== null
  const bad = tried && !name.trim()

  const submit = async (e?: FormEvent) => {
    e?.preventDefault()
    if (busy) return
    if (!name.trim()) {
      setTried(true)
      document.getElementById('music-new-name')?.focus()
      return
    }
    setError(null)
    try {
      const playlist = await create.mutateAsync({ name: name.trim(), ...(source.trim() ? { source: source.trim() } : {}) })
      if (audio.length > 0) {
        setSent(0)
        try {
          await uploadTracks(playlist.id, { files: [...audio, ...(description ? [description] : [])], onProgress: setSent })
        } catch (err) {
          toast.show(t('music.new.importFailed', { error: errorMessage(err, t('common.saveFailed')) }), 'danger')
        }
      }
      await qc.invalidateQueries({ queryKey: musicKeys.playlist(playlist.id) })
      toast.show(t('music.new.created', { name: playlist.name }), 'ok')
      void navigate(`/music/playlists/${playlist.id}?step=morceaux`)
    } catch (err) {
      setSent(null)
      setError(errorMessage(err, t('common.saveFailed')))
    }
  }

  const total = preview.length
  const go = (
    <Button type="submit" form="music-new" variant="primary" size="lg" icon="plus" loading={busy}>
      {t('music.new.create')}
    </Button>
  )

  return (
    <>
      <MusicHeader
        title={t('music.new.title')}
        lead={t('music.new.lead')}
        back={{ to: '/music/playlists', label: t('music.back') }}
      />
      <div className={s.createGrid}>
        <form id="music-new" className={`${s.card} ${s.form}`} noValidate autoComplete="off" onSubmit={(e) => void submit(e)}>
          <section className={s.sec} aria-labelledby="music-new-h1">
            <header>
              <h2 id="music-new-h1">{t('music.new.nameSection')}</h2>
              <p className={s.sub}>{t('music.new.nameHelp')}</p>
            </header>
            <div className={s.field}>
              <label htmlFor="music-new-name">{t('music.new.name')}</label>
              <input
                id="music-new-name"
                className={`${s.input} ${bad ? s.invalid : ''}`}
                value={name}
                maxLength={100}
                placeholder={t('music.new.namePlaceholder')}
                aria-invalid={bad || undefined}
                aria-describedby="music-new-name-err"
                onChange={(e) => {
                  setName(e.target.value)
                }}
              />
              <p id="music-new-name-err" className={s.err} role="alert" hidden={!bad}>
                {bad && <Icon name="warn" size={14} />}
                {bad && t('music.new.nameRequired')}
              </p>
            </div>
            <div className={s.field}>
              <label htmlFor="music-new-source">
                {t('music.new.source')} <span className={s.tag}>{t('music.optional')}</span>
              </label>
              <input
                id="music-new-source"
                className={s.input}
                value={source}
                maxLength={1000}
                placeholder={t('music.new.sourcePlaceholder')}
                aria-describedby="music-new-source-hint"
                onChange={(e) => {
                  setSource(e.target.value)
                }}
              />
              <p id="music-new-source-hint" className={s.hint}>
                {t('music.new.sourceHint')}
              </p>
            </div>
          </section>
          <section className={s.sec} aria-labelledby="music-new-h2">
            <header>
              <h2 id="music-new-h2">
                {t('music.new.filesSection')} <span className={s.tag}>{t('music.optional')}</span>
              </h2>
              <p className={s.sub}>{t('music.new.filesHelp')}</p>
            </header>
            {files.length === 0 ? (
              <DropZone onFiles={setFiles} title={t('music.new.drop')} hint={t('music.new.dropHint')} disabled={busy} />
            ) : (
              <div className={m.filesBox}>
                <div className={m.chead}>
                  <strong>{t('music.new.ready', { count: audio.length })}</strong>
                  <Button
                    size="sm"
                    variant="ghost"
                    icon="x"
                    disabled={busy}
                    onClick={() => {
                      setFiles([])
                    }}
                  >
                    {t('music.new.change')}
                  </Button>
                </div>
                <ol className={m.flist} aria-label={t('music.new.listLabel')}>
                  {preview.map((p, i) => (
                    <li key={p.title}>
                      <span>{p.rank ?? i + 1}</span>
                      <b>{p.title}</b>
                      <span>{p.files.length > 1 ? t('music.takeCount', { count: p.files.length }) : ''}</span>
                    </li>
                  ))}
                </ol>
                {description && (
                  <Notice tone="ok" title={t('music.new.descFound')}>
                    {t('music.new.descFoundHelp')}
                  </Notice>
                )}
                {ignored.length > 0 && <p className={s.hint}>{t('music.new.ignored', { names: ignored.map((f) => f.name).join(', ') })}</p>}
              </div>
            )}
          </section>
        </form>
        <aside className={`${s.card} ${s.launch}`} aria-labelledby="music-new-sum">
          <h2 id="music-new-sum">{t('music.summary')}</h2>
          <KeyValue
            rows={[
              [t('music.new.sumName'), name.trim() ? name.trim() : <span key="fill" className={s.muted}>{t('music.new.sumToFill')}</span>],
              [t('music.new.sumTracks'), total > 0 ? String(total) : t('music.none')],
              [t('music.new.sumFiles'), audio.length > 0 ? String(audio.length) : '—'],
            ]}
          />
          {sent !== null && <Progress value={sent * 100} max={100} label={t('music.new.sending')} valueText={t('music.new.sendingValue', { pct: Math.round(sent * 100) })} />}
          {error && (
            <Notice tone="danger" alert>
              {error}
            </Notice>
          )}
          <div className={s.goDesktop}>
            <Button type="submit" form="music-new" variant="primary" size="lg" block icon="plus" loading={busy}>
              {t('music.new.create')}
            </Button>
          </div>
          <p className={`${s.hint} ${s.goDesktop}`}>{t('music.new.goHint')}</p>
        </aside>
      </div>
      <MobileBar label={t('music.new.sumTracks')} value={total}>
        {go}
      </MobileBar>
    </>
  )
}
