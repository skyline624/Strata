import { useTranslation } from 'react-i18next'
import { Badge } from '../../ui/Badge'
import { Button } from '../../ui/Button'
import { Icon } from '../../ui/Icon'
import { Switch } from '../media/kit'
import s from '../media/Studio.module.css'
import { abcFacts } from './abc'
import { Staff } from './Staff'
import { LIMITS } from './songs-api'
import c from './Songs.module.css'
import m from './Music.module.css'

interface Props {
  on: boolean
  abc: string
  generated: boolean
  /** A score is being written (the button waits). */
  busy: boolean
  onToggle: (on: boolean) => void
  onEdit: (abc: string) => void
  onExample: () => void
  onScoreOnly: () => void
}

/** The ABC score: switch, editor, simplified staff preview, "score alone" button. */
export function ScoreEditor({ on, abc, generated, busy, onToggle, onEdit, onExample, onScoreOnly }: Props) {
  const { t } = useTranslation()
  const facts = abcFacts(abc)
  return (
    <>
      <Switch checked={on} onChange={onToggle} label={t('music.song.abc.switch')} hint={t('music.song.abc.switchHint')} />
      <div className={c.abcArea}>
        {!on ? (
          <p className={s.hint}>
            <Icon name="info" size={14} /> {t('music.song.abc.offHint')}
          </p>
        ) : (
          <div className={c.abcgrid}>
            <div className={s.field}>
              <div className={m.lblrow}>
                <label htmlFor="song-abc" className={s.lbl}>
                  {t('music.song.abc.label')}
                </label>
                <span className={`${m.cnt} ${abc.length > LIMITS.abc ? m.over : ''}`}>
                  {new Intl.NumberFormat().format(abc.length)} / {new Intl.NumberFormat().format(LIMITS.abc)}
                </span>
              </div>
              <textarea
                id="song-abc"
                className={`${s.input} ${m.monoArea} ${c.abcTall}`}
                value={abc}
                spellCheck={false}
                placeholder={'X:1\nT:Title\nM:4/4\nL:1/8\nQ:1/4=100\nK:Am\n|:"Am"A2 c2 e2 c2|…'}
                aria-describedby="song-abc-note"
                onChange={(e) => {
                  onEdit(e.target.value)
                }}
              />
              <div id="song-abc-note" className={s.hint}>
                {generated ? t('music.song.abc.noteGenerated') : t('music.song.abc.noteEmpty')}
              </div>
              <div className={c.scorepro}>
                <Button icon="sheet" disabled={busy} onClick={onScoreOnly}>
                  {t('music.song.abc.scoreOnly')}
                </Button>
                <Button size="sm" variant="ghost" onClick={onExample}>
                  {t('music.song.abc.example')}
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    onEdit('')
                  }}
                >
                  {t('music.song.abc.clear')}
                </Button>
              </div>
            </div>
            <div className={c.abcprev}>
              <span className={s.lbl}>
                {t('music.song.abc.preview')} <span className={s.muted}>{t('music.song.abc.simplified')}</span>
              </span>
              <div className={c.abcmeta}>
                {facts?.meter && <Badge>{facts.meter}</Badge>}
                {facts?.tempo && <Badge>♩ = {facts.tempo}</Badge>}
                {facts && (
                  <Badge>
                    {facts.key
                      ? t('music.song.abc.key', {
                          note: t(`music.song.abc.note.${facts.key.note}`),
                          acc: facts.key.acc ? t(`music.song.abc.acc.${facts.key.acc === '#' ? 'sharp' : 'flat'}`) : '',
                          mode: t(`music.song.abc.${facts.key.minor ? 'minor' : 'major'}`),
                        })
                      : t('music.song.abc.noKeyBadge')}
                  </Badge>
                )}
                {facts && <Badge>{t('music.song.abc.bars', { count: facts.bars })}</Badge>}
                {facts?.problems.map((p) => (
                  <Badge key={p} tone="warn">
                    {t(`music.song.abc.problem.${p}`)}
                  </Badge>
                ))}
              </div>
              <Staff src={abc} />
            </div>
          </div>
        )}
      </div>
    </>
  )
}
