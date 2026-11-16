import { useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import b from '../../ui/Button.module.css'
import { Icon, type IconName } from '../../ui/Icon'
import m from './Music.module.css'

/** A button that opens the file dialog (a folder one takes every file of a folder, subfolders included). */
export function FileButton({
  label,
  icon,
  onFiles,
  folder = false,
  multiple = true,
  accept,
  variant = 'secondary',
  size = 'md',
  ariaLabel,
}: {
  label: string
  icon: IconName
  onFiles: (files: File[]) => void
  folder?: boolean
  multiple?: boolean
  accept?: string
  variant?: 'primary' | 'secondary' | 'ghost'
  size?: 'sm' | 'md'
  ariaLabel?: string
}) {
  const input = useRef<HTMLInputElement>(null)
  const extra = folder ? { webkitdirectory: '' } : {}
  return (
    <label className={`${b.btn} ${b[variant]} ${b[size]} ${m.fileBtn}`}>
      <Icon name={icon} size={16} />
      {label}
      <input
        ref={input}
        type="file"
        className="sr-only"
        multiple={multiple}
        {...(accept ? { accept } : {})}
        {...extra}
        aria-label={ariaLabel ?? label}
        onChange={(e) => {
          const files = [...(e.target.files ?? [])]
          e.target.value = ''
          if (files.length > 0) onFiles(files)
        }}
      />
    </label>
  )
}

/** Dashed area where files can be dropped, with the buttons that open the file dialogs. */
export function DropZone({ onFiles, title, hint, children, disabled = false }: { onFiles: (files: File[]) => void; title: string; hint: string; children?: ReactNode; disabled?: boolean }) {
  const { t } = useTranslation()
  const [over, setOver] = useState(false)
  return (
    <div
      className={`${m.drop} ${over ? m.dropOver : ''}`}
      onDragOver={(e) => {
        if (disabled) return
        e.preventDefault()
        setOver(true)
      }}
      onDragLeave={() => {
        setOver(false)
      }}
      onDrop={(e) => {
        e.preventDefault()
        setOver(false)
        if (!disabled && e.dataTransfer.files.length > 0) onFiles([...e.dataTransfer.files])
      }}
    >
      <span className={m.dropIco}>
        <Icon name="upload" size={22} />
      </span>
      <div>
        <b>{title}</b>
        <p>{hint}</p>
      </div>
      <div className={m.dropBtns}>
        <FileButton label={t('music.files.folder')} icon="folder" folder onFiles={onFiles} ariaLabel={t('music.files.folderAria')} />
        <FileButton label={t('music.files.files')} icon="music" accept="audio/*,.txt" onFiles={onFiles} ariaLabel={t('music.files.filesAria')} />
        {children}
      </div>
    </div>
  )
}
