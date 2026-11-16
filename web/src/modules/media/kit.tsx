import { useId, type ReactNode, type TextareaHTMLAttributes } from 'react'
import { Icon, type IconName } from '../../ui/Icon'
import s from './Studio.module.css'

/** Numbered step of a form card. The number comes from a CSS counter on the form. */
export function Section({
  title,
  sub,
  tag,
  right,
  numbered = true,
  children,
}: {
  title?: ReactNode
  sub?: ReactNode
  tag?: ReactNode
  right?: ReactNode
  numbered?: boolean
  children: ReactNode
}) {
  const id = useId()
  return (
    <section className={`${s.sec} ${numbered ? '' : s.nonum}`} aria-labelledby={title ? id : undefined}>
      {title && (
        <header>
          <h2 id={id}>
            {title}
            {tag && <span className={s.tag}>{tag}</span>}
            {right && <span className={s.right}>{right}</span>}
          </h2>
          {sub && <p className={s.sub}>{sub}</p>}
        </header>
      )}
      {children}
    </section>
  )
}

export interface OptionCard<T extends string> {
  value: T
  title: string
  icon?: IconName
  description?: string
  meta?: ReactNode
  estimate?: string
  disabled?: boolean
}

/** Choice between a few big cards (native radios: keyboard and screen readers for free). */
export function OptionCards<T extends string>({
  name,
  label,
  value,
  options,
  onChange,
}: {
  name: string
  label: string
  /** Empty string = none selected (custom settings). */
  value: T | ''
  options: OptionCard<T>[]
  onChange: (v: T) => void
}) {
  return (
    <div className={s.opts} role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <label key={o.value} className={s.opt}>
          <input
            type="radio"
            name={name}
            value={o.value}
            checked={value === o.value}
            disabled={o.disabled ?? false}
            onChange={() => {
              onChange(o.value)
            }}
          />
          <span className={s.optBox}>
            <span className={s.optTitle}>
              {o.icon && <Icon name={o.icon} />}
              {o.title}
            </span>
            {o.description && <span className={s.optDesc}>{o.description}</span>}
            {o.meta && <span className={s.optMeta}>{o.meta}</span>}
            {o.estimate && <span className={s.optEst}>{o.estimate}</span>}
          </span>
        </label>
      ))}
    </div>
  )
}

/** Compact radio group ("segmented control"). */
export function Segmented<T extends string>({
  name,
  label,
  value,
  options,
  onChange,
  disabled = false,
}: {
  name: string
  label: string
  value: T
  options: { value: T; label: string }[]
  onChange: (v: T) => void
  disabled?: boolean
}) {
  return (
    <div className={s.seg} role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <label key={o.value}>
          <input
            type="radio"
            name={name}
            value={o.value}
            checked={value === o.value}
            disabled={disabled}
            onChange={() => {
              onChange(o.value)
            }}
          />
          <span>{o.label}</span>
        </label>
      ))}
    </div>
  )
}

/** Toggle button (aria-pressed). */
export function Chip({ pressed, onClick, children }: { pressed: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button type="button" className={s.chip} aria-pressed={pressed} onClick={onClick}>
      {children}
    </button>
  )
}

export function Switch({
  checked,
  onChange,
  label,
  hint,
}: {
  checked: boolean
  onChange: (v: boolean) => void
  label: string
  hint?: string
}) {
  return (
    <label className={s.switch}>
      <input
        type="checkbox"
        role="switch"
        aria-checked={checked}
        checked={checked}
        onChange={(e) => {
          onChange(e.target.checked)
        }}
      />
      <span className={s.switchTrack} />
      <span className={s.switchText}>
        {label}
        {hint && <small>{hint}</small>}
      </span>
    </label>
  )
}

/** Folded block for the rarely needed settings. */
export function Advanced({ title, summary, children }: { title: string; summary: string; children: ReactNode }) {
  return (
    <section className={`${s.sec} ${s.nonum}`} aria-label={title}>
      <details className={s.adv}>
        <summary>
          <Icon name="chevron" className={s.chev} />
          <Icon name="sliders" />
          {title}
          <span className={s.advSum}>{summary}</span>
        </summary>
        <div className={s.advBody}>{children}</div>
      </details>
    </section>
  )
}

/** Label/value rows of the summary and of the detail panel. */
export function KeyValue({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className={s.kv}>
      {rows.map(([k, v]) => (
        <div key={k} style={{ display: 'contents' }}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  )
}

/** Multi-line text box; the label is for assistive tech only. */
export function TextArea({
  label,
  hint,
  error,
  ...rest
}: { label: string; hint?: string; error?: string | undefined } & TextareaHTMLAttributes<HTMLTextAreaElement>) {
  const id = useId()
  return (
    <div className={s.field}>
      <label htmlFor={id} className="sr-only">
        {label}
      </label>
      <textarea
        id={id}
        className={`${s.input} ${error ? s.invalid : ''}`}
        aria-invalid={error ? true : undefined}
        aria-describedby={`${id}-h ${id}-e`}
        {...rest}
      />
      <p id={`${id}-h`} className={s.hint}>
        {hint}
      </p>
      <p id={`${id}-e`} className={s.err} role="alert" hidden={!error}>
        {error && <Icon name="warn" size={14} />}
        {error}
      </p>
    </div>
  )
}

/** Range slider with a visible label and value. */
export function RangeField({
  label,
  value,
  min,
  max,
  step,
  onChange,
  display,
  hint,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (v: number) => void
  display: string
  hint?: string
}) {
  const id = useId()
  return (
    <div className={s.field}>
      <div className={s.durHead}>
        <label htmlFor={id}>{label}</label>
        <span className={s.durVal}>{display}</span>
      </div>
      <input
        id={id}
        type="range"
        className={s.range}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => {
          onChange(Number(e.target.value))
        }}
      />
      {hint && <p className={s.hint}>{hint}</p>}
    </div>
  )
}

/** Block shown instead of a section the chosen model cannot use, with a shortcut to a model that can. */
export function Locked({ text, actionLabel, onAction }: { text: string; actionLabel?: string | undefined; onAction?: (() => void) | undefined }) {
  return (
    <div className={s.locked}>
      <Icon name="lock" />
      <span>{text}</span>
      {actionLabel && onAction && (
        <button type="button" className={s.chip} onClick={onAction}>
          {actionLabel}
        </button>
      )}
    </div>
  )
}
