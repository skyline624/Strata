import { useId, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes } from 'react'
import s from './Fields.module.css'

interface FieldShellProps {
  label: string
  hint?: string
  error?: string | undefined
}

interface TextFieldProps extends InputHTMLAttributes<HTMLInputElement>, FieldShellProps {}

export function TextField({ label, hint, error, id, className, ...rest }: TextFieldProps) {
  const auto = useId()
  const inputId = id ?? auto
  const hintId = `${inputId}-hint`
  const errId = `${inputId}-err`
  const describedBy = [hint ? hintId : null, error ? errId : null].filter(Boolean).join(' ')
  return (
    <div className={s.field}>
      <label htmlFor={inputId}>{label}</label>
      <input
        id={inputId}
        className={[s.input, error ? s.invalid : null, className].filter(Boolean).join(' ')}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy || undefined}
        {...rest}
      />
      {hint && (
        <p id={hintId} className={s.hint}>
          {hint}
        </p>
      )}
      {error && (
        <p id={errId} className={s.error} role="alert">
          {error}
        </p>
      )}
    </div>
  )
}

interface SelectFieldProps extends SelectHTMLAttributes<HTMLSelectElement>, FieldShellProps {
  children: ReactNode
}

export function SelectField({ label, hint, error, id, children, ...rest }: SelectFieldProps) {
  const auto = useId()
  const selectId = id ?? auto
  return (
    <div className={s.field}>
      <label htmlFor={selectId}>{label}</label>
      <select
        id={selectId}
        className={s.input}
        aria-invalid={error ? true : undefined}
        {...rest}
      >
        {children}
      </select>
      {hint && <p className={s.hint}>{hint}</p>}
      {error && (
        <p className={s.error} role="alert">
          {error}
        </p>
      )}
    </div>
  )
}

interface CheckboxProps extends Omit<InputHTMLAttributes<HTMLInputElement>, 'type'> {
  label: ReactNode
  description?: ReactNode
}

export function Checkbox({ label, description, id, className, ...rest }: CheckboxProps) {
  const auto = useId()
  const inputId = id ?? auto
  return (
    <div className={[s.check, className].filter(Boolean).join(' ')}>
      <input id={inputId} type="checkbox" {...rest} />
      <label htmlFor={inputId}>
        <span>{label}</span>
        {description && <span className={s.hint}>{description}</span>}
      </label>
    </div>
  )
}

export function FieldGroup({ legend, children }: { legend: string; children: ReactNode }) {
  return (
    <fieldset className={s.group}>
      <legend>{legend}</legend>
      {children}
    </fieldset>
  )
}
