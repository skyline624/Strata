import s from './Skeleton.module.css'

/** Placeholder block. The wrapper announces loading once; blocks are decorative. */
export function Skeleton({ height = '1rem', width = '100%' }: { height?: string; width?: string }) {
  return <span className={s.sk} style={{ height, width }} aria-hidden="true" />
}

export function SkeletonRows({ count = 3, label }: { count?: number; label: string }) {
  return (
    <div className={s.rows} role="status" aria-busy="true" aria-label={label}>
      {Array.from({ length: count }, (_, i) => (
        <Skeleton key={i} height="2.5rem" />
      ))}
    </div>
  )
}
