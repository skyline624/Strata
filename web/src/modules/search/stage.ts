/** Stages the research task reports: "plan", "search", "read 3/10", "write", "done". */
export const STAGES = ['plan', 'search', 'read', 'write'] as const
export type Stage = (typeof STAGES)[number]

export function parseStage(stage: string | null | undefined): { key: Stage; n: number | null; total: number | null } | null {
  const key = STAGES.find((k) => stage?.startsWith(k))
  if (!key) return null
  const m = /(\d+)\s*\/\s*(\d+)/.exec(stage ?? '')
  return { key, n: m?.[1] ? Number(m[1]) : null, total: m?.[2] ? Number(m[2]) : null }
}
