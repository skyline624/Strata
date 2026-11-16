const STEP = 'sia.setup.step'
const DONE = 'sia.setup.done'

function get(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}
function set(key: string, value: string): void {
  try {
    localStorage.setItem(key, value)
  } catch {
    /* storage blocked: the wizard just won't resume */
  }
}

export function getStoredStep(): number {
  const n = Number(get(STEP))
  return Number.isInteger(n) && n >= 0 ? n : 0
}
export function storeStep(step: number): void {
  set(STEP, String(step))
}
export function markSetupDone(): void {
  set(DONE, '1')
}
/** True when the wizard was started on this browser and never finished. */
export function hasUnfinishedSetup(): boolean {
  return get(STEP) !== null && get(DONE) === null
}
