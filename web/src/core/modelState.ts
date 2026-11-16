import type { ModelState } from '../api/types'

/** A download is in flight: the brain streams its progress. */
export const isBusy = (s: ModelState): boolean => s === 'Pending' || s === 'Downloading' || s === 'Verifying'
