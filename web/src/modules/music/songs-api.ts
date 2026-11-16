/**
 * Types and hooks of the songs of the Music module (YuE2). They mirror the brain contract
 * (docs/modules/music.md "Songs", modules/music/ServeurIa.Modules.Music/SongDtos.cs; routes under /api/music):
 * keep them aligned with the C# DTOs. The audio of a song is a file of the shared media library (`/api/media`).
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../../api/client'
import { useModels } from '../../api/queries'
import type { ModelInfo } from '../../api/types'
import type { JobState, Track } from './api'

const BASE = '/api/music'

/** `chainOfThought`: how much the model plans before it sings. */
export type Cot = 'full' | 'melody' | 'off'

/** `GET /api/music/models`; `languages` and `maxSeconds` are null until a running engine has reported them. */
export interface MusicModel {
  id: string
  engineId: string
  state?: string | null
  licenseAccepted?: boolean | null
  languages?: string[] | null
  maxSeconds?: number | null
}

/** `SongDto`. `abcScore` is the one given, then (once done) the one the engine used; null with `chainOfThought: "off"`. */
export interface Song {
  id: string
  engineId: string
  modelId: string
  lyrics: string
  style: string
  abcScore: string | null
  chainOfThought: Cot
  steps: number
  cfg: number | null
  seed: number | null
  state: JobState
  taskId: string
  mediaId: string | null
  durationSeconds: number | null
  /** What the engine noticed in the lyrics (in English), set once the song is made. */
  warnings: string[]
  parentSongId: string | null
  createdAt: string
  endedAt: string | null
  error: string | null
}

/** Body of `POST /songs`: lyrics and style are required, the rest has defaults. */
export interface SongBody {
  model?: string
  lyrics: string
  style: string
  abcScore?: string
  chainOfThought?: Cot
  steps?: number
  cfg?: number
  seed?: number
}

/** Body of `POST /scores`: the ABC score alone (no audio, no record); the task result holds it. */
export interface ScoreBody {
  model?: string
  lyrics?: string
  style: string
  chainOfThought?: Exclude<Cot, 'off'>
  seed?: number
}

/** Body of `POST /songs/{id}/vary`: a new seed (random when omitted), the score kept unless `keepScore` is false. */
export interface VaryBody {
  seed?: number
  keepScore?: boolean
}

/** What the task of a score reports in `resultJson`. */
export interface ScoreResult {
  abcScore: string
  seed?: number
}

/** The official text of the licence of YuE2. */
export const LICENCE_URL = 'https://creativecommons.org/licenses/by-nc/4.0/'

/** How long a deleted song can be brought back: the brain is only called after it. */
export const undoDelay = { ms: 9000 }

/** Tasks of a song, in order. The brain reports `queued`, `abc`, `tokens`, `synthesis`, `decode`, `import`, `done`. */
export const SONG_STAGES = ['abc', 'tokens', 'synthesis', 'decode'] as const

/** Limits of the brain (the old studio's): style 2000, lyrics 10000, ABC 12000, steps 4-100, cfg 1-3. */
export const LIMITS = { style: 2000, lyrics: 10_000, abc: 12_000, stepsMin: 4, stepsMax: 100, cfgMin: 1, cfgMax: 3 } as const

export const songKeys = {
  all: ['music', 'songs'] as const,
  models: ['music', 'models'] as const,
  song: (id: string) => ['music', 'songs', id] as const,
}

export const songActive = (s: Pick<Song, 'state'> | undefined) => s?.state === 'Queued' || s?.state === 'Running'

export const useMusicModels = () => useQuery({ queryKey: songKeys.models, queryFn: () => api<MusicModel[]>(`${BASE}/models`) })

/** Newest first; refreshed while something is queued or running. */
export const useSongs = () =>
  useQuery({
    queryKey: songKeys.all,
    queryFn: () => api<Song[]>(`${BASE}/songs?limit=200`),
    refetchInterval: (q) => (q.state.data?.some(songActive) ? 4000 : false),
  })

/** One song; refetched on a timer while it runs (the page also refetches on each task event). */
export const useSong = (id: string | null) =>
  useQuery({
    queryKey: songKeys.song(id ?? ''),
    queryFn: () => api<Song>(`${BASE}/songs/${encodeURIComponent(id ?? '')}`),
    enabled: id !== null,
    refetchInterval: (q) => (q.state.data && songActive(q.state.data) ? 3000 : false),
  })

export function useStartSong() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (body: SongBody) => api<Song>(`${BASE}/songs`, { method: 'POST', body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: songKeys.all }),
  })
}

/** A new song with the lyrics, style and settings of the source, a new seed and (by default) the same score. */
export function useVarySong() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ id, ...body }: VaryBody & { id: string }) =>
      api<Song>(`${BASE}/songs/${encodeURIComponent(id)}/vary`, { method: 'POST', body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: songKeys.all }),
  })
}

/** Deletes the record and its audio (409 while a playlist uses the audio). */
export function useDeleteSong() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(`${BASE}/songs/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    onSuccess: async () => {
      await qc.invalidateQueries({ queryKey: songKeys.all })
      await qc.invalidateQueries({ queryKey: ['media'] })
    },
  })
}

/** The score alone: answers with the task to follow (its `resultJson` is a {@link ScoreResult}). */
export const useStartScore = () =>
  useMutation({ mutationFn: (body: ScoreBody) => api<{ taskId: string; state: JobState }>(`${BASE}/scores`, { method: 'POST', body }) })

/** Puts the audio of a song at the end of a playlist, as a new track; answers with the whole list of tracks. */
export function useAddSongToPlaylist() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ playlistId, ...body }: { playlistId: string; songId: string; title?: string }) =>
      api<Track[]>(`${BASE}/playlists/${encodeURIComponent(playlistId)}/tracks/from-song`, { method: 'POST', body }),
    onSuccess: (_, v) => qc.invalidateQueries({ queryKey: ['music', 'playlists', v.playlistId] }).then(() => qc.invalidateQueries({ queryKey: ['music', 'playlists'], exact: true })),
  })
}

/** Undo of "put in a playlist": removes the track that was just added. */
export const removeTrack = (playlistId: string, trackId: string) =>
  api<Track[]>(`${BASE}/playlists/${encodeURIComponent(playlistId)}/tracks/${encodeURIComponent(trackId)}`, { method: 'DELETE' })

/** The models of the engine, as the model store knows them (YuE2 is two: the language model and the decoder). */
export function useSongModels(engineId: string | undefined) {
  const models = useModels()
  const list: ModelInfo[] = engineId ? (models.data?.items.filter((m) => m.engineId === engineId) ?? []) : []
  return {
    list,
    loaded: models.isSuccess,
    needLicense: list.filter((m) => !m.licenseAccepted),
    needWeights: list.some((m) => m.state !== 'Ready'),
  }
}
