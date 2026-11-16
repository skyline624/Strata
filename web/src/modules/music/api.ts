/**
 * Types and hooks of the Music module (playlists). They mirror the brain contract
 * (docs/modules/music.md, modules/music/ServeurIa.Modules.Music/Dtos.cs; routes under /api/music): keep them
 * aligned with the C# DTOs. Files are ids of the shared media library (`/api/media`).
 */
import { useMutation, useQueries, useQuery, useQueryClient } from '@tanstack/react-query'
import { api, apiUpload } from '../../api/client'
import type { MediaItem } from '../media/api'

const BASE = '/api/music/playlists'

export type JobState = 'Queued' | 'Running' | 'Succeeded' | 'Failed' | 'Cancelled'
export type PlaylistState = 'draft' | 'assembled' | 'rendered' | 'running'
export type AudioFormat = 'mp3' | 'wav'
export type LoopMode = 'xfade' | 'pingpong' | 'plain'
export type ThumbPosition = 'top' | 'center' | 'bottom'
export type DraftPart = 'trackTitles' | 'videoTitles' | 'scene' | 'description'

/** `JobDto`: the last task, state and error of one kind of job. */
export interface Job {
  state: JobState | null
  taskId: string | null
  error: string | null
}

export interface Track {
  id: string
  playlistId: string
  /** 0-based, contiguous. */
  position: number
  title: string
  originalTitle: string
  artist: string
  notes: string
  /** Library audio ids. */
  takes: string[]
  retainedTakeMediaId: string | null
  titleProposals: string[]
}

export interface Thumbnail {
  title: string
  subtitle: string
  color: string
  position: ThumbPosition
  mediaId: string | null
}

export interface Publication {
  videoTitle: string
  videoTitleProposals: string[]
  description: string
  scenePrompt: string
  motionPrompt: string
  backgroundMediaId: string | null
  loopMode: LoopMode
  loopFadeSeconds: number
  thumbnail: Thumbnail
  videoMediaId: string | null
  video: Job
  draft: Job
}

export interface Assembly {
  format: AudioFormat
  fadeSeconds: number
  mediaId: string | null
  job: Job
}

/** `PlaylistDto`; `tracks` is null in a list. */
export interface Playlist {
  id: string
  name: string
  source: string
  state: PlaylistState
  trackCount: number
  retainedCount: number
  assembly: Assembly
  chaptersText: string
  publication: Publication
  createdAt: string
  updatedAt: string
  tracks: Track[] | null
}

/** A playlist with its tracks (`GET /api/music/playlists/{id}`). */
export type PlaylistDetail = Playlist & { tracks: Track[] }

/** Fields of `PATCH /api/music/playlists/{id}`; a missing one is unchanged and "" clears a text. */
export interface PatchBody {
  name?: string
  source?: string
  format?: AudioFormat
  fadeSeconds?: number
  chaptersText?: string
  videoTitle?: string
  description?: string
  scenePrompt?: string
  motionPrompt?: string
  loopMode?: LoopMode
  loopFadeSeconds?: number
  thumbnailTitle?: string
  thumbnailSubtitle?: string
  thumbnailColor?: string
  thumbnailPosition?: ThumbPosition
}

export interface ThumbnailBody {
  title?: string
  subtitle?: string
  color?: string
  position?: ThumbPosition
  imageMediaId?: string
}

export interface ImportResult {
  imported: { fileName: string; mediaId: string; trackId: string; newTrack: boolean }[]
  skipped: { fileName: string; reason: string }[]
  tracks: Track[]
}

/** What the assembly task reports in `resultJson`. */
export interface AssemblyResult {
  playlistId: string
  mediaId: string
  durationSeconds: number
  chaptersText: string
  chapters: { trackId: string; startSeconds: number; timestamp: string; title: string }[]
  omittedTrackIds: string[]
}

/** Stages the brain reports, in order. */
export const ASSEMBLY_STAGES = ['normalize', 'assemble', 'import'] as const
export const VIDEO_STAGES = ['loop', 'encode', 'import'] as const

export const musicKeys = {
  playlists: ['music', 'playlists'] as const,
  playlist: (id: string) => ['music', 'playlists', id] as const,
  info: (mediaId: string) => ['music', 'media-info', mediaId] as const,
}

export const isActive = (j: Job | undefined) => j?.state === 'Queued' || j?.state === 'Running'
export const anyJobActive = (p: Playlist) =>
  isActive(p.assembly.job) || isActive(p.publication.video) || isActive(p.publication.draft)

export const usePlaylists = () =>
  useQuery({
    queryKey: musicKeys.playlists,
    queryFn: () => api<Playlist[]>(`${BASE}?limit=200`),
    refetchInterval: (q) => (q.state.data?.some((p) => p.state === 'running') ? 4000 : false),
  })

export const usePlaylist = (id: string) =>
  useQuery({
    queryKey: musicKeys.playlist(id),
    queryFn: () => api<PlaylistDetail>(`${BASE}/${encodeURIComponent(id)}`),
    refetchInterval: (q) => (q.state.data && anyJobActive(q.state.data) ? 4000 : false),
  })

/** Length of the files that are takes: `GET /api/media/{id}/info`, kept for good (a file never changes). */
export function useTakeInfo(mediaIds: string[]): Map<string, MediaItem> {
  const unique = [...new Set(mediaIds)]
  const results = useQueries({
    queries: unique.map((id) => ({
      queryKey: musicKeys.info(id),
      queryFn: () => api<MediaItem>(`/api/media/${encodeURIComponent(id)}/info`),
      staleTime: Infinity,
    })),
  })
  const map = new Map<string, MediaItem>()
  results.forEach((r, i) => {
    const id = unique[i]
    if (id && r.data) map.set(id, r.data)
  })
  return map
}

export const useMediaInfo = (mediaId: string | null) =>
  useQuery({
    queryKey: musicKeys.info(mediaId ?? ''),
    queryFn: () => api<MediaItem>(`/api/media/${encodeURIComponent(mediaId ?? '')}/info`),
    enabled: mediaId !== null,
    staleTime: Infinity,
  })

const at = (id: string, path = '') => `${BASE}/${encodeURIComponent(id)}${path}`

/** Puts a playlist answer in the cache of its page and refreshes the lists. */
function usePlaylistCache(id: string) {
  const qc = useQueryClient()
  return {
    set: (p: Playlist) => {
      qc.setQueryData(musicKeys.playlist(id), p)
      void qc.invalidateQueries({ queryKey: musicKeys.playlists, exact: true })
    },
    /** Every track route answers with the whole list of tracks. */
    setTracks: (tracks: Track[]) => {
      qc.setQueryData<PlaylistDetail>(musicKeys.playlist(id), (old) =>
        old ? { ...old, tracks, trackCount: tracks.length, retainedCount: tracks.filter((t) => t.retainedTakeMediaId).length } : old,
      )
      void qc.invalidateQueries({ queryKey: musicKeys.playlists, exact: true })
    },
    qc,
  }
}

export function useCreatePlaylist() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (body: { name: string; source?: string }) => api<PlaylistDetail>(BASE, { method: 'POST', body }),
    onSuccess: (p) => {
      qc.setQueryData(musicKeys.playlist(p.id), p)
      void qc.invalidateQueries({ queryKey: musicKeys.playlists, exact: true })
    },
  })
}

export function useDeletePlaylist() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(at(id), { method: 'DELETE' }),
    onSuccess: (_, id) => {
      qc.removeQueries({ queryKey: musicKeys.playlist(id) })
      return qc.invalidateQueries({ queryKey: musicKeys.playlists, exact: true })
    },
  })
}

export function usePatchPlaylist(id: string) {
  const cache = usePlaylistCache(id)
  return useMutation({
    mutationFn: (body: PatchBody) => api<PlaylistDetail>(at(id), { method: 'PATCH', body }),
    onSuccess: cache.set,
    // One at a time, in order: an older answer must not overwrite a newer one in the cache.
    scope: { id: `music-patch-${id}` },
  })
}

export function useSetBackground(id: string) {
  const cache = usePlaylistCache(id)
  return useMutation({
    mutationFn: (mediaId: string | null) => api<PlaylistDetail>(at(id, '/background'), { method: 'PUT', body: { mediaId } }),
    onSuccess: cache.set,
  })
}

/** The routes that answer with the tracks of the playlist. */
export function useTrackOps(id: string) {
  const cache = usePlaylistCache(id)
  const run = <V,>(fn: (v: V) => Promise<Track[]>) => ({ mutationFn: fn, onSuccess: cache.setTracks })
  const track = (trackId: string, path = '') => at(id, `/tracks/${encodeURIComponent(trackId)}${path}`)
  return {
    add: useMutation(
      run((body: { title: string; originalTitle?: string; artist?: string; notes?: string }) =>
        api<Track[]>(at(id, '/tracks'), { method: 'POST', body }),
      ),
    ),
    rename: useMutation(
      run(({ trackId, ...body }: { trackId: string; title?: string; notes?: string }) =>
        api<Track[]>(track(trackId), { method: 'PATCH', body }),
      ),
    ),
    remove: useMutation(run((trackId: string) => api<Track[]>(track(trackId), { method: 'DELETE' }))),
    order: useMutation({
      mutationFn: (trackIds: string[]) => api<Track[]>(at(id, '/tracks/order'), { method: 'PUT', body: { trackIds } }),
      onSuccess: cache.setTracks,
      // The list was already moved on screen: put the server's back when it refuses.
      onError: () => cache.qc.invalidateQueries({ queryKey: musicKeys.playlist(id) }),
    }),
    merge: useMutation(
      run((body: { intoTrackId: string; trackIds: string[] }) => api<Track[]>(at(id, '/tracks/merge'), { method: 'POST', body })),
    ),
    moveTake: useMutation(
      run((body: { mediaId: string; toTrackId: string }) => api<Track[]>(at(id, '/takes/move'), { method: 'POST', body })),
    ),
    addTakes: useMutation(
      run(({ trackId, mediaIds }: { trackId: string; mediaIds: string[] }) =>
        api<Track[]>(track(trackId, '/takes'), { method: 'POST', body: { mediaIds } }),
      ),
    ),
    removeTake: useMutation(
      run(({ trackId, mediaId }: { trackId: string; mediaId: string }) =>
        api<Track[]>(track(trackId, `/takes/${encodeURIComponent(mediaId)}`), { method: 'DELETE' }),
      ),
    ),
    retain: useMutation(
      run(({ trackId, mediaId }: { trackId: string; mediaId: string | null }) =>
        api<Track[]>(track(trackId, '/retained'), { method: 'PUT', body: { mediaId } }),
      ),
    ),
    cache,
  }
}

export interface UploadVars {
  files: File[]
  trackId?: string
  onProgress?: (fraction: number) => void
}

/** Upload audio files (multipart parts named `files`); the brain files them into tracks by name. */
export function uploadTracks(playlistId: string, { files, trackId, onProgress }: UploadVars): Promise<ImportResult> {
  const form = new FormData()
  if (trackId) form.append('trackId', trackId)
  for (const f of files) form.append('files', f, f.name)
  return apiUpload<ImportResult>(at(playlistId, '/tracks/import'), form, onProgress)
}

export function useImportFiles(id: string) {
  const cache = usePlaylistCache(id)
  return useMutation({
    mutationFn: (vars: UploadVars) => uploadTracks(id, vars),
    // A "titre et description" file may have filled the source: read the playlist again.
    onSuccess: (r) => {
      cache.setTracks(r.tracks)
      void cache.qc.invalidateQueries({ queryKey: musicKeys.playlist(id) })
    },
  })
}

/** Administrators only (403 otherwise). */
export function useImportFolder(id: string) {
  const cache = usePlaylistCache(id)
  return useMutation({
    mutationFn: (path: string) => api<ImportResult>(at(id, '/tracks/import-folder'), { method: 'POST', body: { path } }),
    onSuccess: (r) => {
      cache.setTracks(r.tracks)
      void cache.qc.invalidateQueries({ queryKey: musicKeys.playlist(id) })
    },
  })
}

export function useAssemble(id: string) {
  const cache = usePlaylistCache(id)
  return useMutation({
    mutationFn: (body: { format: AudioFormat; fadeSeconds: number }) => api<PlaylistDetail>(at(id, '/assemble'), { method: 'POST', body }),
    onSuccess: cache.set,
  })
}

export function useRenderVideo(id: string) {
  const cache = usePlaylistCache(id)
  return useMutation({
    mutationFn: (body: { loopMode: LoopMode; loopFadeSeconds: number }) => api<PlaylistDetail>(at(id, '/video'), { method: 'POST', body }),
    onSuccess: cache.set,
  })
}

export function useStartDraft(id: string) {
  const cache = usePlaylistCache(id)
  return useMutation({
    mutationFn: (body: { parts: DraftPart[]; trackIds?: string[] }) => api<PlaylistDetail>(at(id, '/draft'), { method: 'POST', body }),
    onSuccess: cache.set,
  })
}

/** Made at once on the server (no task): the final JPEG of the library. */
export function useRenderThumbnail(id: string) {
  const cache = usePlaylistCache(id)
  return useMutation({
    mutationFn: (body: ThumbnailBody) => api<PlaylistDetail>(at(id, '/thumbnail'), { method: 'POST', body }),
    onSuccess: cache.set,
  })
}
