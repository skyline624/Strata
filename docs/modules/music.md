# Music module — playlists (batch A), songs (batch B) and the contract for the web

Module id `music`, API key scope `music`, routes `/api/music/...`, OpenAPI tag `Music`, folder `modules/music/ServeurIa.Modules.Music`.
Spec of the batches: `docs/modules/video.md`, "Next batches", "Batch A — playlists" and "Batch B — music (YuE2)". "Écoute"
(batch C) joins the same module later, under `/api/music/listen`. Songs live under `/api/music/songs` (see **Songs** below); a song
or a take of any origin becomes a take of a playlist track through `POST /api/music/playlists/{id}/tracks/{trackId}/takes`
(a take is only a library audio file id), and a finished song becomes a new track through `POST /api/music/playlists/{id}/tracks/from-song`.

Product: rebuild the playlist of a YouTube music video with Suno takes. Import the tracks (and the takes) of the source playlist,
retain one take per track, assemble them with a cross-fade and the YouTube chapters, then publish: background (an image or a video
that is imported; generating it comes with the Image/LTX batches), thumbnail, titles, scene prompt, description, video. All the state is on
the server (no browser draft). Everything is CPU work (ffmpeg, SkiaSharp) or the local LLM; no GPU engine is started for a playlist.
Songs are the only GPU work of the module (YuE2, engine `music-yue2`).

## Conventions

- JSON in camelCase, enums as strings, ids are GUIDs, times are ISO 8601. Optional values that have none are `null` in these responses.
- Access: a console user (cookie, with the `X-CSRF` header for writes) or an API key with the `music` scope (`mcp` too for the MCP tools).
  A key with the `music` scope may also read and stream library files (`GET /api/media/...`), to fetch the audio, video and thumbnail.
- A playlist of another account is "not found" (404), like any unknown id. Errors are ProblemDetails: `{ "title": "...", "status": 400 }`;
  `title` is a sentence for the user.
  - 400 bad input (blank name, format, fade, loop mode, colour, position, a take that is not audio, more than 60 tracks to assemble...).
  - 403 only for `import-folder` without an admin account.
  - 404 unknown playlist, track, take or media.
  - 409 a state that forbids it: no retained take, nothing assembled, no background, a job of that kind already running, an unused file wanted.
  - 415 or 413 from the library for a file that is not audio or too large (inside `skipped`, see import).
- Files live in the shared library: ids are `MediaAsset` ids (`/api/media/{id}`, `/api/media/{id}/info`, `/api/media?kind=audio`).
  A library file used by a playlist (a take, the assembled audio, the background, the video, the thumbnail) cannot be deleted
  (`DELETE /api/media/{id}` answers 409): release it first.
- Long work is a Batch task (`GET /api/tasks/{taskId}`, SSE `GET /api/tasks/{taskId}/events`, `POST /api/tasks/{taskId}/cancel`).
  The playlist also keeps the last task, state and error of each job, so a page can be reloaded: poll `GET /api/music/playlists/{id}` and
  read `assembly.job`, `publication.video`, `publication.draft`: `{ "state": null|"Queued"|"Running"|"Succeeded"|"Failed"|"Cancelled", "taskId": guid|null, "error": string|null }`.
  A restart of the brain turns Queued and Running jobs into Failed ("interrupted by restart").

## Objects

### Playlist (`PlaylistDto`)

```json
{
  "id": "guid",
  "name": "Retro mix",
  "source": "https://youtu.be/abc\nNEON NIGHTS | 1 Hour Mix\nthe description of the original video",
  "state": "draft",
  "trackCount": 12,
  "retainedCount": 12,
  "assembly": {
    "format": "mp3",
    "fadeSeconds": 0,
    "mediaId": null,
    "job": { "state": null, "taskId": null, "error": null }
  },
  "chaptersText": "00:00 Chrome Dawn\n03:12 Night Pulse",
  "publication": {
    "videoTitle": "",
    "videoTitleProposals": [],
    "description": "",
    "scenePrompt": "",
    "motionPrompt": "",
    "backgroundMediaId": null,
    "loopMode": "xfade",
    "loopFadeSeconds": 1,
    "thumbnail": { "title": "", "subtitle": "", "color": "#ff3ec8", "position": "bottom", "mediaId": null },
    "videoMediaId": null,
    "video": { "state": null, "taskId": null, "error": null },
    "draft": { "state": null, "taskId": null, "error": null }
  },
  "createdAt": "...",
  "updatedAt": "...",
  "tracks": [ /* TrackDto[], ordered; null in a list */ ]
}
```

- `state`: `running` while any job runs; else `rendered` (the video exists), `assembled` (the audio exists) or `draft`.
- `source`: plain text. The first line that is not a link is the title of the original video: the model is told never to reuse it.
- `assembly.format`: `mp3` or `wav`. `fadeSeconds`: 0 to 10. `loopMode`: `xfade`, `pingpong` or `plain`. `loopFadeSeconds`: 0 to 3.
- `thumbnail.position`: `top`, `center` or `bottom`; `color`: `#rgb` or `#rrggbb`.
- `chaptersText` is written by each assembly and may be edited (`PATCH`).

### Track (`TrackDto`)

```json
{
  "id": "guid", "playlistId": "guid", "position": 0,
  "title": "Chrome Dawn", "originalTitle": "Original Song", "artist": "", "notes": "slow synth, 118 bpm",
  "takes": ["mediaId", "mediaId"],
  "retainedTakeMediaId": "mediaId",
  "titleProposals": ["Night Pulse", "Glass Rain"]
}
```

- `position` is 0-based and kept contiguous. `title` is what the new playlist and the chapters say; `originalTitle` the title in the source
  playlist (never reused by the model). `notes` is free text that is also given to the model as the description of the sound.
- `takes` are library audio file ids; the same file may be a take of two tracks. The first take added to a track is retained until
  another one is chosen. A track without a retained take is left out of the assembly.
- `titleProposals`: written by the drafting, never applied by itself: the page offers them, a click `PATCH`es `title`.

## Playlists

| Route | Body | Answer |
|---|---|---|
| `POST /api/music/playlists` | `{ name, source?, format?, fadeSeconds? }` | 201 `PlaylistDto` (`tracks: []`) |
| `GET /api/music/playlists?limit=&offset=` | | 200 `PlaylistDto[]`, most recently changed first, 50 by default, 200 at most; `tracks` is `null` |
| `GET /api/music/playlists/{id}` | | 200 `PlaylistDto` with `tracks` |
| `PATCH /api/music/playlists/{id}` | any of `name, source, format, fadeSeconds, chaptersText, videoTitle, description, scenePrompt, motionPrompt, loopMode, loopFadeSeconds, thumbnailTitle, thumbnailSubtitle, thumbnailColor, thumbnailPosition` (a missing field is unchanged; `""` clears a text) | 200 `PlaylistDto` |
| `PUT /api/music/playlists/{id}/background` | `{ mediaId }` an image or a video of the library, or `{ "mediaId": null }` to clear | 200 `PlaylistDto` |
| `DELETE /api/music/playlists/{id}` | | 204. Cancels its running tasks; the files stay in the library |

Limits: `name` 1 to 100 characters; `videoTitle` 200; `description` 5000; `scenePrompt`, `motionPrompt` 2000; a track title 200.

## Tracks and takes

Every route below answers with the **whole list of tracks** of the playlist (`TrackDto[]`, in order) unless said otherwise, so a page
replaces its list with the answer. Routes are under `/api/music/playlists/{id}`.

| Route | Body | Notes |
|---|---|---|
| `GET /tracks` | | the tracks |
| `POST /tracks` | `{ title, originalTitle?, artist?, notes? }` | an empty track at the end |
| `PATCH /tracks/{trackId}` | any of `{ title, originalTitle, artist, notes }` | `title` cannot be blank |
| `DELETE /tracks/{trackId}` | | the takes stay in the library |
| `PUT /tracks/order` | `{ trackIds: [every track id, in the new order] }` | 400 unless it is a permutation |
| `POST /tracks/merge` | `{ intoTrackId, trackIds: [others] }` | their takes go into `intoTrackId` (which keeps its title and retained take), the others are removed |
| `POST /takes/move` | `{ mediaId, toTrackId }` | moves the take from the track that holds it. The track it leaves is removed when that was its last take. The retained mark follows the take only when the target has none |
| `POST /tracks/{trackId}/takes` | `{ mediaIds: [library audio ids] }` | adds existing library audio as takes (404 unknown, 400 not audio) |
| `DELETE /tracks/{trackId}/takes/{mediaId}` | | removes a take from the track (not from the library); clears the retained mark if it was that take |
| `PUT /tracks/{trackId}/retained` | `{ mediaId }` one of the takes of the track, or `null` for none | 400 when it is not a take of the track |

### Import

`POST /tracks/import` — **multipart/form-data**, one part per audio file, all named `files` (as many files as wanted, a whole folder
at once). Optional text part `trackId`: then every file is a take of that track, whatever its name. Each file goes into the media
library (de-duplicated by content per account), then files are grouped into tracks by name, the rules of the old product:

- `01 - Title.mp3`, `1_Title.wav`, `01. Title.mp3` is rank 1, title "Title". A file without a leading number has no rank and comes after
  the ranked ones, by name. A trailing ` (2)` is not part of the title (second download of a take).
- Files whose titles are equal (ignoring case, accents and punctuation) are takes of one track; a file whose title is the title (or the
  original title) of a track already in the playlist is a take of that track; any other file is a new track at the end.
  A new track gets `title` and `originalTitle` = the title read from the name.
- A text file called `... titre et description.txt` is read as the source of the playlist (kept in `source` when it is empty): the
  first line is the title of the original video, the rest its description.
- A file already among the takes of the playlist is skipped, a file that is not audio (or not readable) too.

Answer 200:

```json
{
  "imported": [ { "fileName": "01 - Alpha.mp3", "mediaId": "guid", "trackId": "guid", "newTrack": true } ],
  "skipped":  [ { "fileName": "cover.pdf", "reason": "Unsupported file type. Use one of: .aac, ..." } ],
  "tracks": [ /* TrackDto[] */ ]
}
```

400 without any file or when the body is not multipart; 404 for an unknown `trackId`. Kestrel's 30 MB body cap is lifted for this route (8 GiB).

`POST /tracks/import-folder` — **administrators only** (403 otherwise). Body `{ "path": "/absolute/folder/on/the/server" }`
(400 if relative, 404 if missing, 400 above 500 files). Top-level files only; same rules and same answer as the upload. The files are
**copied** into the library (the library moves what it imports and the folder is not ours, so no file of the folder is touched).

## Assembly

`POST /assemble` — body optional `{ format?: "mp3"|"wav", fadeSeconds?: 0..10 }`; what is given is kept as the playlist setting.
Answer **202** `PlaylistDto` (`assembly.job.state` = `Queued`, `assembly.job.taskId`).

Rules: the retained takes, in track order; tracks without a retained take are left out; 1 to 60 tracks (409 when none, 400 above 60); every
track needs a title; the fade is at most half of the shortest track (400, checked again on the real lengths). 409 while an assembly runs.

What it does: each take becomes 48 kHz stereo FLAC (exact lengths), then `acrossfade` with `c1=qsin:c2=qsin` of `fadeSeconds`
(`concat` when 0), mp3 320 kb/s (`libmp3lame`) or 16-bit wav; the file is imported into the library as `"<playlist name>.<format>"`.
Chapters: track `i` starts at the end of the previous one minus the fade; times are cut to the second (`MM:SS`, `H:MM:SS` from an hour).
At the end `assembly.mediaId` and `chaptersText` are set (the previous audio stays in the library, unprotected).

Task: module `music`, kind `assembly`, Batch. Stages in `stage`: `normalize n/N` (progress 0 to 35), `assemble` (35 to 97, from ffmpeg), `import` (98),
`done` (100). Result JSON (`resultJson` of the task):

```json
{ "playlistId": "guid", "mediaId": "guid", "durationSeconds": 756.3,
  "chaptersText": "00:00 Alpha\n03:00 Beta",
  "chapters": [ { "trackId": "guid", "startSeconds": 0, "timestamp": "00:00", "title": "Alpha" } ],
  "omittedTrackIds": [ "guid" ] }
```

## Video, thumbnail

`PUT /background` first (an image, or a clip), then `POST /video` — body optional `{ loopMode?: "xfade"|"pingpong"|"plain", loopFadeSeconds?: 0..3 }`
(kept as the playlist setting). Answer **202** `PlaylistDto` (`publication.video`).

Rules (409 `assemble first` / `choose a background first` / a job running, 400 for the rest): needs the assembled audio (at most 4 hours) and
a background. A background **clip** longer than 30 s is only allowed with `plain`; with `xfade` the fade is at most half of the clip.

What it does: 1920x1080 at 30 fps. The background is framed to fill (crop, no bands), BT.709. **The loop is encoded once** (x264, crf 18,
`-bf 0`) then **repeated with `-c:v copy`** under the audio, which is the only thing encoded (AAC 320 kb/s, 48 kHz), `-shortest`,
`faststart`. A still image gives a 10 s loop. A clip loops as `plain` (as it is), `pingpong` (then reversed, without repeating the end
frames) or `xfade` (its end melts into its start by `loopFadeSeconds`, so the last frame leads to the first). The result is
imported as `"<video title or name>.mp4"`; `publication.videoMediaId` is set.

Task: kind `video`, Batch. Stages: `loop` (0 to 9), `encode` (10 to 97), `import` (99), `done` (100). Result `{ "playlistId", "mediaId", "durationSeconds" }`.

`POST /thumbnail` — body optional `{ title?, subtitle?, color?, position?, imageMediaId? }`. Made **at once** (a fraction of a second, no task), answer
**200** `PlaylistDto`: `publication.thumbnail.mediaId` is the new JPEG of the library (1280x720, 4:4:4, under 2 MB, quality lowered until it fits).
Source image: `imageMediaId`, else the background (the first frame of a clip). Texts: the body, else those kept on the playlist, else the
video title (or the name) cut at its `|`: before it the title, after it the subtitle. The texts and the colour are kept on the playlist for next time.
Limits: title 1 to 80 characters, subtitle 100, colour `#rgb`/`#rrggbb`, position `top|center|bottom`. 409 without a background or image.
Look: the image cropped to fill, a dark veil on the side of the text, a neon halo of the colour, the title in capitals (Audiowide, white, dark
outline) on one or two lines as big as it fits (up to 150 pt), the subtitle smaller under it.

## Drafting (local LLM)

`POST /draft` — body optional `{ parts?: ["trackTitles","videoTitles","scene","description"], trackIds?: [guid], model?: string }`. All four
parts when omitted; `trackIds` restricts `trackTitles` to those tracks; `model` is an LLM model id (any LLM engine by default).
Answer **202** `PlaylistDto` (`publication.draft`). 400 unknown part, 409 without tracks (a description alone needs none), 404 unknown track.

What it writes (the model answers JSON; the answer is checked and the model is asked up to 3 times):

| Part | Writes | Rules |
|---|---|---|
| `trackTitles` | `track.titleProposals` (up to 5 per track) | English, 1 to 4 words (60 characters at most); never the original title of this track or of any track, the source title, nor a title already chosen for another track (a title that differs from its `originalTitle`); no artist name |
| `videoTitles` | `publication.videoTitleProposals` (up to 5) | "NAME \| 2 Hour Genres Mix" form, 110 characters at most; never the source title, the original track titles or the examples of the prompt |
| `scene` | `publication.scenePrompt` (an image prompt, 40 to 80 words) and `motionPrompt` (a seamless-loop movement, under 40 words) | no text, no person, no brand |
| `description` | `publication.description` = video title, the hook (two paragraphs, 60 to 110 words), `📻 Playlist:` and `chaptersText`, `Perfect for: ...` | the source description is given as forbidden text, never as a model |

Titles are proposals only (the page applies one with `PATCH`); the scene and the description **overwrite** their fields. Results are saved as
they come, so a failed drafting keeps what was done; `publication.draft.error` says which part failed ("The model did not give a usable answer for ... after 3 attempts.").
The model does not get the audio: it works from the titles, the `notes` of the tracks, the durations and the source text.

How it runs: kind `draft`, Batch task; each call is `ILlmClient` with temperature 0.9, a JSON answer and no thinking, taking an **Interactive** lease of an
LLM engine for the length of its answer (a person waits at the screen), released between calls so GPU jobs interleave (leases are not preempted;
an engine that has to be started or swapped makes the first call wait). Stages: `track titles n/N`, `video titles`, `scene`, `description`, `done`.
Result `{ "playlistId", "parts": ["trackTitles", ...] }`. An engine that cannot start makes the task fail with the engine message (`publication.draft.error`), not the route.

## Songs (YuE2)

Song generation with YuE2 (3B): lyrics with section tags and style tags in, a WAV out (48 kHz stereo, 16 bit, imported into the library).
**YuE2 is CC BY-NC 4.0: non-commercial use only.** The model sits behind a licence acceptance (see `GET /api/music/models`:
`licenseAccepted`) and the UI shows a "non-commercial use" banner. YuE2 sings English and Chinese best.

A song is a record (`Song`, table `music_Songs`) with a Batch task, exactly like an image generation: the request is checked first (a bad one
is refused with no task and no record), the record is `Queued`, then the task leases the engine of the model through the scheduler and holds
the lease for the length of the call only. Cancelling the task (or deleting the song) cancels the gRPC call, which stops the engine and frees
the lease. A restart of the brain turns `Queued` and `Running` songs into `Failed` ("interrupted by restart").

### Song (`SongDto`)

```json
{
  "id": "guid",
  "engineId": "music-yue2",
  "modelId": "yue2-3b",
  "lyrics": "[verse]\nNeon rain on the avenue\n[chorus]\nOh oh oh",
  "style": "synth pop, female voice, 120 bpm",
  "abcScore": "X:1\nT:...",
  "chainOfThought": "full",
  "steps": 30,
  "cfg": null,
  "seed": 1234,
  "state": "Succeeded",
  "taskId": "guid",
  "mediaId": "guid",
  "durationSeconds": 53.9,
  "warnings": [],
  "parentSongId": null,
  "createdAt": "...", "endedAt": "...", "error": null
}
```

- `state`: `Queued`, `Running`, `Succeeded`, `Failed`, `Cancelled` (what the Image module uses). `endedAt` is set on the last three; `error` on `Failed`
  (the engine message, or "interrupted by restart").
- `abcScore`: the score given by the caller, then, once the song is made, the score the engine actually used (the given one, or the one the
  model wrote). `null` until then when none was given, and `null` for good with `chainOfThought: "off"` (no planning, no score).
- `seed`: the seed asked for, else (once done) the one the engine used. `cfg` stays `null` when not given (the engine's default).
- `mediaId` / `durationSeconds`: set when the song succeeds. The audio is `GET /api/media/{mediaId}` (a `music` key may read it).
- `warnings`: what the engine noticed in the lyrics (`metrics_json.warnings`, e.g. no `[verse]`/`[chorus]` tag, accented letters), set when the song succeeds; `[]` otherwise.
- `parentSongId`: the song a variation comes from (a plain id: the parent may have been deleted since).

### Routes

| Route | Body | Answer |
|---|---|---|
| `GET /api/music/models` | | 200 `MusicModel[]`: `{ id, engineId, state, licenseAccepted, languages, maxSeconds }`. `state` and `licenseAccepted` come from the model store (as for the video and image models); `languages` (`["en","zh"]`) and `maxSeconds` are `null` until a running engine has reported them (the brain never starts an engine to ask). One entry per music engine, named by the **first model of its manifest** (`yue2-3b`); the other models of the engine (`yue2-vae`, the decoder, the second required half) are its parts and are not listed: `state` is the combination of all of them (`Ready` only when every part is, `Failed`/`Downloading`/`Verifying` as soon as one is, else `Pending`) and `licenseAccepted` is true only when every part's licence is accepted. Install and accept each part through `/api/models/{engineId}/{modelId}/...`. Routing a song to the engine passes the requested model (`yue2-3b`) only: the brain writes `SERVEURIA_MODELS_JSON` for that one model (no clash between the two `model.safetensors`), and the engine reads `{modelsDir}/<model id>/<path>` |
| `POST /api/music/songs` | `SongBody` (below) | **202** `SongDto` (`state` `Queued`, `taskId`), `Location` of the song |
| `GET /api/music/songs?state=&limit=&offset=` | | 200 `SongDto[]`, newest first, 50 by default and 200 at most; `state` is one of the states (case-insensitive) |
| `GET /api/music/songs/{id}` | | 200 `SongDto` |
| `DELETE /api/music/songs/{id}` | | 204. Cancels the task when it is unfinished; **deletes the record and its audio from the library** (like an image generation). 409 when a playlist uses the audio (remove the track first). Audio that another song of the account also holds (same bytes) stays |
| `POST /api/music/songs/{id}/vary` | optional `{ seed?, keepScore? }` | **202** `SongDto`: a new song with the lyrics, style, steps, cfg, chain of thought and model of the source, `parentSongId` = the source, a new seed (random, always different from the source's, unless given) and the **same score** (`abcScore` of the source) so that the melody and structure stay; `"keepScore": false` lets the model write a new one. Any state of the source works (a failed song can be retried) |
| `POST /api/music/scores` | `ScoreBody` (below) | **202** `{ "taskId": "guid", "state": "Queued" }`. The ABC score alone, no audio and no record: it is the **task** (`GET /api/tasks/{taskId}`, SSE, cancel) whose `resultJson` is `{ "abcScore": "X:1...", "seed": 3, "metricsJson": "..." }`. The caller may edit the score and give it as `abcScore` of a song. Chosen over a synchronous 200 because it is still a GPU call that waits for the lease and may need the engine started |
| `POST /api/music/playlists/{id}/tracks/from-song` | `{ songId, title? }` | 200 the whole list of tracks (like the other track routes) |

`SongBody`:

| Field | Rules |
|---|---|
| `lyrics` | required (not blank), at most 10 000 characters. Section tags such as `[verse]`, `[chorus]` |
| `style` | required, at most 2 000 characters: genre, mood, instruments, voice |
| `model` | model id; the first available one when omitted. 404 when unknown |
| `abcScore` | optional ABC score to follow, at most 12 000 characters; the model writes its own when omitted. 400 with `chainOfThought: "off"` |
| `chainOfThought` | `full` (default), `melody` or `off` (case-insensitive) |
| `steps` | 4 to 100, default 30 |
| `cfg` | 1 to 3, omitted = the engine's default |
| `seed` | integer 0 or more, omitted = random (reported once done) |

`ScoreBody`: `{ model?, lyrics?, style, chainOfThought?, seed? }`: `style` required, `lyrics` optional here (at most 10 000), `chainOfThought` `full` (default) or
`melody` (400 with `off`: no planning, no score), same `seed` rule. The limits come from the old studio (`style` 2000, `lyrics` 10000, ABC 12000, steps 4–100, cfg 1–3).

All refusals are ProblemDetails: 400 (limits, unknown chain of thought, unknown `state`), 404 (unknown model, song or playlist), 409 (the audio is used, or the song has no audio yet),
503 when no music model is available or the module is disabled, 502 when the engine fails at the call.

**Put a song in a playlist.** `POST /api/music/playlists/{id}/tracks/from-song` with `{ songId, title? }` adds a **new track at the end** whose only (and retained)
take is the song's audio. `title` defaults to the first lyrics line that is not a section tag (80 characters at most; "Song" when there is none) and `notes` to the song's style (the
description of the sound the drafting gives the model). 409 while the song has no audio, 404 for another account's song. To add the audio as a take of an existing track, use
`POST .../tracks/{trackId}/takes` with `{ mediaIds: [song.mediaId] }`. The same audio may be a take of several tracks.

**Library protection.** The audio of a song cannot be deleted through `DELETE /api/media/{id}` (409): delete the song. While a playlist holds it, the song cannot be deleted either.

### Task of a song

Task: module `music`, kind `song` (`score` for a score), priority Batch. `stage` is exactly the engine's stage, then `import` and `done`:

| `stage` | Bar (`progressDone`, 0 to 100) | Notes |
|---|---|---|
| `queued` | 0 | waiting for the engine (the lease) |
| `abc` | 0 to 10 | the model writes the score; absent when a score is given or with `chainOfThought: "off"` |
| `tokens` | 10 to 70 | |
| `synthesis` | 70 to 90 | |
| `decode` | 90 to 97 | |
| `import` | 98 | the WAV goes into the library |
| `done` | 100 | |

The stage has no `n/N` (the web draws the bar from `progressDone`). Result JSON of a song: `{ "songId", "mediaId", "durationSeconds", "seed", "abcScore", "metricsJson" }`.
A score task only goes through `queued`, `abc` and `done`.

## MCP tools (scopes `mcp` + `music`)

| Tool | Arguments | Result |
|---|---|---|
| `music_list_playlists` | `limit?` (1 to 100, default 20) | `{ playlists: [{ id, name, state, trackCount, retainedCount, assemblyMediaId?, assemblyUrl?, videoMediaId?, videoUrl?, thumbnailMediaId?, thumbnailUrl?, chaptersText, videoTitle, updatedAt }] }` |
| `music_assemble_playlist` | `playlist_id`, `format?`, `fade_seconds?` | `{ id: playlistId, taskId, state }`, then poll the list until `state` is `assembled` |
| `music_draft_publication` | `playlist_id`, `parts?: string[]`, `model?` | `{ id: playlistId, taskId, state }` |
| `music_generate_song` | `lyrics`, `style`, `model?`, `abc_score?`, `chain_of_thought?`, `steps?`, `cfg?`, `seed?` | `{ id: songId, taskId, state }`, then poll `music_list_songs` until `state` is `Succeeded` |
| `music_list_songs` | `state?`, `limit?` (1 to 100, default 20) | `{ songs: [{ id, model, state, style, lyrics, abcScore?, seed?, mediaId?, mediaUrl?, durationSeconds?, parentSongId?, error?, createdAt }] }`, newest first |

## Technical notes

- Entities (`IAccountOwned`, migration `Music`): `music_Playlists`, `music_PlaylistTracks`. Takes are a JSON list of media ids on the track. `IMediaUsage` protects every
  media id a playlist holds. Songs: `music_Songs` (migration `MusicSongs`), a second `IMediaUsage` protects the audio of every song.
- Engine contract: `protos/music/v1/music.proto` (`GenerateSong` streams `SongEvent`, `GenerateScore` streams `ScoreEvent`, `ListModels`). The brain gives the engine
  `output_path` (a scratch file of the shared volume) and imports it when the result arrives; the engine's `abc_score` and `seed` are kept on the song. Manifest
  `modules/music/engines/yue2/engine.yaml` (engine `music-yue2`, 1 GPU, models `yue2-3b` and `yue2-vae`).
- LLM client: `ILlmClient.CompleteAsync` gained `LlmOptions` (`Temperature`, `Json`, `ReasoningOff`, `Stop`), mapped to `GenerateRequest.sampling`, `stop` and
  `reasoning_effort = "none"` (the engines read it as "no thinking"; the contract lists low/medium/high). There is no JSON field in `llm.proto`: `Json` adds an
  instruction to the leading system message and the caller validates the answer (`LlmJson.TryParseObject`), as the drafting does.
- Thumbnail font: Audiowide (SIL OFL 1.1) is embedded in the module assembly, licence text in `Fonts/OFL.txt`, listed in `THIRD_PARTY_NOTICES.md`.
  SkiaSharp with the headless Linux natives draws it.
- Tests: `tests/ServeurIa.Tests/Music/` (real ffmpeg on tones and pictures made by the tests; the FakeEngine LLM answers `<reply>text</reply>` found in the last user
  message, or a description of the request it received for `[fake:request]`). Songs: the FakeEngine implements `Music` (model `fake-music`, engine id `fake-music` in the
  test brain): the four stages, a quarter-second WAV whose pitch follows the seed, an ABC score that echoes the request (`%style=`, `steps= cfg= cot= seed=`), lyrics starting with
  `FAIL` fail, lyrics starting with `HOLD` stop after the first `tokens` tick until cancelled. `SongApiTests` (real scheduler, cancel, vary, scores, playlists, deletion rules,
  isolation, scopes, restart) and the song test of `MusicMcpTests`.
