using Microsoft.AspNetCore.Http;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Media;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

/// <summary>An audio file turned into a library file, ready to become a take.</summary>
public sealed record ImportedAudio(string FileName, MediaAsset Media);

/// <summary>
/// Puts audio files into a playlist: each file goes into the media library, then files are grouped into tracks by name
/// (<see cref="TrackNames"/>: <c>01 - Title.mp3</c> gives rank 1 and title "Title", and a trailing <c>(2)</c> is the same track).
/// A file whose title is one of the tracks already there becomes a take of it, any other file a new track, placed after the
/// existing ones in rank order. With a <c>trackId</c> every file is a take of that track instead.
/// </summary>
public sealed class ImportService(IMediaStore media, PlaylistService playlists)
{
    public const int MaxFolderFiles = 500;
    public const int MaxSourceChars = 8000;

    /// <summary>Files read from a folder of the server; the same pipeline as an upload.</summary>
    public async Task<ImportResultDto> ImportFolderAsync(Guid accountId, Guid playlistId, string path, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(path) || !Path.IsPathFullyQualified(path))
        {
            throw new MusicException(400, "'path' must be the absolute path of a folder.");
        }

        if (!Directory.Exists(path))
        {
            throw new MusicException(404, "Folder not found on the server.");
        }

        var files = Directory.EnumerateFiles(path).Take(MaxFolderFiles + 1).ToList();
        if (files.Count > MaxFolderFiles)
        {
            throw new MusicException(400, $"The folder holds more than {MaxFolderFiles} files.");
        }

        var imported = new List<ImportedAudio>();
        var skipped = new List<SkippedFileDto>();
        string? description = null;
        foreach (var file in files.Order(StringComparer.OrdinalIgnoreCase))
        {
            var name = Path.GetFileName(file);
            if (TrackNames.IsDescriptionFile(name))
            {
                description ??= await ReadTextAsync(file, ct);
            }
            else if (!MediaTypes.TryFromFileName(name, out var kind, out _) || kind != MediaKind.Audio)
            {
                skipped.Add(new SkippedFileDto(name, "Not an audio file."));
            }
            else
            {
                // The library moves what it imports, and the folder is not ours: the file is copied first (copy semantics, unlike LoRA imports).
                var copy = media.NewScratchPath(Path.GetExtension(name));
                try
                {
                    File.Copy(file, copy, overwrite: true);
                    imported.Add(new ImportedAudio(name, await media.ImportFileAsync(accountId, copy, name, ct)));
                }
                catch (MediaException e)
                {
                    skipped.Add(new SkippedFileDto(name, e.Message));
                }
                finally
                {
                    File.Delete(copy);
                }
            }
        }

        return await AddAsync(accountId, playlistId, null, imported, skipped, description, ct);
    }

    /// <summary>Uploads: every file of the form is imported (the text file of the source video sets the playlist source).</summary>
    public async Task<ImportResultDto> ImportUploadsAsync(Guid accountId, Guid playlistId, Guid? trackId, IFormFileCollection files, CancellationToken ct)
    {
        var imported = new List<ImportedAudio>();
        var skipped = new List<SkippedFileDto>();
        string? description = null;
        foreach (var file in files)
        {
            if (TrackNames.IsDescriptionFile(file.FileName))
            {
                using var reader = new StreamReader(file.OpenReadStream());
                description ??= Truncate(await reader.ReadToEndAsync(ct));
                continue;
            }

            try
            {
                await using var content = file.OpenReadStream();
                imported.Add(new ImportedAudio(file.FileName, (await media.ImportAsync(accountId, content, file.FileName, ct)).Media));
            }
            catch (MediaException e)
            {
                skipped.Add(new SkippedFileDto(file.FileName, e.Message));
            }
        }

        return await AddAsync(accountId, playlistId, trackId, imported, skipped, description, ct);
    }

    private async Task<ImportResultDto> AddAsync(
        Guid accountId, Guid playlistId, Guid? trackId, List<ImportedAudio> imported, List<SkippedFileDto> skipped, string? description, CancellationToken ct)
    {
        var done = new List<ImportedFileDto>();
        var tracks = await playlists.EditAsync(accountId, playlistId, async (db, list) =>
        {
            var wanted = trackId is { } id ? list.FirstOrDefault(t => t.Id == id) ?? throw new MusicException(404, "Track not found.") : null;
            var inPlaylist = list.SelectMany(t => t.Takes).ToHashSet();
            // Rank order, then name without extension ("Song" before "Song (1)"); files without a rank come last.
            var ordered = imported
                .Select(f => (File: f, Name: TrackNames.Parse(f.FileName)))
                .OrderBy(x => x.Name.Rank ?? int.MaxValue)
                .ThenBy(x => Path.GetFileNameWithoutExtension(x.File.FileName), StringComparer.OrdinalIgnoreCase);
            foreach (var (file, name) in ordered)
            {
                if (!inPlaylist.Add(file.Media.Id))
                {
                    skipped.Add(new SkippedFileDto(file.FileName, "Already in this playlist."));
                    continue;
                }

                var key = TrackNames.Key(name.Title);
                var track = wanted ?? list.FirstOrDefault(t => TrackNames.Key(t.Title) == key || TrackNames.Key(t.OriginalTitle) == key);
                var created = track is null;
                if (track is null)
                {
                    track = new PlaylistTrack
                    {
                        AccountId = accountId,
                        PlaylistId = playlistId,
                        Position = list.Count,
                        Title = PlaylistService.TitleOf(Chapters.OneLine(name.Title)),
                        OriginalTitle = Chapters.OneLine(name.Title),
                    };
                    list.Add(track);
                }

                PlaylistService.AddTake(track, file.Media.Id);
                done.Add(new ImportedFileDto(file.FileName, file.Media.Id, track.Id, created));
            }

            if (description is { Length: > 0 })
            {
                var playlist = await db.Set<Playlist>().OwnedBy(accountId).FirstAsync(p => p.Id == playlistId, ct);
                playlist.Source = playlist.Source.Length == 0 ? description : playlist.Source;
            }
        }, ct);
        return new ImportResultDto(done, skipped, [.. tracks.Select(Views.ToDto)]);
    }

    private static async Task<string> ReadTextAsync(string path, CancellationToken ct) => Truncate(await File.ReadAllTextAsync(path, ct));

    private static string Truncate(string text)
    {
        var clean = text.TrimStart('﻿').Trim();
        return clean.Length <= MaxSourceChars ? clean : clean[..MaxSourceChars];
    }
}
