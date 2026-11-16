using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Music;

/// <summary>Playlists, imports, regrouping, isolation, scope and media protection. The audio is made with ffmpeg: skipped when it is missing.</summary>
public sealed class MusicApiTests : IDisposable
{
    private readonly MusicBrain _brain = new();

    public void Dispose() => _brain.Dispose();

    private static string Url(Guid playlist, string path = "") => $"/api/music/playlists/{playlist}{path}";

    [Fact]
    public async Task APlaylistIsCreatedEditedListedAndDeleted()
    {
        using var admin = await _brain.Factory.AdminAsync();

        var created = await MusicBrain.CreateAsync(admin, "  Retro   mix ", new { source = "https://youtu.be/abc\nRetro Mix 1986\nA long description", format = "wav", fadeSeconds = 2.5 });
        var id = created.GetProperty("id").GetGuid();
        Assert.Equal("Retro mix", created.GetProperty("name").GetString());
        Assert.Equal("draft", created.GetProperty("state").GetString());
        Assert.Equal("wav", created.GetProperty("assembly").GetProperty("format").GetString());
        Assert.Equal(2.5, created.GetProperty("assembly").GetProperty("fadeSeconds").GetDouble());
        Assert.Equal("xfade", created.GetProperty("publication").GetProperty("loopMode").GetString());
        Assert.Equal("#ff3ec8", created.GetProperty("publication").GetProperty("thumbnail").GetProperty("color").GetString());

        var patched = await MusicBrain.PatchAsync(admin, Url(id), new { name = "Renamed", videoTitle = "NEON | 1 Hour Mix", description = "Words", loopMode = "pingpong", loopFadeSeconds = 2, thumbnailColor = "#00ffcc", thumbnailPosition = "top", chaptersText = "00:00 A" });
        Assert.Equal("Renamed", patched.GetProperty("name").GetString());
        Assert.Equal("NEON | 1 Hour Mix", patched.GetProperty("publication").GetProperty("videoTitle").GetString());
        Assert.Equal("pingpong", patched.GetProperty("publication").GetProperty("loopMode").GetString());
        Assert.Equal("top", patched.GetProperty("publication").GetProperty("thumbnail").GetProperty("position").GetString());
        Assert.Equal("00:00 A", patched.GetProperty("chaptersText").GetString());
        Assert.Equal("A long description".Length > 0, patched.GetProperty("source").GetString()!.Contains("A long description", StringComparison.Ordinal));

        var list = await admin.GetFromJsonAsync<JsonElement>("/api/music/playlists");
        Assert.Equal(1, list.GetArrayLength());
        Assert.Equal(JsonValueKind.Null, list[0].GetProperty("tracks").ValueKind);

        foreach (var bad in new object[] { new { name = " " }, new { format = "ogg" }, new { fadeSeconds = 11 }, new { loopMode = "spin" }, new { loopFadeSeconds = 4 }, new { thumbnailColor = "pink" }, new { thumbnailPosition = "middle" } })
        {
            await MusicBrain.PatchAsync(admin, Url(id), bad, HttpStatusCode.BadRequest);
        }

        await VideoBrain.Json(await admin.PostAsJsonAsync("/api/music/playlists", new { name = "" }), HttpStatusCode.BadRequest);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync(Url(Guid.NewGuid()))).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync(Url(id))).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync(Url(id))).StatusCode);
    }

    [FfmpegFact]
    public async Task ManyFilesAreGroupedIntoTracksByNameAndOrderedByRank()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var id = (await MusicBrain.CreateAsync(admin)).GetProperty("id").GetGuid();
        var beta = await _brain.ToneAsync("a.mp3", 0.5, 330);
        var alpha = await _brain.ToneAsync("b.mp3", 0.5, 440);
        var alpha2 = await _brain.ToneAsync("c.mp3", 0.6, 440);
        var zeta = await _brain.ToneAsync("d.mp3", 0.5, 550);
        var text = Path.Combine(_brain.Dir, "notes.txt");
        await File.WriteAllTextAsync(text, "﻿Retro Mix 1986\nthe description");

        var result = await MusicBrain.ImportAsync(
            admin,
            id,
            [("02 - Beta.mp3", beta), ("01 - Alpha.mp3", alpha), ("01 - Alpha (1).mp3", alpha2), ("Zeta.mp3", zeta), ("Titre et description.txt", text), ("cover.pdf", text), ("Zzz copy.mp3", zeta)]);

        var tracks = result.GetProperty("tracks");
        Assert.Equal(new[] { "Alpha", "Beta", "Zeta" }, MusicBrain.Titles(tracks));
        Assert.Equal(new[] { 0, 1, 2 }, tracks.EnumerateArray().Select(t => t.GetProperty("position").GetInt32()));
        Assert.Equal(new[] { 2, 1, 1 }, tracks.EnumerateArray().Select(t => t.GetProperty("takes").GetArrayLength()));
        // the first take of a track is retained until another one is chosen
        Assert.All(tracks.EnumerateArray(), t => Assert.Equal(t.GetProperty("takes")[0].GetGuid(), t.GetProperty("retainedTakeMediaId").GetGuid()));
        Assert.Equal("Alpha", tracks[0].GetProperty("originalTitle").GetString());

        var imported = result.GetProperty("imported");
        Assert.Equal(4, imported.GetArrayLength());
        Assert.Equal(new[] { "01 - Alpha.mp3", "01 - Alpha (1).mp3", "02 - Beta.mp3", "Zeta.mp3" }, imported.EnumerateArray().Select(i => i.GetProperty("fileName").GetString()));
        var skipped = result.GetProperty("skipped").EnumerateArray().ToDictionary(s => s.GetProperty("fileName").GetString()!, s => s.GetProperty("reason").GetString()!);
        Assert.Contains("Unsupported", skipped["cover.pdf"], StringComparison.Ordinal);
        Assert.Equal("Already in this playlist.", skipped["Zzz copy.mp3"]);

        var playlist = await MusicBrain.GetAsync(admin, id);
        Assert.Equal("Retro Mix 1986\nthe description", playlist.GetProperty("source").GetString());
        Assert.Equal(3, playlist.GetProperty("trackCount").GetInt32());
        Assert.Equal(3, playlist.GetProperty("retainedCount").GetInt32());

        // a second import: a file whose title is a track already there becomes one of its takes
        var again = await MusicBrain.ImportAsync(admin, id, [("Beta (2).mp3", await _brain.ToneAsync("e.mp3", 0.7, 660)), ("Omega.mp3", await _brain.ToneAsync("f.mp3", 0.4, 770))]);
        Assert.Equal(new[] { "Alpha", "Beta", "Zeta", "Omega" }, MusicBrain.Titles(again.GetProperty("tracks")));
        Assert.Equal(2, again.GetProperty("tracks")[1].GetProperty("takes").GetArrayLength());
        Assert.Equal(tracks[1].GetProperty("retainedTakeMediaId").GetGuid(), again.GetProperty("tracks")[1].GetProperty("retainedTakeMediaId").GetGuid());

        // with a track id every file is a take of that track, whatever its name
        var omega = again.GetProperty("tracks")[3].GetProperty("id").GetGuid();
        var forced = await MusicBrain.ImportAsync(admin, id, [("Something else.mp3", await _brain.ToneAsync("g.mp3", 0.45, 880))], omega);
        Assert.Equal(2, forced.GetProperty("tracks")[3].GetProperty("takes").GetArrayLength());
        Assert.Equal(4, forced.GetProperty("tracks").GetArrayLength());

        // nothing to import, an unknown track, a bad track id
        await MusicBrain.ImportAsync(admin, id, [], expected: HttpStatusCode.BadRequest);
        await MusicBrain.ImportAsync(admin, id, [("x.mp3", beta)], Guid.NewGuid(), HttpStatusCode.NotFound);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsync(Url(id, "/tracks/import"), new StringContent("{}", System.Text.Encoding.UTF8, "application/json"))).StatusCode);
    }

    [FfmpegFact]
    public async Task TakesAreMovedTracksMergedAndReorderedAndOneTakeIsRetained()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var (id, tracks, media) = await _brain.PlaylistOfTonesAsync(admin, "regroup", "mp3", ("One", 0.5, 300), ("Two", 0.5, 400), ("Three", 0.5, 500));

        // a second take for the first track, from the library; a take must be audio of the account
        var extra = await MusicBrain.LibraryAsync(admin, await _brain.ToneAsync("extra.mp3", 0.5, 600));
        var added = await MusicBrain.PostAsync(admin, Url(id, $"/tracks/{tracks[0]}/takes"), new { mediaIds = new[] { extra } });
        Assert.Equal(new[] { media[0], extra }, added[0].GetProperty("takes").EnumerateArray().Select(t => t.GetGuid()));
        var picture = await MusicBrain.LibraryAsync(admin, await _brain.PictureAsync("p.png"));
        await MusicBrain.PostAsync(admin, Url(id, $"/tracks/{tracks[0]}/takes"), new { mediaIds = new[] { picture } }, HttpStatusCode.BadRequest);
        await MusicBrain.PostAsync(admin, Url(id, $"/tracks/{tracks[0]}/takes"), new { mediaIds = new[] { Guid.NewGuid() } }, HttpStatusCode.NotFound);

        // retain: only a take of the track; null clears
        var retained = await MusicBrain.PutAsync(admin, Url(id, $"/tracks/{tracks[0]}/retained"), new { mediaId = extra });
        Assert.Equal(extra, retained[0].GetProperty("retainedTakeMediaId").GetGuid());
        await MusicBrain.PutAsync(admin, Url(id, $"/tracks/{tracks[0]}/retained"), new { mediaId = media[1] }, HttpStatusCode.BadRequest);
        var cleared = await MusicBrain.PutAsync(admin, Url(id, $"/tracks/{tracks[0]}/retained"), new { mediaId = (Guid?)null });
        Assert.Equal(JsonValueKind.Null, cleared[0].GetProperty("retainedTakeMediaId").ValueKind);

        // moving the take of "Two" under "One" removes the empty track; its retained take follows only if the target has none
        var moved = await MusicBrain.PostAsync(admin, Url(id, "/takes/move"), new { mediaId = media[1], toTrackId = tracks[0] });
        Assert.Equal(new[] { "One", "Three" }, MusicBrain.Titles(moved));
        Assert.Equal(new[] { media[0], extra, media[1] }, moved[0].GetProperty("takes").EnumerateArray().Select(t => t.GetGuid()));
        Assert.Equal(media[1], moved[0].GetProperty("retainedTakeMediaId").GetGuid());
        await MusicBrain.PostAsync(admin, Url(id, "/takes/move"), new { mediaId = Guid.NewGuid(), toTrackId = tracks[0] }, HttpStatusCode.NotFound);
        await MusicBrain.PostAsync(admin, Url(id, "/takes/move"), new { mediaId = media[0], toTrackId = Guid.NewGuid() }, HttpStatusCode.NotFound);

        // merge, then reorder
        var four = await MusicBrain.PostAsync(admin, Url(id, "/tracks"), new { title = "Four", notes = "n" });
        Assert.Equal(new[] { "One", "Three", "Four" }, MusicBrain.Titles(four));
        var fourId = four[2].GetProperty("id").GetGuid();
        var merged = await MusicBrain.PostAsync(admin, Url(id, "/tracks/merge"), new { intoTrackId = tracks[0], trackIds = new[] { tracks[2], fourId } });
        Assert.Equal(new[] { "One" }, MusicBrain.Titles(merged));
        Assert.Equal(4, merged[0].GetProperty("takes").GetArrayLength());
        await MusicBrain.PostAsync(admin, Url(id, "/tracks/merge"), new { intoTrackId = tracks[0], trackIds = new[] { tracks[0] } }, HttpStatusCode.BadRequest);

        var five = await MusicBrain.PostAsync(admin, Url(id, "/tracks"), new { title = "Five" });
        var six = await MusicBrain.PostAsync(admin, Url(id, "/tracks"), new { title = "Six", artist = "A. Band", originalTitle = "Old Six" });
        var ids = six.EnumerateArray().Select(t => t.GetProperty("id").GetGuid()).ToArray();
        Assert.Equal(new[] { "One", "Five", "Six" }, MusicBrain.Titles(six));
        var reordered = await MusicBrain.PutAsync(admin, Url(id, "/tracks/order"), new { trackIds = new[] { ids[2], ids[0], ids[1] } });
        Assert.Equal(new[] { "Six", "One", "Five" }, MusicBrain.Titles(reordered));
        Assert.Equal(new[] { 0, 1, 2 }, reordered.EnumerateArray().Select(t => t.GetProperty("position").GetInt32()));
        Assert.Equal("A. Band", reordered[0].GetProperty("artist").GetString());
        await MusicBrain.PutAsync(admin, Url(id, "/tracks/order"), new { trackIds = new[] { ids[0], ids[1] } }, HttpStatusCode.BadRequest);
        await MusicBrain.PutAsync(admin, Url(id, "/tracks/order"), new { trackIds = new[] { ids[0], ids[0], ids[1] } }, HttpStatusCode.BadRequest);

        // edit, remove a take (clears the retained one), delete a track (its takes stay in the library)
        var patched = await MusicBrain.PatchAsync(admin, Url(id, $"/tracks/{ids[2]}"), new { title = " New   six ", notes = "dark" });
        Assert.Equal("New six", patched[0].GetProperty("title").GetString());
        Assert.Equal("Old Six", patched[0].GetProperty("originalTitle").GetString());
        await MusicBrain.PatchAsync(admin, Url(id, $"/tracks/{ids[2]}"), new { title = " " }, HttpStatusCode.BadRequest);
        var oneId = ids[0];
        var removed = await admin.DeleteAsync(Url(id, $"/tracks/{oneId}/takes/{media[1]}"));
        Assert.Equal(HttpStatusCode.OK, removed.StatusCode);
        var afterRemove = (await removed.Content.ReadFromJsonAsync<JsonElement>())[1];
        Assert.Equal(3, afterRemove.GetProperty("takes").GetArrayLength());
        Assert.Equal(JsonValueKind.Null, afterRemove.GetProperty("retainedTakeMediaId").ValueKind);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.DeleteAsync(Url(id, $"/tracks/{oneId}/takes/{media[1]}"))).StatusCode);
        var deleted = await (await admin.DeleteAsync(Url(id, $"/tracks/{oneId}"))).Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal(new[] { "New six", "Five" }, MusicBrain.Titles(deleted));
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync($"/api/media/{media[0]}/info")).StatusCode);
    }

    [FfmpegFact]
    public async Task AFolderOfTheServerIsImportedByAnAdministratorOnly()
    {
        using var admin = await _brain.Factory.AdminAsync();
        await _brain.Factory.CreateAccountAsync(admin, "bob");
        using var bob = await _brain.Factory.LoginAsync("bob");
        var id = (await MusicBrain.CreateAsync(admin)).GetProperty("id").GetGuid();
        var bobsId = (await MusicBrain.CreateAsync(bob)).GetProperty("id").GetGuid();
        var folder = Path.Combine(_brain.Dir, "source");
        await _brain.ToneAsync("source/01 - First.mp3", 0.5, 300);
        await _brain.ToneAsync("source/02 - Second.wav", 0.5, 400);
        await File.WriteAllTextAsync(Path.Combine(folder, "notes.md"), "ignored");
        await File.WriteAllTextAsync(Path.Combine(folder, "titre et description.txt"), "The Original\nIts words");

        var result = await MusicBrain.PostAsync(admin, Url(id, "/tracks/import-folder"), new { path = folder });
        Assert.Equal(new[] { "First", "Second" }, MusicBrain.Titles(result.GetProperty("tracks")));
        Assert.Equal("notes.md", Assert.Single(result.GetProperty("skipped").EnumerateArray()).GetProperty("fileName").GetString());
        Assert.Equal("The Original\nIts words", (await MusicBrain.GetAsync(admin, id)).GetProperty("source").GetString());
        // the files are copied into the library: the folder is left as it was
        Assert.Equal(4, Directory.GetFiles(folder).Length);
        Assert.Equal(2, (await admin.GetFromJsonAsync<JsonElement>("/api/media?kind=audio")).GetArrayLength());

        var forbidden = await bob.PostAsJsonAsync(Url(bobsId, "/tracks/import-folder"), new { path = folder });
        Assert.Equal(HttpStatusCode.Forbidden, forbidden.StatusCode);
        await MusicBrain.PostAsync(admin, Url(id, "/tracks/import-folder"), new { path = "relative/folder" }, HttpStatusCode.BadRequest);
        await MusicBrain.PostAsync(admin, Url(id, "/tracks/import-folder"), new { path = Path.Combine(_brain.Dir, "nowhere") }, HttpStatusCode.NotFound);
    }

    [FfmpegFact]
    public async Task APlaylistBelongsToItsAccountAndTheMusicScope()
    {
        using var admin = await _brain.Factory.AdminAsync();
        await _brain.Factory.CreateAccountAsync(admin, "bob");
        using var bob = await _brain.Factory.LoginAsync("bob");
        var (id, tracks, media) = await _brain.PlaylistOfTonesAsync(admin, "alice", "mp3", ("One", 0.5, 300));

        Assert.Equal(0, (await bob.GetFromJsonAsync<JsonElement>("/api/music/playlists")).GetArrayLength());
        foreach (var response in new[]
        {
            await bob.GetAsync(Url(id)),
            await bob.PatchAsync(Url(id), JsonContent.Create(new { name = "mine now" })),
            await bob.DeleteAsync(Url(id)),
            await bob.PostAsJsonAsync(Url(id, "/assemble"), new { }),
            await bob.PostAsJsonAsync(Url(id, "/draft"), new { }),
            await bob.PostAsJsonAsync(Url(id, "/tracks"), new { title = "x" }),
            await bob.PostAsJsonAsync(Url(id, "/thumbnail"), new { }),
            await bob.DeleteAsync(Url(id, $"/tracks/{tracks[0]}")),
        })
        {
            Assert.Equal(HttpStatusCode.NotFound, response.StatusCode);
        }

        // Bob cannot use Alice's library file as a take in his own playlist either
        var bobs = (await MusicBrain.CreateAsync(bob)).GetProperty("id").GetGuid();
        var bobTrack = (await MusicBrain.PostAsync(bob, Url(bobs, "/tracks"), new { title = "t" }))[0].GetProperty("id").GetGuid();
        await MusicBrain.PostAsync(bob, Url(bobs, $"/tracks/{bobTrack}/takes"), new { mediaIds = new[] { media[0] } }, HttpStatusCode.NotFound);
        Assert.Equal("alice", (await MusicBrain.GetAsync(admin, id)).GetProperty("name").GetString());

        // scopes: music reaches the module and the library files; other scopes and no key do not
        var musicKey = _brain.Factory.KeyClient(await _brain.Factory.CreateKeyAsync(admin, "music"));
        var videoKey = _brain.Factory.KeyClient(await _brain.Factory.CreateKeyAsync(admin, "video"));
        var llmKey = _brain.Factory.KeyClient(await _brain.Factory.CreateKeyAsync(admin, "llm", "mcp"));
        using var anonymous = _brain.Factory.NewClient();
        Assert.Equal(HttpStatusCode.OK, (await musicKey.GetAsync("/api/music/playlists")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await musicKey.GetAsync($"/api/media/{media[0]}/info")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await videoKey.GetAsync("/api/music/playlists")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await llmKey.GetAsync("/api/music/playlists")).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await anonymous.GetAsync("/api/music/playlists")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await musicKey.GetAsync("/api/video/sequences")).StatusCode);
        musicKey.Dispose();
        videoKey.Dispose();
        llmKey.Dispose();
    }

    [FfmpegFact]
    public async Task AFileOfAPlaylistCannotBeDeletedFromTheLibraryUntilItIsReleased()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var (id, tracks, media) = await _brain.PlaylistOfTonesAsync(admin, "usage", "mp3", ("One", 0.5, 300));
        var background = await MusicBrain.LibraryAsync(admin, await _brain.PictureAsync("bg.png"));
        var free = await MusicBrain.LibraryAsync(admin, await _brain.ToneAsync("free.mp3", 0.5, 999));

        // a take is in use
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{media[0]}")).StatusCode);
        // the background is in use, and can be cleared or must be an image or a video
        await MusicBrain.PutAsync(admin, Url(id, "/background"), new { mediaId = free }, HttpStatusCode.BadRequest);
        await MusicBrain.PutAsync(admin, Url(id, "/background"), new { mediaId = Guid.NewGuid() }, HttpStatusCode.NotFound);
        var set = await MusicBrain.PutAsync(admin, Url(id, "/background"), new { mediaId = background });
        Assert.Equal(background, set.GetProperty("publication").GetProperty("backgroundMediaId").GetGuid());
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{background}")).StatusCode);
        var unset = await MusicBrain.PutAsync(admin, Url(id, "/background"), new { mediaId = (Guid?)null });
        Assert.Equal(JsonValueKind.Null, unset.GetProperty("publication").GetProperty("backgroundMediaId").ValueKind);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/media/{background}")).StatusCode);
        // a file nobody holds goes
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/media/{free}")).StatusCode);

        // once the track is gone the take is free again
        await admin.DeleteAsync(Url(id, $"/tracks/{tracks[0]}"));
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/media/{media[0]}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync(Url(id))).StatusCode);
    }

    [FfmpegFact]
    public async Task AnAssemblyOfMoreThanSixtyTracksOrWithoutRetainedTakeIsRefused()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var id = (await MusicBrain.CreateAsync(admin)).GetProperty("id").GetGuid();
        await MusicBrain.PostAsync(admin, Url(id, "/assemble"), new { }, HttpStatusCode.Conflict);

        var tone = await MusicBrain.LibraryAsync(admin, await _brain.ToneAsync("t.mp3", 0.5));
        for (var i = 0; i < 61; i++)
        {
            var track = (await MusicBrain.PostAsync(admin, Url(id, "/tracks"), new { title = $"Track {i}" }))[i].GetProperty("id").GetGuid();
            await MusicBrain.PostAsync(admin, Url(id, $"/tracks/{track}/takes"), new { mediaIds = new[] { tone } });
        }

        var refused = await admin.PostAsJsonAsync(Url(id, "/assemble"), new { });
        Assert.Equal(HttpStatusCode.BadRequest, refused.StatusCode);
        Assert.Contains("60", (await refused.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("title").GetString(), StringComparison.Ordinal);
        await MusicBrain.PostAsync(admin, Url(id, "/assemble"), new { format = "ogg" }, HttpStatusCode.BadRequest);
        Assert.Equal("draft", (await MusicBrain.GetAsync(admin, id)).GetProperty("state").GetString());
    }
}
