using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace ServeurIa.Infrastructure.Persistence.Migrations
{
    /// <inheritdoc />
    public partial class Music : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.CreateTable(
                name: "music_Playlists",
                columns: table => new
                {
                    Id = table.Column<Guid>(type: "TEXT", nullable: false),
                    AccountId = table.Column<Guid>(type: "TEXT", nullable: false),
                    Name = table.Column<string>(type: "TEXT", nullable: false),
                    Source = table.Column<string>(type: "TEXT", nullable: false),
                    AssemblyFormat = table.Column<string>(type: "TEXT", nullable: false),
                    FadeSeconds = table.Column<double>(type: "REAL", nullable: false),
                    AssemblyMediaId = table.Column<Guid>(type: "TEXT", nullable: true),
                    ChaptersText = table.Column<string>(type: "TEXT", nullable: false),
                    AssemblyState = table.Column<string>(type: "TEXT", nullable: true),
                    AssemblyTaskId = table.Column<Guid>(type: "TEXT", nullable: true),
                    AssemblyError = table.Column<string>(type: "TEXT", nullable: true),
                    VideoTitle = table.Column<string>(type: "TEXT", nullable: false),
                    VideoTitleProposalsJson = table.Column<string>(type: "TEXT", nullable: false),
                    Description = table.Column<string>(type: "TEXT", nullable: false),
                    ScenePrompt = table.Column<string>(type: "TEXT", nullable: false),
                    MotionPrompt = table.Column<string>(type: "TEXT", nullable: false),
                    BackgroundMediaId = table.Column<Guid>(type: "TEXT", nullable: true),
                    LoopMode = table.Column<string>(type: "TEXT", nullable: false),
                    LoopFadeSeconds = table.Column<double>(type: "REAL", nullable: false),
                    ThumbnailTitle = table.Column<string>(type: "TEXT", nullable: false),
                    ThumbnailSubtitle = table.Column<string>(type: "TEXT", nullable: false),
                    ThumbnailColor = table.Column<string>(type: "TEXT", nullable: false),
                    ThumbnailPosition = table.Column<string>(type: "TEXT", nullable: false),
                    ThumbnailMediaId = table.Column<Guid>(type: "TEXT", nullable: true),
                    VideoMediaId = table.Column<Guid>(type: "TEXT", nullable: true),
                    VideoState = table.Column<string>(type: "TEXT", nullable: true),
                    VideoTaskId = table.Column<Guid>(type: "TEXT", nullable: true),
                    VideoError = table.Column<string>(type: "TEXT", nullable: true),
                    DraftState = table.Column<string>(type: "TEXT", nullable: true),
                    DraftTaskId = table.Column<Guid>(type: "TEXT", nullable: true),
                    DraftError = table.Column<string>(type: "TEXT", nullable: true),
                    CreatedAt = table.Column<long>(type: "INTEGER", nullable: false),
                    UpdatedAt = table.Column<long>(type: "INTEGER", nullable: false)
                },
                constraints: table =>
                {
                    table.PrimaryKey("PK_music_Playlists", x => x.Id);
                    table.ForeignKey(
                        name: "FK_music_Playlists_Accounts_AccountId",
                        column: x => x.AccountId,
                        principalTable: "Accounts",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Cascade);
                    table.ForeignKey(
                        name: "FK_music_Playlists_MediaAssets_AssemblyMediaId",
                        column: x => x.AssemblyMediaId,
                        principalTable: "MediaAssets",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.SetNull);
                    table.ForeignKey(
                        name: "FK_music_Playlists_MediaAssets_BackgroundMediaId",
                        column: x => x.BackgroundMediaId,
                        principalTable: "MediaAssets",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.SetNull);
                    table.ForeignKey(
                        name: "FK_music_Playlists_MediaAssets_ThumbnailMediaId",
                        column: x => x.ThumbnailMediaId,
                        principalTable: "MediaAssets",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.SetNull);
                    table.ForeignKey(
                        name: "FK_music_Playlists_MediaAssets_VideoMediaId",
                        column: x => x.VideoMediaId,
                        principalTable: "MediaAssets",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.SetNull);
                });

            migrationBuilder.CreateTable(
                name: "music_PlaylistTracks",
                columns: table => new
                {
                    Id = table.Column<Guid>(type: "TEXT", nullable: false),
                    AccountId = table.Column<Guid>(type: "TEXT", nullable: false),
                    PlaylistId = table.Column<Guid>(type: "TEXT", nullable: false),
                    Position = table.Column<int>(type: "INTEGER", nullable: false),
                    Title = table.Column<string>(type: "TEXT", nullable: false),
                    OriginalTitle = table.Column<string>(type: "TEXT", nullable: false),
                    Artist = table.Column<string>(type: "TEXT", nullable: false),
                    Notes = table.Column<string>(type: "TEXT", nullable: false),
                    TakesJson = table.Column<string>(type: "TEXT", nullable: false),
                    RetainedTakeMediaId = table.Column<Guid>(type: "TEXT", nullable: true),
                    TitleProposalsJson = table.Column<string>(type: "TEXT", nullable: false)
                },
                constraints: table =>
                {
                    table.PrimaryKey("PK_music_PlaylistTracks", x => x.Id);
                    table.ForeignKey(
                        name: "FK_music_PlaylistTracks_Accounts_AccountId",
                        column: x => x.AccountId,
                        principalTable: "Accounts",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Cascade);
                    table.ForeignKey(
                        name: "FK_music_PlaylistTracks_music_Playlists_PlaylistId",
                        column: x => x.PlaylistId,
                        principalTable: "music_Playlists",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Cascade);
                });

            migrationBuilder.CreateIndex(
                name: "IX_music_Playlists_AccountId_UpdatedAt",
                table: "music_Playlists",
                columns: new[] { "AccountId", "UpdatedAt" });

            migrationBuilder.CreateIndex(
                name: "IX_music_Playlists_AssemblyMediaId",
                table: "music_Playlists",
                column: "AssemblyMediaId");

            migrationBuilder.CreateIndex(
                name: "IX_music_Playlists_BackgroundMediaId",
                table: "music_Playlists",
                column: "BackgroundMediaId");

            migrationBuilder.CreateIndex(
                name: "IX_music_Playlists_ThumbnailMediaId",
                table: "music_Playlists",
                column: "ThumbnailMediaId");

            migrationBuilder.CreateIndex(
                name: "IX_music_Playlists_VideoMediaId",
                table: "music_Playlists",
                column: "VideoMediaId");

            migrationBuilder.CreateIndex(
                name: "IX_music_PlaylistTracks_AccountId",
                table: "music_PlaylistTracks",
                column: "AccountId");

            migrationBuilder.CreateIndex(
                name: "IX_music_PlaylistTracks_PlaylistId_Position",
                table: "music_PlaylistTracks",
                columns: new[] { "PlaylistId", "Position" });
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropTable(
                name: "music_PlaylistTracks");

            migrationBuilder.DropTable(
                name: "music_Playlists");
        }
    }
}
