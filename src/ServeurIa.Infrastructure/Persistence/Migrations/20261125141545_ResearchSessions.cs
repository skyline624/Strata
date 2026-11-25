using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace ServeurIa.Infrastructure.Persistence.Migrations
{
    /// <inheritdoc />
    public partial class ResearchSessions : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<Guid>(
                name: "SessionRootId",
                table: "search_Researches",
                type: "TEXT",
                nullable: true);

            migrationBuilder.CreateIndex(
                name: "IX_search_Researches_AccountId_SessionRootId_CreatedAt",
                table: "search_Researches",
                columns: new[] { "AccountId", "SessionRootId", "CreatedAt" });

            migrationBuilder.CreateIndex(
                name: "IX_search_Researches_SessionRootId",
                table: "search_Researches",
                column: "SessionRootId");

            migrationBuilder.AddForeignKey(
                name: "FK_search_Researches_search_Researches_SessionRootId",
                table: "search_Researches",
                column: "SessionRootId",
                principalTable: "search_Researches",
                principalColumn: "Id",
                onDelete: ReferentialAction.Cascade);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropForeignKey(
                name: "FK_search_Researches_search_Researches_SessionRootId",
                table: "search_Researches");

            migrationBuilder.DropIndex(
                name: "IX_search_Researches_AccountId_SessionRootId_CreatedAt",
                table: "search_Researches");

            migrationBuilder.DropIndex(
                name: "IX_search_Researches_SessionRootId",
                table: "search_Researches");

            migrationBuilder.DropColumn(
                name: "SessionRootId",
                table: "search_Researches");
        }
    }
}
