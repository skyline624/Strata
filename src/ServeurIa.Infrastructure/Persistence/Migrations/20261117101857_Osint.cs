using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace ServeurIa.Infrastructure.Persistence.Migrations
{
    /// <inheritdoc />
    public partial class Osint : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.CreateTable(
                name: "osint_Audit",
                columns: table => new
                {
                    Id = table.Column<Guid>(type: "TEXT", nullable: false),
                    At = table.Column<long>(type: "INTEGER", nullable: false),
                    AccountId = table.Column<Guid>(type: "TEXT", nullable: true),
                    AccountName = table.Column<string>(type: "TEXT", nullable: true),
                    Action = table.Column<string>(type: "TEXT", nullable: false),
                    Target = table.Column<string>(type: "TEXT", nullable: true),
                    Purpose = table.Column<string>(type: "TEXT", nullable: true),
                    ScanId = table.Column<Guid>(type: "TEXT", nullable: true),
                    Detail = table.Column<string>(type: "TEXT", nullable: true)
                },
                constraints: table =>
                {
                    table.PrimaryKey("PK_osint_Audit", x => x.Id);
                });

            migrationBuilder.CreateTable(
                name: "osint_Scans",
                columns: table => new
                {
                    Id = table.Column<Guid>(type: "TEXT", nullable: false),
                    AccountId = table.Column<Guid>(type: "TEXT", nullable: false),
                    Target = table.Column<string>(type: "TEXT", nullable: false),
                    Kind = table.Column<string>(type: "TEXT", nullable: false),
                    Purpose = table.Column<string>(type: "TEXT", nullable: false),
                    Mode = table.Column<string>(type: "TEXT", nullable: false),
                    AcknowledgedAt = table.Column<long>(type: "INTEGER", nullable: true),
                    ModulesJson = table.Column<string>(type: "TEXT", nullable: false),
                    State = table.Column<string>(type: "TEXT", nullable: false),
                    SpiderFootId = table.Column<string>(type: "TEXT", nullable: true),
                    Error = table.Column<string>(type: "TEXT", nullable: true),
                    CreatedAt = table.Column<long>(type: "INTEGER", nullable: false),
                    StartedAt = table.Column<long>(type: "INTEGER", nullable: true),
                    EndedAt = table.Column<long>(type: "INTEGER", nullable: true),
                    FindingCount = table.Column<int>(type: "INTEGER", nullable: false),
                    SummaryJson = table.Column<string>(type: "TEXT", nullable: false)
                },
                constraints: table =>
                {
                    table.PrimaryKey("PK_osint_Scans", x => x.Id);
                    table.ForeignKey(
                        name: "FK_osint_Scans_Accounts_AccountId",
                        column: x => x.AccountId,
                        principalTable: "Accounts",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Cascade);
                });

            migrationBuilder.CreateTable(
                name: "osint_Findings",
                columns: table => new
                {
                    Id = table.Column<Guid>(type: "TEXT", nullable: false),
                    AccountId = table.Column<Guid>(type: "TEXT", nullable: false),
                    ScanId = table.Column<Guid>(type: "TEXT", nullable: false),
                    Type = table.Column<string>(type: "TEXT", nullable: false),
                    Data = table.Column<string>(type: "TEXT", nullable: false),
                    Source = table.Column<string>(type: "TEXT", nullable: false),
                    Module = table.Column<string>(type: "TEXT", nullable: false),
                    Confidence = table.Column<int>(type: "INTEGER", nullable: false),
                    Risk = table.Column<int>(type: "INTEGER", nullable: false),
                    FirstSeen = table.Column<long>(type: "INTEGER", nullable: false)
                },
                constraints: table =>
                {
                    table.PrimaryKey("PK_osint_Findings", x => x.Id);
                    table.ForeignKey(
                        name: "FK_osint_Findings_Accounts_AccountId",
                        column: x => x.AccountId,
                        principalTable: "Accounts",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Cascade);
                    table.ForeignKey(
                        name: "FK_osint_Findings_osint_Scans_ScanId",
                        column: x => x.ScanId,
                        principalTable: "osint_Scans",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Cascade);
                });

            migrationBuilder.CreateIndex(
                name: "IX_osint_Audit_AccountId_Action_At",
                table: "osint_Audit",
                columns: new[] { "AccountId", "Action", "At" });

            migrationBuilder.CreateIndex(
                name: "IX_osint_Audit_At",
                table: "osint_Audit",
                column: "At");

            migrationBuilder.CreateIndex(
                name: "IX_osint_Findings_AccountId",
                table: "osint_Findings",
                column: "AccountId");

            migrationBuilder.CreateIndex(
                name: "IX_osint_Findings_ScanId_Type",
                table: "osint_Findings",
                columns: new[] { "ScanId", "Type" });

            migrationBuilder.CreateIndex(
                name: "IX_osint_Scans_AccountId_CreatedAt",
                table: "osint_Scans",
                columns: new[] { "AccountId", "CreatedAt" });

            // Append only: the audit cannot be changed or deleted, not even by a bug or a stray query.
            migrationBuilder.Sql("CREATE TRIGGER osint_Audit_no_update BEFORE UPDATE ON osint_Audit BEGIN SELECT RAISE(ABORT, 'osint_Audit is append-only'); END;");
            migrationBuilder.Sql("CREATE TRIGGER osint_Audit_no_delete BEFORE DELETE ON osint_Audit BEGIN SELECT RAISE(ABORT, 'osint_Audit is append-only'); END;");
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.Sql("DROP TRIGGER osint_Audit_no_update;");
            migrationBuilder.Sql("DROP TRIGGER osint_Audit_no_delete;");

            migrationBuilder.DropTable(
                name: "osint_Audit");

            migrationBuilder.DropTable(
                name: "osint_Findings");

            migrationBuilder.DropTable(
                name: "osint_Scans");
        }
    }
}
