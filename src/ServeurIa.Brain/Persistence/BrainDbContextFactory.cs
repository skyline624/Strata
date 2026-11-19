using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Design;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio;
using ServeurIa.Modules.Image;
using ServeurIa.Modules.Llm.Conversations;
using ServeurIa.Modules.Music;
using ServeurIa.Modules.Osint;
using ServeurIa.Modules.Search;
using ServeurIa.Modules.Video;

namespace ServeurIa.Brain.Persistence;

/// <summary>
/// Lets <c>dotnet ef migrations add X -p src/ServeurIa.Infrastructure -s src/ServeurIa.Brain</c> work without starting
/// the host. It lives here because only the brain knows every module's <see cref="IModelContributor"/>: add new ones below.
/// </summary>
public sealed class BrainDbContextFactory : IDesignTimeDbContextFactory<BrainDbContext>
{
    public BrainDbContext CreateDbContext(string[] args) =>
        new(
            new DbContextOptionsBuilder<BrainDbContext>().UseSqlite("Data Source=design-time.db").Options,
            new NoCurrentAccount(),
            [new LlmModelContributor(), new AudioModel(), new VideoModelContributor(), new ImageModelContributor(), new MusicModelContributor(), new SearchModelContributor(), new OsintModelContributor()]);
}
