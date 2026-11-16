using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Design;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio;

namespace ServeurIa.Brain;

/// <summary>
/// Lets <c>dotnet ef migrations add</c> work without starting the host. It lives here because the model includes
/// every module's entities, and only the Brain knows the modules: add each module's <see cref="IModelContributor"/> below.
/// </summary>
public sealed class BrainDbContextFactory : IDesignTimeDbContextFactory<BrainDbContext>
{
    public BrainDbContext CreateDbContext(string[] args) =>
        new(
            new DbContextOptionsBuilder<BrainDbContext>().UseSqlite("Data Source=design-time.db").Options,
            new NoCurrentAccount(),
            [new AudioModel()]);
}
