using Microsoft.EntityFrameworkCore;

namespace ServeurIa.Infrastructure.Persistence;

/// <summary>
/// A module adds its entities to <see cref="BrainDbContext"/> by registering one of these in DI.
/// Migrations stay in this assembly; the Brain's design-time factory lists the contributors too.
/// </summary>
public interface IModelContributor
{
    void Configure(ModelBuilder modelBuilder);
}
