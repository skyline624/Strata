using ServeurIa.Core.Access;

namespace ServeurIa.Core.Domain;

public sealed class ProjectDraft : IAccountOwned
{
    public Guid AccountId { get; set; }
    public required string Key { get; set; }
    public required string Content { get; set; }
    public long Revision { get; set; }
}
