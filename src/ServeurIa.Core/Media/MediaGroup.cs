using ServeurIa.Core.Access;

namespace ServeurIa.Core.Media;

public sealed class MediaGroup : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();
    public Guid AccountId { get; set; }
    public required string Name { get; set; }
    public long Revision { get; set; }
    public List<MediaGroupItem> Items { get; set; } = [];
}

public sealed class MediaGroupItem
{
    public Guid GroupId { get; set; }
    public Guid MediaId { get; set; }
    public int Position { get; set; }
}
