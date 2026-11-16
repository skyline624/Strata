using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Modules.Llm.Conversations;

/// <summary>A chat of the console. Personal: the account filter hides other accounts' rows.</summary>
public sealed class Conversation : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Title { get; set; } = "";

    /// <summary>Model last used, to reopen the chat on it.</summary>
    public string? Model { get; set; }

    public DateTimeOffset CreatedAt { get; set; }

    public DateTimeOffset UpdatedAt { get; set; }
}

public sealed class ConversationMessage : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid ConversationId { get; set; }

    public Guid AccountId { get; set; }

    /// <summary>1-based place in the conversation.</summary>
    public int Position { get; set; }

    /// <summary><c>user</c> or <c>assistant</c>.</summary>
    public string Role { get; set; } = "";

    public string Content { get; set; } = "";

    public string? Reasoning { get; set; }

    /// <summary>JSON array of <c>data:</c> URIs attached to a user message.</summary>
    public string? ImagesJson { get; set; }

    public DateTimeOffset CreatedAt { get; set; }
}

/// <summary>Adds the conversation tables to the brain database.</summary>
public sealed class LlmModelContributor : IModelContributor
{
    public void Configure(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<Conversation>(e =>
        {
            e.ToTable("Conversations");
            e.HasOne<Account>().WithMany().HasForeignKey(c => c.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(c => new { c.AccountId, c.UpdatedAt });
        });

        modelBuilder.Entity<ConversationMessage>(e =>
        {
            e.ToTable("ConversationMessages");
            e.HasOne<Conversation>().WithMany().HasForeignKey(m => m.ConversationId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(m => new { m.ConversationId, m.Position }).IsUnique();
        });
    }
}
