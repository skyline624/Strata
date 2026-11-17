using ServeurIa.Core.Access;

namespace ServeurIa.Modules.Llm.Responses;

/// <summary>A response kept for <c>GET /v1/responses/{id}</c> and <c>previous_response_id</c>. Personal: the account filter hides other accounts' rows.</summary>
public sealed class StoredResponse : IAccountOwned
{
    /// <summary>The id the API gave (<c>resp_...</c>).</summary>
    public string Id { get; set; } = "";

    public Guid AccountId { get; set; }

    public string Model { get; set; } = "";

    /// <summary><c>completed</c>, <c>incomplete</c>, <c>failed</c> or <c>cancelled</c>.</summary>
    public string Status { get; set; } = "";

    /// <summary>The response object as the API returned it.</summary>
    public string ResponseJson { get; set; } = "";

    /// <summary>The conversation up to and including this response, as Responses input items: what <c>previous_response_id</c> replays.</summary>
    public string ItemsJson { get; set; } = "[]";

    public DateTimeOffset CreatedAt { get; set; }

    /// <summary>After this the response is gone (the <c>llm.responses.retentionDays</c> setting, 30 days by default).</summary>
    public DateTimeOffset ExpiresAt { get; set; }
}
