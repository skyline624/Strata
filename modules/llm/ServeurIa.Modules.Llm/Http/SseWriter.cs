using System.Text;
using System.Text.Json.Nodes;

namespace ServeurIa.Modules.Llm.Http;

/// <summary>Server-sent events written by hand: Anthropic needs <c>event:</c> names and OpenAI ends with <c>[DONE]</c>.</summary>
public sealed class SseWriter(HttpResponse response)
{
    public Task StartAsync()
    {
        response.ContentType = "text/event-stream; charset=utf-8";
        response.Headers.CacheControl = "no-cache";
        response.Headers["X-Accel-Buffering"] = "no";
        return response.StartAsync();
    }

    public Task SendAsync(JsonNode data, string? eventName, CancellationToken ct) => SendRawAsync(data.ToJsonString(), eventName, ct);

    public async Task SendRawAsync(string data, string? eventName, CancellationToken ct)
    {
        var frame = eventName is null ? $"data: {data}\n\n" : $"event: {eventName}\ndata: {data}\n\n";
        await response.Body.WriteAsync(Encoding.UTF8.GetBytes(frame), ct);
        await response.Body.FlushAsync(ct);
    }
}
