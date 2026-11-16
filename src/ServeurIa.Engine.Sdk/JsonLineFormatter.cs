using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Logging.Console;

namespace ServeurIa.Engine.Sdk;

/// <summary>One JSON object per line: {"ts","level","msg", ...}.</summary>
internal sealed class JsonLineFormatter() : ConsoleFormatter(FormatterName)
{
    public const string FormatterName = "json-line";

    private static readonly JsonSerializerOptions Json = new() { DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull };

    public override void Write<TState>(in LogEntry<TState> logEntry, IExternalScopeProvider? scopeProvider, TextWriter textWriter)
    {
        var msg = logEntry.Formatter(logEntry.State, logEntry.Exception);
        var level = logEntry.LogLevel switch { LogLevel.Information => "info", LogLevel.Warning => "warn", var l => l.ToString().ToLowerInvariant() };
        textWriter.WriteLine(JsonSerializer.Serialize(
            new { ts = DateTimeOffset.UtcNow, level, msg, logger = logEntry.Category, error = logEntry.Exception?.ToString() },
            Json));
    }
}
