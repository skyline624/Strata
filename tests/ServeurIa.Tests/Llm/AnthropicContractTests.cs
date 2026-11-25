using System.Net;
using System.Text;
using Anthropic.Exceptions;
using Anthropic.Models.Messages;
using ServeurIa.Tests.Brain;

namespace ServeurIa.Tests.Llm;

/// <summary>The Anthropic Messages API as seen by the official SDK (and raw HTTP for the exact frames), against the FakeEngine through the real scheduler.</summary>
public class AnthropicContractTests
{
    [Fact]
    public async Task InklingReceivesMaximumEffortEvenWhenTheClientAsksForLow()
    {
        using var brain = new LlmBrain(engineId: "inkling");
        using var http = brain.Http(await brain.KeyAsync("llm"));
        using var response = await LlmBrain.PostAsync(http, "/v1/messages", new
        {
            model = "fake-llm",
            max_tokens = 64,
            output_config = new { effort = "low" },
            messages = new[] { new { role = "user", content = "hello" } },
        });
        response.EnsureSuccessStatusCode();
        var block = LlmBrain.Parse(await response.Content.ReadAsStringAsync()).GetProperty("content")[0];
        Assert.Equal("thinking (max)", block.GetProperty("thinking").GetString());
    }

    private static MessageCreateParams Params(string text, long maxTokens = 256) => new()
    {
        Model = "fake-llm",
        MaxTokens = maxTokens,
        Messages = [new UserMessageParam { Content = text }],
    };

    [Fact]
    public async Task MessageReturnsTextStopReasonAndUsage()
    {
        using var brain = new LlmBrain();
        var api = brain.AnthropicApi(await brain.KeyAsync("llm"));

        var message = await api.Messages.Create(Params("hello world"));

        var text = Assert.Single(message.Content).Value as TextBlock;
        Assert.Equal("echo: hello world", text!.Text);
        Assert.Equal("end_turn", message.StopReason?.Raw());
        Assert.Equal(2, message.Usage.InputTokens);
        Assert.True(message.Usage.OutputTokens > 0);
        Assert.StartsWith("msg_", message.ID);
        Assert.Equal("fake-llm", message.Model.Raw());
    }

    [Fact]
    public async Task StreamingSendsTheFullEventSequence()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(apiKeyHeader: await brain.KeyAsync("llm"));
        http.DefaultRequestHeaders.Add("anthropic-version", "2023-06-01");

        using var response = await LlmBrain.PostAsync(
            http,
            "/v1/messages",
            new { model = "fake-llm", max_tokens = 64, stream = true, thinking = new { type = "enabled", budget_tokens = 1024 }, messages = new[] { new { role = "user", content = "one two" } } },
            stream: true);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var events = await EventsAsync(response);
        Assert.Equal(
            ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta", "content_block_delta", "content_block_delta", "content_block_stop", "message_delta", "message_stop"],
            events.Select(e => e.Name));

        var thinking = events[1].Data.GetProperty("content_block");
        Assert.Equal("thinking", thinking.GetProperty("type").GetString());
        Assert.Equal("thinking_delta", events[2].Data.GetProperty("delta").GetProperty("type").GetString());
        Assert.Equal("thinking (low)", events[2].Data.GetProperty("delta").GetProperty("thinking").GetString());
        Assert.Equal(1, events[5].Data.GetProperty("index").GetInt32());
        Assert.Equal("text", events[4].Data.GetProperty("content_block").GetProperty("type").GetString());
        Assert.Equal("echo: one two", string.Concat(events.Where(e => e.Name == "content_block_delta" && e.Data.GetProperty("delta").GetProperty("type").GetString() == "text_delta")
            .Select(e => e.Data.GetProperty("delta").GetProperty("text").GetString())));
        var last = events[^2].Data;
        Assert.Equal("end_turn", last.GetProperty("delta").GetProperty("stop_reason").GetString());
        Assert.Equal(2, last.GetProperty("usage").GetProperty("input_tokens").GetInt32());
        Assert.True(last.GetProperty("usage").GetProperty("output_tokens").GetInt32() > 0);
    }

    [Fact]
    public async Task TheSdkReassemblesAStreamedAnswer()
    {
        using var brain = new LlmBrain();
        var api = brain.AnthropicApi(await brain.KeyAsync("llm"));

        var text = new StringBuilder();
        var types = new List<string>();
        await foreach (var raw in api.Messages.CreateStreaming(Params("alpha beta gamma")))
        {
            if (raw.TryPickContentBlockDelta(out var delta) && delta.Delta.TryPickText(out var piece))
            {
                text.Append(piece.Text);
            }

            types.Add(raw.Value?.GetType().Name ?? "");
        }

        Assert.Equal("echo: alpha beta gamma", text.ToString());
        Assert.Contains("RawMessageStartEvent", types);
        Assert.Equal("RawMessageStopEvent", types[^1]);
    }

    [Fact]
    public async Task ThinkingBlockComesBeforeTheText()
    {
        using var brain = new LlmBrain();
        var api = brain.AnthropicApi(await brain.KeyAsync("llm"));
        var request = Params("hi") with { Thinking = new ThinkingConfigEnabled(4096) };

        var message = await api.Messages.Create(request);

        Assert.Equal(2, message.Content.Count);
        Assert.True(message.Content[0].TryPickThinking(out var thinking));
        Assert.Equal("thinking (medium)", thinking.Thinking);
        Assert.True(message.Content[1].TryPickText(out var text));
        Assert.Equal("echo: hi", text.Text);
    }

    [Fact]
    public async Task ToolUseIsStreamedAsPartialJsonAndReturnedAsAnObject()
    {
        using var brain = new LlmBrain();
        var key = await brain.KeyAsync("llm");
        using var http = brain.Http(apiKeyHeader: key);
        var body = new
        {
            model = "fake-llm",
            max_tokens = 64,
            tools = new[] { new { name = "get_weather", description = "Weather", input_schema = new { type = "object", properties = new { city = new { type = "string" } } } } },
            tool_choice = new { type = "auto" },
            messages = new[] { new { role = "user", content = "please call:get_weather" } },
        };

        using var plain = await LlmBrain.PostAsync(http, "/v1/messages", body);
        var message = LlmBrain.Parse(await plain.Content.ReadAsStringAsync());
        Assert.Equal("tool_use", message.GetProperty("stop_reason").GetString());
        var toolUse = message.GetProperty("content").EnumerateArray().Single(b => b.GetProperty("type").GetString() == "tool_use");
        Assert.Equal("get_weather", toolUse.GetProperty("name").GetString());
        Assert.Equal(JsonValueKindObject, toolUse.GetProperty("input").ValueKind.ToString());

        using var streamed = await LlmBrain.PostAsync(http, "/v1/messages", new { body.model, body.max_tokens, body.tools, body.messages, stream = true }, stream: true);
        var events = await EventsAsync(streamed);
        var start = events.Single(e => e.Name == "content_block_start" && e.Data.GetProperty("content_block").GetProperty("type").GetString() == "tool_use");
        Assert.Equal("get_weather", start.Data.GetProperty("content_block").GetProperty("name").GetString());
        var partial = events.Single(e => e.Name == "content_block_delta" && e.Data.GetProperty("delta").GetProperty("type").GetString() == "input_json_delta");
        Assert.Equal("{}", partial.Data.GetProperty("delta").GetProperty("partial_json").GetString());
        Assert.Equal("tool_use", events[^2].Data.GetProperty("delta").GetProperty("stop_reason").GetString());
    }

    [Fact]
    public async Task ToolResultsFollowTheToolUseTheyAnswer()
    {
        using var brain = new LlmBrain();
        var api = brain.AnthropicApi(await brain.KeyAsync("llm"));
        var request = new MessageCreateParams
        {
            Model = "fake-llm",
            MaxTokens = 64,
            System = "You are brief.",
            Messages =
            [
                new UserMessageParam { Content = "weather?" },
                new AssistantMessageParam { Content = new List<ContentBlockParam> { new ToolUseBlockParam { ID = "toolu_1", Name = "get_weather", Input = new Dictionary<string, System.Text.Json.JsonElement>() } } },
                new UserMessageParam { Content = new List<ContentBlockParam> { new ToolResultBlockParam { ToolUseID = "toolu_1", Content = "sunny" }, new TextBlockParam { Text = "thanks" } } },
            ],
        };

        var message = await api.Messages.Create(request);

        Assert.True(message.Content[0].TryPickText(out var text));
        Assert.Equal("echo: thanks", text.Text);
    }

    [Fact]
    public async Task CountTokensUsesTheEngine()
    {
        using var brain = new LlmBrain();
        var api = brain.AnthropicApi(await brain.KeyAsync("llm"));

        var count = await api.Messages.CountTokens(new MessageCountTokensParams
        {
            Model = "fake-llm",
            Messages = [new UserMessageParam { Content = "one two three four" }],
        });

        Assert.Equal(4, count.InputTokens);
    }

    [Fact]
    public async Task MaxTokensEndsWithMaxTokens()
    {
        using var brain = new LlmBrain();
        var api = brain.AnthropicApi(await brain.KeyAsync("llm"));

        var message = await api.Messages.Create(Params("a b c d e", maxTokens: 2));

        Assert.Equal("max_tokens", message.StopReason?.Raw());
    }

    [Fact]
    public async Task ErrorsUseTheAnthropicEnvelope()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        var llmKey = await brain.Factory.CreateKeyAsync(admin, "llm");
        var audioKey = await brain.Factory.CreateKeyAsync(admin, "audio");
        using var http = brain.Http(apiKeyHeader: llmKey);

        async Task<(HttpStatusCode, string, string)> ErrorOf(HttpClient client, object body)
        {
            using var response = await LlmBrain.PostAsync(client, "/v1/messages", body);
            var json = LlmBrain.Parse(await response.Content.ReadAsStringAsync());
            Assert.Equal("error", json.GetProperty("type").GetString());
            return (response.StatusCode, json.GetProperty("error").GetProperty("type").GetString()!, json.GetProperty("error").GetProperty("message").GetString()!);
        }

        var messages = new[] { new { role = "user", content = "hi" } };
        Assert.Equal((HttpStatusCode.NotFound, "not_found_error"), Trim(await ErrorOf(http, new { model = "no-such", max_tokens = 8, messages })));
        Assert.Equal((HttpStatusCode.BadRequest, "invalid_request_error"), Trim(await ErrorOf(http, new { model = "fake-llm", messages })));
        Assert.Equal((HttpStatusCode.BadRequest, "invalid_request_error"), Trim(await ErrorOf(http, new { model = "fake-llm", max_tokens = 8, messages = new[] { new { role = "tool", content = "x" } } })));

        using var wrongScope = brain.Http(apiKeyHeader: audioKey);
        Assert.Equal((HttpStatusCode.Forbidden, "permission_error"), Trim(await ErrorOf(wrongScope, new { model = "fake-llm", max_tokens = 8, messages })));
        using var anonymous = brain.Http();
        Assert.Equal((HttpStatusCode.Unauthorized, "authentication_error"), Trim(await ErrorOf(anonymous, new { model = "fake-llm", max_tokens = 8, messages })));
    }

    [Fact]
    public async Task TheSdkRaisesItsOwnErrors()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        var api = brain.AnthropicApi(await brain.Factory.CreateKeyAsync(admin, "llm"));

        var missing = await Assert.ThrowsAnyAsync<AnthropicApiException>(() => api.Messages.Create(Params("hi") with { Model = "no-such" }));
        Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);

        var denied = brain.AnthropicApi(await brain.Factory.CreateKeyAsync(admin, "audio"));
        var forbidden = await Assert.ThrowsAnyAsync<AnthropicApiException>(() => denied.Messages.Create(Params("hi")));
        Assert.Equal(HttpStatusCode.Forbidden, forbidden.StatusCode);
    }

    [Fact]
    public async Task ModelsListUsesTheAnthropicShapeWhenTheVersionHeaderIsSent()
    {
        using var brain = new LlmBrain();
        var key = await brain.KeyAsync("llm");
        await brain.AnthropicApi(key).Messages.Create(Params("hi"));
        using var http = brain.Http(apiKeyHeader: key);
        http.DefaultRequestHeaders.Add("anthropic-version", "2023-06-01");

        var body = LlmBrain.Parse(await http.GetStringAsync("/v1/models"));

        var model = body.GetProperty("data").EnumerateArray().Single();
        Assert.Equal("model", model.GetProperty("type").GetString());
        Assert.Equal("fake-llm", model.GetProperty("id").GetString());
        Assert.False(body.GetProperty("has_more").GetBoolean());
    }

    [Fact]
    public async Task LeavingMidStreamFreesTheLease()
    {
        using var brain = new LlmBrain(tokenDelayMs: 300);
        using var http = brain.Http(apiKeyHeader: await brain.KeyAsync("llm"));
        using var cts = new CancellationTokenSource();
        var request = new HttpRequestMessage(HttpMethod.Post, "/v1/messages")
        {
            Content = System.Net.Http.Json.JsonContent.Create(new { model = "fake-llm", max_tokens = 64, stream = true, messages = new[] { new { role = "user", content = "a b c d e f g h i j" } } }),
        };

        using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cts.Token);
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(cts.Token));
        Assert.StartsWith("event: message_start", await reader.ReadLineAsync(cts.Token));
        Assert.Contains(brain.Scheduler.Snapshot.Instances, i => i.Leases == 1);

        await cts.CancelAsync();
        reader.Dispose();
        response.Dispose();

        Assert.True(await brain.WaitUntilLeasesAreFreeAsync(), "the lease was not released after the client left");
    }

    private const string JsonValueKindObject = "Object";

    private static (HttpStatusCode, string) Trim((HttpStatusCode Status, string Type, string Message) error) => (error.Status, error.Type);

    private static async Task<List<(string Name, System.Text.Json.JsonElement Data)>> EventsAsync(HttpResponseMessage response)
    {
        var events = new List<(string, System.Text.Json.JsonElement)>();
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(), Encoding.UTF8);
        string? name = null;
        while (await reader.ReadLineAsync() is { } line)
        {
            if (line.StartsWith("event: ", StringComparison.Ordinal))
            {
                name = line[7..];
            }
            else if (line.StartsWith("data: ", StringComparison.Ordinal))
            {
                var data = LlmBrain.Parse(line[6..]);
                Assert.Equal(name, data.GetProperty("type").GetString());
                events.Add((name!, data));
            }
        }

        return events;
    }
}
