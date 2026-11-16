using System.ClientModel;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using OpenAI.Chat;
using ServeurIa.Tests.Brain;

namespace ServeurIa.Tests.Llm;

/// <summary>The OpenAI API as seen by the official SDK (and raw HTTP where the SDK hides the wire), against the FakeEngine through the real scheduler.</summary>
public class OpenAiContractTests
{
    [Fact]
    public async Task ChatCompletionReturnsTheAnswerAndUsage()
    {
        using var brain = new LlmBrain();
        var chat = brain.OpenAiChat(await brain.KeyAsync("llm"));

        ChatCompletion completion = await chat.CompleteChatAsync([new UserChatMessage("hello world")]);

        Assert.Equal("echo: hello world", completion.Content[0].Text);
        Assert.Equal(ChatFinishReason.Stop, completion.FinishReason);
        Assert.Equal(2, completion.Usage.InputTokenCount);
        Assert.True(completion.Usage.OutputTokenCount > 0);
        Assert.Equal("fake-llm", completion.Model);
    }

    [Fact]
    public async Task StreamingDeliversTokensInOrderThenUsage()
    {
        using var brain = new LlmBrain();
        var chat = brain.OpenAiChat(await brain.KeyAsync("llm"));

        var text = new System.Text.StringBuilder();
        ChatTokenUsage? usage = null;
        await foreach (var update in chat.CompleteChatStreamingAsync([new UserChatMessage("one two three")]))
        {
            foreach (var part in update.ContentUpdate)
            {
                text.Append(part.Text);
            }

            usage ??= update.Usage;
        }

        Assert.Equal("echo: one two three", text.ToString());
        Assert.NotNull(usage);
        Assert.Equal(3, usage.InputTokenCount);
    }

    [Fact]
    public async Task StreamFramesEndWithDoneAndIncludeUsageOnlyOnRequest()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        async Task<List<JsonElement>> FramesAsync(object streamOptions)
        {
            using var response = await LlmBrain.PostAsync(
                http,
                "/v1/chat/completions",
                new { model = "fake-llm", stream = true, stream_options = streamOptions, messages = new[] { new { role = "user", content = "hi" } } },
                stream: true);
            Assert.Equal("text/event-stream", response.Content.Headers.ContentType?.MediaType);
            var frames = await LlmBrain.DataFramesAsync(response);
            Assert.Equal("[DONE]", frames[^1]);
            return [.. frames[..^1].Select(LlmBrain.Parse)];
        }

        var withUsage = await FramesAsync(new { include_usage = true });
        Assert.Equal("assistant", withUsage[0].GetProperty("choices")[0].GetProperty("delta").GetProperty("role").GetString());
        Assert.Equal(0, withUsage[^1].GetProperty("choices").GetArrayLength());
        Assert.True(withUsage[^1].GetProperty("usage").GetProperty("completion_tokens").GetInt32() > 0);
        Assert.Equal("stop", withUsage[^2].GetProperty("choices")[0].GetProperty("finish_reason").GetString());

        var without = await FramesAsync(new { include_usage = false });
        Assert.All(without, f => Assert.False(f.TryGetProperty("usage", out _)));
        Assert.Equal("stop", without[^1].GetProperty("choices")[0].GetProperty("finish_reason").GetString());
    }

    [Fact]
    public async Task ToolCallsComeBackWithTheirArgumentsInBothModes()
    {
        using var brain = new LlmBrain();
        var chat = brain.OpenAiChat(await brain.KeyAsync("llm"));
        var options = new ChatCompletionOptions();
        options.Tools.Add(ChatTool.CreateFunctionTool("get_weather", "Weather of a city", BinaryData.FromString("""{"type":"object","properties":{"city":{"type":"string"}}}""")));
        List<ChatMessage> messages = [new UserChatMessage("please call:get_weather")];

        ChatCompletion completion = await chat.CompleteChatAsync(messages, options);

        Assert.Equal(ChatFinishReason.ToolCalls, completion.FinishReason);
        var call = Assert.Single(completion.ToolCalls);
        Assert.Equal("get_weather", call.FunctionName);
        Assert.Equal("{}", call.FunctionArguments.ToString());

        string? streamedName = null;
        var streamedArgs = new System.Text.StringBuilder();
        ChatFinishReason? finish = null;
        await foreach (var update in chat.CompleteChatStreamingAsync(messages, options))
        {
            foreach (var toolUpdate in update.ToolCallUpdates)
            {
                streamedName ??= toolUpdate.FunctionName;
                streamedArgs.Append(toolUpdate.FunctionArgumentsUpdate.ToString());
            }

            finish = update.FinishReason ?? finish;
        }

        Assert.Equal(ChatFinishReason.ToolCalls, finish);
        Assert.Equal("get_weather", streamedName);
        Assert.Equal("{}", streamedArgs.ToString());
    }

    [Fact]
    public async Task ToolResultsAndHistoryAreAccepted()
    {
        using var brain = new LlmBrain();
        var chat = brain.OpenAiChat(await brain.KeyAsync("llm"));
        var options = new ChatCompletionOptions();
        options.Tools.Add(ChatTool.CreateFunctionTool("get_weather"));
        var call = ChatToolCall.CreateFunctionToolCall("call_0", "get_weather", BinaryData.FromString("{}"));

        ChatCompletion completion = await chat.CompleteChatAsync(
            [new UserChatMessage("weather?"), new AssistantChatMessage([call]), new ToolChatMessage("call_0", "sunny"), new UserChatMessage("thanks")],
            options);

        Assert.Equal("echo: thanks", completion.Content[0].Text);
    }

    [Fact]
    public async Task ReasoningIsExposedAsReasoningContentInBothModes()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));
        var body = new { model = "fake-llm", reasoning_effort = "high", messages = new[] { new { role = "user", content = "hi" } } };

        using var plain = await LlmBrain.PostAsync(http, "/v1/chat/completions", body);
        var message = LlmBrain.Parse(await plain.Content.ReadAsStringAsync()).GetProperty("choices")[0].GetProperty("message");
        Assert.Equal("thinking (high)", message.GetProperty("reasoning_content").GetString());
        Assert.Equal("echo: hi", message.GetProperty("content").GetString());

        using var streamed = await LlmBrain.PostAsync(http, "/v1/chat/completions", new { body.model, body.reasoning_effort, body.messages, stream = true }, stream: true);
        var deltas = (await LlmBrain.DataFramesAsync(streamed)).Where(f => f != "[DONE]").Select(LlmBrain.Parse)
            .Select(f => f.GetProperty("choices")[0].GetProperty("delta")).ToList();
        Assert.Equal("thinking (high)", deltas.Single(d => d.TryGetProperty("reasoning_content", out _)).GetProperty("reasoning_content").GetString());
    }

    [Fact]
    public async Task ImagesAsDataUrisAreAcceptedAndBadOnesRejected()
    {
        using var brain = new LlmBrain();
        var chat = brain.OpenAiChat(await brain.KeyAsync("llm"));
        var png = BinaryData.FromBytes(Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="));

        ChatCompletion ok = await chat.CompleteChatAsync(
            [new UserChatMessage(ChatMessageContentPart.CreateTextPart("what is this"), ChatMessageContentPart.CreateImagePart(png, "image/png"))]);
        Assert.Equal("echo: what is this", ok.Content[0].Text);

        var notAnImage = Assert.ThrowsAsync<ClientResultException>(() => chat.CompleteChatAsync(
            [new UserChatMessage(ChatMessageContentPart.CreateImagePart(new Uri("data:text/plain;base64,aGVsbG8=")))]));
        Assert.Equal(400, (await notAnImage).Status);
    }

    [Fact]
    public async Task UnknownModelIs404WithTheOpenAiEnvelope()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        using var response = await LlmBrain.PostAsync(http, "/v1/chat/completions", new { model = "no-such-model", messages = new[] { new { role = "user", content = "hi" } } });

        Assert.Equal(HttpStatusCode.NotFound, response.StatusCode);
        var error = LlmBrain.Parse(await response.Content.ReadAsStringAsync()).GetProperty("error");
        Assert.Equal("model_not_found", error.GetProperty("code").GetString());
        Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
        Assert.Contains("no-such-model", error.GetProperty("message").GetString());
    }

    [Theory]
    [InlineData("""{"messages":[{"role":"user","content":"hi"}]}""", "model")]
    [InlineData("""{"model":"fake-llm"}""", "messages")]
    [InlineData("""{"model":"fake-llm","messages":[{"role":"wizard","content":"hi"}]}""", "messages")]
    [InlineData("""{"model":"fake-llm","n":2,"messages":[{"role":"user","content":"hi"}]}""", "n")]
    [InlineData("""{"model":"fake-llm","reasoning_effort":"loud","messages":[{"role":"user","content":"hi"}]}""", "reasoning_effort")]
    [InlineData("""{"model":"fake-llm","messages":[{"role":"user","content":[{"type":"input_audio"}]}]}""", "messages")]
    public async Task InvalidRequestsAre400NamingTheField(string json, string param)
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        using var response = await http.PostAsync("/v1/chat/completions", new StringContent(json, System.Text.Encoding.UTF8, "application/json"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal(param, LlmBrain.Parse(await response.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("param").GetString());
    }

    [Fact]
    public async Task MalformedJsonIs400()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        using var response = await http.PostAsync("/v1/chat/completions", new StringContent("{not json", System.Text.Encoding.UTF8, "application/json"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal("invalid_request_error", LlmBrain.Parse(await response.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("type").GetString());
    }

    [Fact]
    public async Task CompletionsAnswerAPromptInBothModes()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        using var plain = await LlmBrain.PostAsync(http, "/v1/completions", new { model = "fake-llm", prompt = "good morning", max_tokens = 16 });
        var body = LlmBrain.Parse(await plain.Content.ReadAsStringAsync());
        Assert.Equal("text_completion", body.GetProperty("object").GetString());
        Assert.Equal("echo: good morning", body.GetProperty("choices")[0].GetProperty("text").GetString());

        using var streamed = await LlmBrain.PostAsync(http, "/v1/completions", new { model = "fake-llm", prompt = "good morning", stream = true }, stream: true);
        var frames = await LlmBrain.DataFramesAsync(streamed);
        Assert.Equal("[DONE]", frames[^1]);
        var text = string.Concat(frames[..^1].Select(f => LlmBrain.Parse(f).GetProperty("choices")[0].GetProperty("text").GetString()));
        Assert.Equal("echo: good morning", text);

        using var many = await LlmBrain.PostAsync(http, "/v1/completions", new { model = "fake-llm", prompt = new[] { "a", "b" } });
        Assert.Equal(HttpStatusCode.BadRequest, many.StatusCode);
    }

    [Fact]
    public async Task MaxTokensStopsTheAnswerWithLength()
    {
        using var brain = new LlmBrain();
        var chat = brain.OpenAiChat(await brain.KeyAsync("llm"));

        ChatCompletion completion = await chat.CompleteChatAsync([new UserChatMessage("a b c d e f")], new ChatCompletionOptions { MaxOutputTokenCount = 2 });

        Assert.Equal(ChatFinishReason.Length, completion.FinishReason);
        Assert.Equal("echo: a", completion.Content[0].Text);
    }

    [Fact]
    public async Task ModelsListsWhatTheEngineServes()
    {
        using var brain = new LlmBrain();
        var key = await brain.KeyAsync("llm");
        using var http = brain.Http(key);

        // A first request starts the engine; its ListModels then feeds /v1/models.
        await brain.OpenAiChat(key).CompleteChatAsync([new UserChatMessage("hi")]);
        var models = LlmBrain.Parse(await http.GetStringAsync("/v1/models"));

        Assert.Equal("list", models.GetProperty("object").GetString());
        var model = models.GetProperty("data").EnumerateArray().Single();
        Assert.Equal("fake-llm", model.GetProperty("id").GetString());
        Assert.Equal("fake-engine", model.GetProperty("owned_by").GetString());
        Assert.True(model.GetProperty("reasoning").GetBoolean());
        Assert.Equal(4096, model.GetProperty("context_length").GetInt32());
        Assert.Equal("fake-llm", LlmBrain.Parse(await http.GetStringAsync("/v1/models/fake-llm")).GetProperty("id").GetString());
        Assert.Equal(HttpStatusCode.NotFound, (await http.GetAsync("/v1/models/nope")).StatusCode);
    }

    [Fact]
    public async Task KeysAreCheckedForTheLlmScope()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        var llmKey = await brain.Factory.CreateKeyAsync(admin, "llm");
        var audioKey = await brain.Factory.CreateKeyAsync(admin, "audio");
        var body = new { model = "fake-llm", messages = new[] { new { role = "user", content = "hi" } } };

        using var allowed = brain.Http(llmKey);
        using var wrongScope = brain.Http(audioKey);
        using var viaHeader = brain.Http(apiKeyHeader: llmKey);
        using var anonymous = brain.Http();
        using var unknownKey = brain.Http("sia_" + new string('x', 32));

        Assert.Equal(HttpStatusCode.OK, (await LlmBrain.PostAsync(allowed, "/v1/chat/completions", body)).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await LlmBrain.PostAsync(viaHeader, "/v1/chat/completions", body)).StatusCode);

        using var forbidden = await LlmBrain.PostAsync(wrongScope, "/v1/chat/completions", body);
        Assert.Equal(HttpStatusCode.Forbidden, forbidden.StatusCode);
        Assert.Equal("permission_error", LlmBrain.Parse(await forbidden.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("type").GetString());
        Assert.Equal(HttpStatusCode.Forbidden, (await wrongScope.GetAsync("/v1/models")).StatusCode);

        using var noKey = await LlmBrain.PostAsync(anonymous, "/v1/chat/completions", body);
        Assert.Equal(HttpStatusCode.Unauthorized, noKey.StatusCode);
        Assert.Equal("authentication_error", LlmBrain.Parse(await noKey.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("type").GetString());
        Assert.Equal(HttpStatusCode.Unauthorized, (await LlmBrain.PostAsync(unknownKey, "/v1/chat/completions", body)).StatusCode);
    }

    [Fact]
    public async Task TheSdkRaisesItsOwnErrorsFromTheEnvelope()
    {
        using var brain = new LlmBrain();
        var key = await brain.KeyAsync("audio");

        var forbidden = await Assert.ThrowsAsync<ClientResultException>(() => brain.OpenAiChat(key).CompleteChatAsync([new UserChatMessage("hi")]));
        Assert.Equal(403, forbidden.Status);

        var missing = await Assert.ThrowsAsync<ClientResultException>(() => brain.OpenAiChat("sia_" + new string('y', 32), "nope").CompleteChatAsync([new UserChatMessage("hi")]));
        Assert.Equal(401, missing.Status);
    }

    [Fact]
    public async Task LeavingMidStreamStopsTheGenerationAndFreesTheLease()
    {
        using var brain = new LlmBrain(tokenDelayMs: 300);
        using var http = brain.Http(await brain.KeyAsync("llm"));
        using var cts = new CancellationTokenSource();
        var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
        {
            Content = JsonContent.Create(new { model = "fake-llm", stream = true, messages = new[] { new { role = "user", content = "a b c d e f g h i j" } } }),
        };

        using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cts.Token);
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(cts.Token));
        Assert.StartsWith("data: ", await reader.ReadLineAsync(cts.Token));

        // The engine is busy for this caller...
        Assert.Contains(brain.Scheduler.Snapshot.Instances, i => i.Leases == 1);

        // ...until it walks away.
        await cts.CancelAsync();
        reader.Dispose();
        response.Dispose();

        Assert.True(await brain.WaitUntilLeasesAreFreeAsync(), "the lease was not released after the client left");
    }

    [Fact]
    public async Task AFinishedStreamAlsoFreesTheLease()
    {
        using var brain = new LlmBrain();
        var chat = brain.OpenAiChat(await brain.KeyAsync("llm"));

        await foreach (var _ in chat.CompleteChatStreamingAsync([new UserChatMessage("a b")]))
        {
        }

        Assert.True(await brain.WaitUntilLeasesAreFreeAsync());
    }

    [Fact]
    public async Task ASecondRequestWaitsForTheBusyEngineThenRuns()
    {
        using var brain = new LlmBrain(tokenDelayMs: 150);
        var chat = brain.OpenAiChat(await brain.KeyAsync("llm"));

        var first = chat.CompleteChatAsync([new UserChatMessage("a b c")]);
        var second = chat.CompleteChatAsync([new UserChatMessage("d e f")]);
        var results = await Task.WhenAll(first, second);

        Assert.Equal(["echo: a b c", "echo: d e f"], results.Select(r => r.Value.Content[0].Text));
    }

    [Fact]
    public async Task ADisabledModuleAnswers503()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        var key = await brain.Factory.CreateKeyAsync(admin, "llm");
        Assert.Equal(HttpStatusCode.OK, (await admin.PutAsJsonAsync("/api/modules", new { enabled = new[] { "audio" } })).StatusCode);
        using var http = brain.Http(key);

        using var response = await LlmBrain.PostAsync(http, "/v1/chat/completions", new { model = "fake-llm", messages = new[] { new { role = "user", content = "hi" } } });

        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
        Assert.Equal("server_error", LlmBrain.Parse(await response.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("type").GetString());
    }
}
