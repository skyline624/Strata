#pragma warning disable OPENAI001 // the Responses client of the OpenAI SDK is marked experimental

using System.ClientModel;
using System.ClientModel.Primitives;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using OpenAI.Responses;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Llm.Responses;

namespace ServeurIa.Tests.Llm;

/// <summary>The OpenAI Responses API (what Codex speaks) as seen by the official SDK and, for the exact events and fields, as raw HTTP and SSE.</summary>
public class ResponsesContractTests
{
    private const string WeatherSchema = """{"type":"object","properties":{"city":{"type":"string"}}}""";

    private static ResponsesClient Sdk(LlmBrain brain, string key) => new(
        new ApiKeyCredential(key),
        new ResponsesClientOptions
        {
            Endpoint = new Uri("http://localhost/v1"),
            Transport = new HttpClientPipelineTransport(brain.Http()),
            RetryPolicy = new ClientRetryPolicy(0),
        });

    private static CreateResponseOptions Options(params ResponseItem[] input)
    {
        var options = new CreateResponseOptions { Model = "fake-llm" };
        foreach (var item in input)
        {
            options.InputItems.Add(item);
        }

        return options;
    }

    private static async Task<List<(string Event, JsonElement Data)>> EventsAsync(HttpResponseMessage response)
    {
        var events = new List<(string, JsonElement)>();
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
                events.Add((name!, LlmBrain.Parse(line[6..])));
                name = null;
            }
        }

        return events;
    }

    private static async Task<List<(string Event, JsonElement Data)>> StreamAsync(HttpClient http, object body)
    {
        using var response = await LlmBrain.PostAsync(http, "/v1/responses", body, stream: true);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("text/event-stream", response.Content.Headers.ContentType?.MediaType);
        return await EventsAsync(response);
    }

    private static object[] UserInput(string text) => [new { role = "user", content = text }];

    private static async Task<JsonElement> PostAsync(HttpClient http, object body)
    {
        using var response = await LlmBrain.PostAsync(http, "/v1/responses", body);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        return LlmBrain.Parse(await response.Content.ReadAsStringAsync());
    }

    private static async Task<StoredResponse> StoredAsync(LlmBrain brain, string id)
    {
        await using var scope = brain.Factory.Services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        return await db.Set<StoredResponse>().IgnoreQueryFilters().SingleAsync(r => r.Id == id);
    }

    [Fact]
    public async Task SdkNonStreamingReturnsTheOutputAndUsage()
    {
        using var brain = new LlmBrain();
        var client = Sdk(brain, await brain.KeyAsync("llm"));

        ResponseResult result = await client.CreateResponseAsync(Options(ResponseItem.CreateUserMessageItem("hello world")));

        Assert.Equal("echo: hello world", result.GetOutputText());
        Assert.Equal(ResponseStatus.Completed, result.Status);
        Assert.Equal("fake-llm", result.Model);
        Assert.StartsWith("resp_", result.Id, StringComparison.Ordinal);
        Assert.Equal(2, result.Usage.InputTokenCount);
        Assert.Equal(result.Usage.InputTokenCount + result.Usage.OutputTokenCount, result.Usage.TotalTokenCount);
    }

    [Fact]
    public async Task SdkStreamingDeliversTheEventsInOrderAndTheFinalResponse()
    {
        using var brain = new LlmBrain();
        var client = Sdk(brain, await brain.KeyAsync("llm"));

        var kinds = new List<string>();
        var text = new StringBuilder();
        ResponseResult? completed = null;
        var options = Options(ResponseItem.CreateUserMessageItem("one two three"));
        options.StreamingEnabled = true;
        await foreach (var update in await client.CreateResponseStreamingAsync(options))
        {
            kinds.Add(update.GetType().Name);
            switch (update)
            {
                case StreamingResponseOutputTextDeltaUpdate delta:
                    text.Append(delta.Delta);
                    break;
                case StreamingResponseCompletedUpdate done:
                    completed = done.Response;
                    break;
            }
        }

        Assert.Equal("echo: one two three", text.ToString());
        Assert.Equal(nameof(StreamingResponseCreatedUpdate), kinds[0]);
        Assert.Equal(nameof(StreamingResponseInProgressUpdate), kinds[1]);
        Assert.Equal(nameof(StreamingResponseCompletedUpdate), kinds[^1]);
        Assert.Equal("echo: one two three", completed!.GetOutputText());
        Assert.Equal(3, completed.Usage.InputTokenCount);
    }

    [Fact]
    public async Task SdkFunctionCallsComeBackAsItemsAndTheirOutputsAreAccepted()
    {
        using var brain = new LlmBrain();
        var client = Sdk(brain, await brain.KeyAsync("llm"));
        var options = Options(ResponseItem.CreateUserMessageItem("please call:get_weather"));
        options.Tools.Add(ResponseTool.CreateFunctionTool("get_weather", BinaryData.FromString(WeatherSchema), false, "Weather of a city"));

        ResponseResult first = await client.CreateResponseAsync(options);

        var call = Assert.Single(first.OutputItems.OfType<FunctionCallResponseItem>());
        Assert.Equal("get_weather", call.FunctionName);
        Assert.Equal("call_0", call.CallId);
        Assert.Equal("{}", call.FunctionArguments.ToString());

        var next = Options(
            ResponseItem.CreateUserMessageItem("weather?"),
            ResponseItem.CreateFunctionCallItem("call_0", "get_weather", BinaryData.FromString("{}")),
            ResponseItem.CreateFunctionCallOutputItem("call_0", "sunny"),
            ResponseItem.CreateUserMessageItem("thanks"));
        next.Tools.Add(ResponseTool.CreateFunctionTool("get_weather", BinaryData.FromString(WeatherSchema), false, "Weather of a city"));
        Assert.Equal("echo: thanks", (await client.CreateResponseAsync(next)).Value.GetOutputText());
    }

    [Fact]
    public async Task SdkChainsResponsesWithPreviousResponseIdAndReadsThemBack()
    {
        using var brain = new LlmBrain();
        var client = Sdk(brain, await brain.KeyAsync("llm"));

        ResponseResult first = await client.CreateResponseAsync(Options(ResponseItem.CreateUserMessageItem("one")));
        var second = Options(ResponseItem.CreateUserMessageItem("two"));
        second.PreviousResponseId = first.Id;
        ResponseResult chained = await client.CreateResponseAsync(second);
        ResponseResult read = await client.GetResponseAsync(first.Id);

        Assert.Equal(first.Id, chained.PreviousResponseId);
        Assert.Equal("echo: two", chained.GetOutputText());
        Assert.Equal("echo: one", read.GetOutputText());

        // The second response replays the whole conversation: user, assistant, user, assistant.
        var items = JsonDocument.Parse((await StoredAsync(brain, chained.Id)).ItemsJson).RootElement;
        Assert.Equal(["user", "assistant", "user", "assistant"], items.EnumerateArray().Select(i => i.GetProperty("role").GetString()));
        Assert.Equal("echo: one", items[1].GetProperty("content")[0].GetProperty("text").GetString());
    }

    [Fact]
    public async Task TextStreamHasTheEventsAndFieldsCodexReads()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        var events = await StreamAsync(http, new { model = "fake-llm", stream = true, instructions = "be brief", input = UserInput("a b c") });

        // Codex-relevant names, in order; every SSE "event:" line repeats the type of the data.
        var names = events.Select(e => e.Event).ToList();
        Assert.All(events, e => Assert.Equal(e.Event, e.Data.GetProperty("type").GetString()));
        Assert.Equal(["response.created", "response.in_progress", "response.output_item.added", "response.content_part.added"], names[..4]);
        Assert.Equal(["response.output_text.done", "response.content_part.done", "response.output_item.done", "response.completed"], names[^4..]);
        Assert.Equal(4, names.Count(n => n == "response.output_text.delta"));
        Assert.DoesNotContain(names, n => n == "[DONE]");
        Assert.Equal(Enumerable.Range(0, events.Count), events.Select(e => e.Data.GetProperty("sequence_number").GetInt32()));

        var created = events[0].Data.GetProperty("response");
        Assert.Equal("in_progress", created.GetProperty("status").GetString());
        Assert.Equal("be brief", created.GetProperty("instructions").GetString());
        var id = created.GetProperty("id").GetString();

        var added = events[2].Data;
        Assert.Equal(0, added.GetProperty("output_index").GetInt32());
        var item = added.GetProperty("item");
        Assert.Equal("message", item.GetProperty("type").GetString());
        Assert.Equal("assistant", item.GetProperty("role").GetString());
        var itemId = item.GetProperty("id").GetString();
        Assert.StartsWith("msg_", itemId, StringComparison.Ordinal);

        var delta = events.First(e => e.Event == "response.output_text.delta").Data;
        Assert.Equal(itemId, delta.GetProperty("item_id").GetString());
        Assert.Equal(0, delta.GetProperty("content_index").GetInt32());
        Assert.Equal("echo:", delta.GetProperty("delta").GetString());

        var done = events.First(e => e.Event == "response.output_item.done").Data.GetProperty("item");
        Assert.Equal("completed", done.GetProperty("status").GetString());
        var part = done.GetProperty("content")[0];
        Assert.Equal("output_text", part.GetProperty("type").GetString());
        Assert.Equal("echo: a b c", part.GetProperty("text").GetString());

        var response = events[^1].Data.GetProperty("response");
        Assert.Equal(id, response.GetProperty("id").GetString());
        Assert.Equal("completed", response.GetProperty("status").GetString());
        Assert.Equal("response", response.GetProperty("object").GetString());
        Assert.Equal("echo: a b c", response.GetProperty("output")[0].GetProperty("content")[0].GetProperty("text").GetString());
        var usage = response.GetProperty("usage");
        Assert.Equal(5, usage.GetProperty("input_tokens").GetInt32()); // the instructions and the input: the fake engine counts words
        Assert.True(usage.GetProperty("output_tokens").GetInt32() > 0);
        Assert.Equal(0, usage.GetProperty("input_tokens_details").GetProperty("cached_tokens").GetInt32());
        Assert.Equal(0, usage.GetProperty("output_tokens_details").GetProperty("reasoning_tokens").GetInt32());
    }

    [Fact]
    public async Task ReasoningThenTextThenAFunctionCallStreamAsThreeItems()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));
        var body = new
        {
            model = "fake-llm",
            stream = true,
            reasoning = new { effort = "high", summary = "auto" },
            tools = new object[] { new { type = "function", name = "get_weather", description = "d", parameters = new { type = "object" }, strict = false } },
            tool_choice = "auto",
            input = UserInput("please call:get_weather"),
        };

        var events = await StreamAsync(http, body);

        string[] expected =
        [
            "response.created", "response.in_progress",
            "response.output_item.added", "response.content_part.added", "response.reasoning_text.delta", "response.reasoning_text.done", "response.content_part.done", "response.output_item.done",
            "response.output_item.added", "response.content_part.added", "response.output_text.delta", "response.output_text.delta", "response.output_text.delta", "response.output_text.done", "response.content_part.done", "response.output_item.done",
            "response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.done", "response.output_item.done",
            "response.completed",
        ];
        Assert.Equal(expected, events.Select(e => e.Event));

        Assert.Equal([0, 1, 2], events.Where(e => e.Event == "response.output_item.added").Select(e => e.Data.GetProperty("output_index").GetInt32()));
        var reasoning = events[7].Data.GetProperty("item");
        Assert.Equal("reasoning", reasoning.GetProperty("type").GetString());
        Assert.Equal("thinking (high)", reasoning.GetProperty("content")[0].GetProperty("text").GetString());
        Assert.Equal("reasoning_text", reasoning.GetProperty("content")[0].GetProperty("type").GetString());
        Assert.Equal(0, reasoning.GetProperty("summary").GetArrayLength());

        var addedCall = events[16].Data.GetProperty("item");
        Assert.Equal("function_call", addedCall.GetProperty("type").GetString());
        Assert.Equal("get_weather", addedCall.GetProperty("name").GetString());
        Assert.Equal("call_0", addedCall.GetProperty("call_id").GetString());
        var itemId = addedCall.GetProperty("id").GetString();
        Assert.Equal(itemId, events[17].Data.GetProperty("item_id").GetString());
        Assert.Equal("{}", events[17].Data.GetProperty("delta").GetString());
        Assert.Equal("{}", events[18].Data.GetProperty("arguments").GetString());
        var doneCall = events[19].Data.GetProperty("item");
        Assert.Equal("{}", doneCall.GetProperty("arguments").GetString());
        Assert.Equal("completed", doneCall.GetProperty("status").GetString());

        var output = events[^1].Data.GetProperty("response").GetProperty("output");
        Assert.Equal(["reasoning", "message", "function_call"], output.EnumerateArray().Select(o => o.GetProperty("type").GetString()));
    }

    [Fact]
    public async Task MaxOutputTokensEndsWithAnIncompleteResponse()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        var events = await StreamAsync(http, new { model = "fake-llm", stream = true, max_output_tokens = 2, input = UserInput("a b c d e f") });

        Assert.Equal("response.incomplete", events[^1].Event);
        var response = events[^1].Data.GetProperty("response");
        Assert.Equal("incomplete", response.GetProperty("status").GetString());
        Assert.Equal("max_output_tokens", response.GetProperty("incomplete_details").GetProperty("reason").GetString());

        var plain = await PostAsync(http, new { model = "fake-llm", max_output_tokens = 2, input = UserInput("a b c d e f") });
        Assert.Equal("incomplete", plain.GetProperty("status").GetString());
        Assert.Equal("echo: a", plain.GetProperty("output")[0].GetProperty("content")[0].GetProperty("text").GetString());
    }

    [Fact]
    public async Task InstructionsAndDeveloperMessagesFormTheSystemPromptAndEffortAndSamplingArePassed()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));
        var body = new
        {
            model = "fake-llm",
            instructions = "You are Codex.",
            temperature = 0.25,
            reasoning = new { effort = "low" },
            input = new object[]
            {
                new { type = "message", role = "developer", content = new[] { new { type = "input_text", text = "Sandbox: none." } } },
                new { type = "message", role = "user", content = new[] { new { type = "input_text", text = "[fake:request]" } } },
            },
        };

        var response = await PostAsync(http, body);
        var seen = JsonDocument.Parse(response.GetProperty("output").EnumerateArray().Last(o => o.GetProperty("type").GetString() == "message").GetProperty("content")[0].GetProperty("text").GetString()!).RootElement;

        Assert.Equal("You are Codex.\n\nSandbox: none.", seen.GetProperty("system").GetString());
        Assert.Equal(0.25, seen.GetProperty("temperature").GetDouble(), 2);
        Assert.Equal("low", seen.GetProperty("reasoning").GetString());
    }

    [Fact]
    public async Task StoreFalseKeepsNothingAndTheDefaultKeepsTheResponse()
    {
        using var brain = new LlmBrain();
        var key = await brain.KeyAsync("llm");
        using var http = brain.Http(key);

        var kept = await PostAsync(http, new { model = "fake-llm", input = "hi" });
        var dropped = await PostAsync(http, new { model = "fake-llm", store = false, input = "hi" });

        Assert.True(kept.GetProperty("store").GetBoolean());
        Assert.False(dropped.GetProperty("store").GetBoolean());
        Assert.Equal(HttpStatusCode.OK, (await http.GetAsync($"/v1/responses/{kept.GetProperty("id").GetString()}")).StatusCode);
        using var gone = await http.GetAsync($"/v1/responses/{dropped.GetProperty("id").GetString()}");
        Assert.Equal(HttpStatusCode.NotFound, gone.StatusCode);
        Assert.Equal("invalid_request_error", LlmBrain.Parse(await gone.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("type").GetString());

        using var chained = await LlmBrain.PostAsync(http, "/v1/responses", new { model = "fake-llm", previous_response_id = dropped.GetProperty("id").GetString(), input = "again" });
        Assert.Equal(HttpStatusCode.BadRequest, chained.StatusCode);
        Assert.Equal("previous_response_id", LlmBrain.Parse(await chained.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("param").GetString());

        using var deleted = await http.DeleteAsync($"/v1/responses/{kept.GetProperty("id").GetString()}");
        Assert.True(LlmBrain.Parse(await deleted.Content.ReadAsStringAsync()).GetProperty("deleted").GetBoolean());
        Assert.Equal(HttpStatusCode.NotFound, (await http.GetAsync($"/v1/responses/{kept.GetProperty("id").GetString()}")).StatusCode);
    }

    [Fact]
    public async Task AResponseBelongsToItsAccountAndExpires()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        await brain.Factory.CreateAccountAsync(admin, "other");
        using var other = await brain.Factory.LoginAsync("other");
        using var mine = brain.Http(await brain.Factory.CreateKeyAsync(admin, "llm"));
        using var theirs = brain.Http(await brain.Factory.CreateKeyAsync(other, "llm"));

        var id = (await PostAsync(mine, new { model = "fake-llm", input = "hi" })).GetProperty("id").GetString();

        Assert.Equal(HttpStatusCode.NotFound, (await theirs.GetAsync($"/v1/responses/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await theirs.DeleteAsync($"/v1/responses/{id}")).StatusCode);
        using var chained = await LlmBrain.PostAsync(theirs, "/v1/responses", new { model = "fake-llm", previous_response_id = id, input = "again" });
        Assert.Equal(HttpStatusCode.BadRequest, chained.StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await mine.GetAsync($"/v1/responses/{id}")).StatusCode);

        await using (var scope = brain.Factory.Services.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            await db.Set<StoredResponse>().IgnoreQueryFilters().ExecuteUpdateAsync(s => s.SetProperty(r => r.ExpiresAt, DateTimeOffset.UtcNow.AddMinutes(-1)));
        }

        Assert.Equal(HttpStatusCode.NotFound, (await mine.GetAsync($"/v1/responses/{id}")).StatusCode);
    }

    [Fact]
    public async Task TheRetentionSettingZeroStoresNothing()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        using var http = brain.Http(await brain.Factory.CreateKeyAsync(admin, "llm"));
        var put = await admin.PutAsJsonAsync("/api/llm/settings", new { responsesRetentionDays = 0, translationModel = "fake-llm" });
        Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        Assert.Equal(0, LlmBrain.Parse(await put.Content.ReadAsStringAsync()).GetProperty("responsesRetentionDays").GetInt32());

        var id = (await PostAsync(http, new { model = "fake-llm", input = "hi" })).GetProperty("id").GetString();

        Assert.Equal(HttpStatusCode.NotFound, (await http.GetAsync($"/v1/responses/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PutAsJsonAsync("/api/llm/settings", new { responsesRetentionDays = -1 })).StatusCode);
    }

    [Fact]
    public async Task ARunningResponseCanBeCancelledFromAnotherConnection()
    {
        using var brain = new LlmBrain(tokenDelayMs: 300);
        using var http = brain.Http(await brain.KeyAsync("llm"));

        using var response = await LlmBrain.PostAsync(http, "/v1/responses", new { model = "fake-llm", stream = true, input = UserInput("a b c d e f g h i j") }, stream: true);
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync());
        string? id = null;
        while (id is null && await reader.ReadLineAsync() is { } line)
        {
            // The first frame is response.created: it carries the id.
            if (line.StartsWith("data: ", StringComparison.Ordinal))
            {
                id = LlmBrain.Parse(line[6..]).GetProperty("response").GetProperty("id").GetString();
            }
        }

        using var cancelled = await http.PostAsync($"/v1/responses/{id}/cancel", null);
        Assert.Equal(HttpStatusCode.OK, cancelled.StatusCode);
        Assert.Equal("cancelled", LlmBrain.Parse(await cancelled.Content.ReadAsStringAsync()).GetProperty("status").GetString());

        // The stream ends without a closing "completed".
        var rest = await reader.ReadToEndAsync();
        Assert.DoesNotContain("response.completed", rest, StringComparison.Ordinal);
        Assert.True(await brain.WaitUntilLeasesAreFreeAsync());

        Assert.Equal("cancelled", LlmBrain.Parse(await http.GetStringAsync($"/v1/responses/{id}")).GetProperty("status").GetString());
        using var late = await http.PostAsync($"/v1/responses/{id}/cancel", null);
        Assert.Equal(HttpStatusCode.BadRequest, late.StatusCode);
        using var unknown = await http.PostAsync("/v1/responses/resp_nope/cancel", null);
        Assert.Equal(HttpStatusCode.NotFound, unknown.StatusCode);
    }

    [Theory]
    [InlineData("""{"input":"hi"}""", "model")]
    [InlineData("""{"model":"fake-llm"}""", "input")]
    [InlineData("""{"model":"fake-llm","input":{"a":1}}""", "input")]
    [InlineData("""{"model":"fake-llm","input":[{"type":"web_search_call","id":"x"}]}""", "input")]
    [InlineData("""{"model":"fake-llm","input":[{"role":"wizard","content":"hi"}]}""", "input")]
    [InlineData("""{"model":"fake-llm","input":[{"role":"user","content":[{"type":"input_audio"}]}]}""", "input")]
    [InlineData("""{"model":"fake-llm","input":"hi","background":true}""", "background")]
    [InlineData("""{"model":"fake-llm","input":"hi","reasoning":{"effort":"loud"}}""", "reasoning_effort")]
    [InlineData("""{"model":"fake-llm","input":"hi","tool_choice":{"type":"web_search"}}""", "tool_choice")]
    [InlineData("""{"model":"fake-llm","input":"hi","tools":[{"type":"function","description":"no name"}]}""", "tools")]
    public async Task InvalidRequestsAre400NamingTheField(string json, string param)
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        using var response = await http.PostAsync("/v1/responses", new StringContent(json, Encoding.UTF8, "application/json"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal(param, LlmBrain.Parse(await response.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("param").GetString());
    }

    [Fact]
    public async Task ToolsOtherThanFunctionsAreIgnoredAndUnknownModelsAre404()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));
        var tools = new object[] { new { type = "web_search" }, new { type = "local_shell" }, new { type = "custom", name = "apply_patch" } };

        var ok = await PostAsync(http, new { model = "fake-llm", input = "hi", tools });
        Assert.Equal("completed", ok.GetProperty("status").GetString());

        using var missing = await LlmBrain.PostAsync(http, "/v1/responses", new { model = "gpt-5-codex", input = "hi" });
        Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
        Assert.Equal("model_not_found", LlmBrain.Parse(await missing.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("code").GetString());
    }

    [Fact]
    public async Task KeysAreCheckedForTheLlmScopeWithTheOpenAiEnvelope()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        using var allowed = brain.Http(await brain.Factory.CreateKeyAsync(admin, "llm"));
        using var wrongScope = brain.Http(await brain.Factory.CreateKeyAsync(admin, "audio"));
        using var anonymous = brain.Http();
        var body = new { model = "fake-llm", input = "hi" };

        var id = (await PostAsync(allowed, body)).GetProperty("id").GetString();

        using var forbidden = await LlmBrain.PostAsync(wrongScope, "/v1/responses", body);
        Assert.Equal(HttpStatusCode.Forbidden, forbidden.StatusCode);
        Assert.Equal("permission_error", LlmBrain.Parse(await forbidden.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("type").GetString());
        Assert.Equal(HttpStatusCode.Forbidden, (await wrongScope.GetAsync($"/v1/responses/{id}")).StatusCode);
        using var noKey = await LlmBrain.PostAsync(anonymous, "/v1/responses", body);
        Assert.Equal(HttpStatusCode.Unauthorized, noKey.StatusCode);
        Assert.Equal("authentication_error", LlmBrain.Parse(await noKey.Content.ReadAsStringAsync()).GetProperty("error").GetProperty("type").GetString());
    }

    [Fact]
    public async Task LeavingMidStreamFreesTheLease()
    {
        using var brain = new LlmBrain(tokenDelayMs: 300);
        using var http = brain.Http(await brain.KeyAsync("llm"));
        using var cts = new CancellationTokenSource();
        var request = new HttpRequestMessage(HttpMethod.Post, "/v1/responses")
        {
            Content = JsonContent.Create(new { model = "fake-llm", stream = true, input = UserInput("a b c d e f g h i j") }),
        };

        using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cts.Token);
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(cts.Token));
        Assert.StartsWith("event: ", await reader.ReadLineAsync(cts.Token));
        Assert.Contains(brain.Scheduler.Snapshot.Instances, i => i.Leases == 1);

        await cts.CancelAsync();
        reader.Dispose();
        response.Dispose();

        Assert.True(await brain.WaitUntilLeasesAreFreeAsync(), "the lease was not released after the client left");
    }
}
