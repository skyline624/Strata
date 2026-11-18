using System.Net;
using System.Text.Json;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Modules.Llm.Http;
using ServeurIa.Modules.Llm.Responses;

namespace ServeurIa.Tests.Llm;

/// <summary>The Responses request mapping alone: what the engine receives for what Codex (or another client) sent.</summary>
public class ResponsesTranslatorTests
{
    private static readonly byte[] PngBytes = Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==");

    private static readonly JsonSerializerOptions Snake = new(JsonSerializerDefaults.Web) { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    private static async Task<GenerateRequest> MapAsync(string json, params string[] history)
    {
        var images = new ImageLoader(new StubClients(new StubHandler(_ => new HttpResponseMessage(HttpStatusCode.NotFound))));
        var (request, _) = await new ResponsesTranslator(images).ToGenerateAsync(
            JsonSerializer.Deserialize<ResponsesRequest>(json, Snake)!,
            [.. history.Select(h => JsonDocument.Parse(h).RootElement.Clone())],
            CancellationToken.None);
        return request;
    }

    [Fact]
    public async Task ACodexTurnMapsToSystemUserAssistantToolCallAndToolResult()
    {
        var request = await MapAsync("""
            {"model":"m","instructions":"You are Codex.","max_output_tokens":99,"temperature":0.3,"tool_choice":"auto","parallel_tool_calls":false,"store":false,
             "reasoning":{"effort":"medium","summary":"auto"},
             "tools":[{"type":"function","name":"shell","description":"run","strict":false,"parameters":{"type":"object","properties":{"command":{"type":"array"}}}},
                      {"type":"web_search"},{"type":"custom","name":"apply_patch"}],
             "input":[
               {"type":"message","role":"developer","content":[{"type":"input_text","text":"permissions"}]},
               {"type":"message","role":"user","content":[{"type":"input_text","text":"env"},{"type":"input_text","text":"fix it"}]},
               {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"let me look"}]},
               {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Looking."}]},
               {"type":"function_call","id":"fc_1","call_id":"call_1","name":"shell","arguments":"{\"command\":[\"ls\"]}"},
               {"type":"function_call_output","call_id":"call_1","output":"a.txt"},
               {"type":"message","role":"system","content":"remember"},
               {"type":"message","role":"user","content":"thanks"}]}
            """);

        Assert.Equal(99u, request.MaxTokens);
        Assert.Equal("medium", request.ReasoningEffort);
        Assert.Equal("auto", request.ToolChoice);
        Assert.Equal(0.3f, request.Sampling.Temperature);
        var tool = Assert.Single(request.Tools); // web_search and the freeform tool are not ours to run
        Assert.Equal("shell", tool.Name);
        Assert.Contains("command", tool.ParametersJson, StringComparison.Ordinal);

        Assert.Equal([Role.System, Role.User, Role.Assistant, Role.Tool, Role.User, Role.User], request.Messages.Select(m => m.Role));
        Assert.Equal("You are Codex.\n\npermissions", request.Messages[0].Content[0].Text);
        Assert.Equal(["env", "fix it"], request.Messages[1].Content.Select(c => c.Text));

        // The reasoning item goes to the assistant message after it, and the function call joins that message.
        var assistant = request.Messages[2];
        Assert.Equal("let me look", assistant.Reasoning);
        Assert.Equal("Looking.", assistant.Content[0].Text);
        var call = Assert.Single(assistant.ToolCalls);
        Assert.Equal(("call_1", "shell", """{"command":["ls"]}"""), (call.Id, call.Name, call.ArgumentsJson));
        Assert.Equal("call_1", request.Messages[3].ToolCallId);
        Assert.Equal("a.txt", request.Messages[3].Content[0].Text);

        // A system message in the middle becomes a reminder of the user, so the prompt prefix stays the same.
        Assert.Equal("<system-reminder>\nremember\n</system-reminder>", request.Messages[4].Content[0].Text);
    }

    [Fact]
    public async Task ParallelFunctionCallsShareOneAssistantMessage()
    {
        var request = await MapAsync("""
            {"model":"m","input":[
              {"role":"user","content":"go"},
              {"type":"function_call","call_id":"c1","name":"a","arguments":""},
              {"type":"function_call","call_id":"c2","name":"b","arguments":"{}"},
              {"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"one"}]},
              {"type":"function_call_output","call_id":"c2","output":"two"}]}
            """);

        Assert.Equal([Role.User, Role.Assistant, Role.Tool, Role.Tool], request.Messages.Select(m => m.Role));
        Assert.Equal(["c1", "c2"], request.Messages[1].ToolCalls.Select(c => c.Id));
        Assert.Equal("{}", request.Messages[1].ToolCalls[0].ArgumentsJson);
        Assert.Equal("one", request.Messages[2].Content[0].Text);
    }

    [Fact]
    public async Task HistoryComesBeforeTheInputAndAStringInputIsAUserMessage()
    {
        var request = await MapAsync(
            """{"model":"m","instructions":"i","input":"second"}""",
            """{"type":"message","role":"user","content":[{"type":"input_text","text":"first"}]}""",
            """{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}""");

        Assert.Equal(["i", "first", "answer", "second"], request.Messages.Select(m => m.Content[0].Text));
        Assert.Equal([Role.System, Role.User, Role.Assistant, Role.User], request.Messages.Select(m => m.Role));
    }

    [Fact]
    public async Task ImagesAsDataUrisAreLoaded()
    {
        var request = await MapAsync("""
            {"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"see"},{"type":"input_image","image_url":"data:image/png;base64,PNG64"}]}]}
            """.Replace("PNG64", Convert.ToBase64String(PngBytes)));

        var image = request.Messages[0].Content[1].Image;
        Assert.Equal("image/png", image.MimeType);
        Assert.Equal(PngBytes, image.Data.ToByteArray());
    }

    [Theory]
    [InlineData("""{"model":"m","input":[{"role":"user","content":[{"type":"input_image"}]}]}""", "input")]
    [InlineData("""{"model":"m","input":[{"type":"function_call","call_id":5}]}""", "input")]
    [InlineData("""{"model":"m","input":[42]}""", "input")]
    [InlineData("""{"model":"m","input":[{"type":"message","role":"user","content":7}]}""", "input")]
    public async Task MalformedItemsAre400(string json, string param)
    {
        var e = await Assert.ThrowsAsync<LlmApiException>(() => MapAsync(json));

        Assert.Equal((400, param), (e.Status, e.Param));
    }

    [Fact]
    public async Task ChoosingAFunctionByNameWorksInBothShapes()
    {
        Assert.Equal("shell", (await MapAsync("""{"model":"m","input":"x","tool_choice":{"type":"function","name":"shell"}}""")).ToolChoice);
        Assert.Equal("shell", (await MapAsync("""{"model":"m","input":"x","tool_choice":{"type":"function","function":{"name":"shell"}}}""")).ToolChoice);
        Assert.Equal("required", (await MapAsync("""{"model":"m","input":"x","tool_choice":"required"}""")).ToolChoice);
    }
}
