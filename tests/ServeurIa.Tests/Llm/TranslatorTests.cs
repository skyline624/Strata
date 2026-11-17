using System.Net;
using System.Text.Json;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Web;
using ServeurIa.Modules.Llm.Anthropic;
using ServeurIa.Modules.Llm.Http;
using ServeurIa.Modules.Llm.OpenAi;

namespace ServeurIa.Tests.Llm;

/// <summary>
/// An <see cref="IWebFetcher"/> that answers from a function and applies the same checks as the real one (status, type, size), so the
/// callers' mapping of failures can be tested without a network. The real fetcher is tested in <c>SafeFetcherTests</c>.
/// </summary>
internal sealed class StubFetcher(Func<HttpRequestMessage, HttpResponseMessage> respond) : IWebFetcher
{
    public async Task<FetchedPage> FetchAsync(Uri uri, FetchOptions? options = null, CancellationToken ct = default)
    {
        options ??= new FetchOptions();
        using var response = respond(new HttpRequestMessage(HttpMethod.Get, uri));
        var status = (int)response.StatusCode;
        if (status is < 200 or >= 300)
        {
            throw new WebFetchException(WebFetchFailure.HttpStatus, $"HTTP {status}", status);
        }

        var type = response.Content.Headers.ContentType?.MediaType ?? "";
        if (!options.ContentTypes.Any(t => t.EndsWith("/*", StringComparison.Ordinal) ? type.StartsWith(t[..^1], StringComparison.Ordinal) : type == t))
        {
            throw new WebFetchException(WebFetchFailure.ContentType, type);
        }

        if (response.Content.Headers.ContentLength > options.MaxBytes)
        {
            throw new WebFetchException(WebFetchFailure.TooLarge, "too large");
        }

        using var buffer = new MemoryStream();
        await using var body = await response.Content.ReadAsStreamAsync(ct);
        var chunk = new byte[81920];
        int read;
        while ((read = await body.ReadAsync(chunk, ct)) > 0)
        {
            buffer.Write(chunk, 0, read);
            if (buffer.Length > options.MaxBytes)
            {
                throw new WebFetchException(WebFetchFailure.TooLarge, "too large");
            }
        }

        return new FetchedPage(uri, status, type, null, buffer.ToArray());
    }
}

/// <summary>The request mapping alone: what the engine receives for what a client sent.</summary>
public class TranslatorTests
{
    private static readonly byte[] PngBytes = Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==");

    private static readonly JsonSerializerOptions Snake = new(JsonSerializerDefaults.Web) { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    private static ImageLoader Images(Func<HttpRequestMessage, HttpResponseMessage>? respond = null) =>
        new(new StubFetcher(respond ?? (_ => new HttpResponseMessage(HttpStatusCode.NotFound))));

    private static HttpResponseMessage Png(byte[]? bytes = null, string type = "image/png") =>
        new(HttpStatusCode.OK) { Content = new ByteArrayContent(bytes ?? PngBytes) { Headers = { ContentType = new(type) } } };

    private static Task<GenerateRequest> OpenAi(string json, ImageLoader? images = null) =>
        new OpenAiTranslator(images ?? Images()).ToGenerateAsync(JsonSerializer.Deserialize<ChatRequest>(json, Snake)!, CancellationToken.None);

    private static Task<GenerateRequest> Anthropic(string json, bool requireMaxTokens = true) =>
        new AnthropicTranslator(Images()).ToGenerateAsync(JsonSerializer.Deserialize<MessagesRequest>(json, Snake)!, requireMaxTokens, CancellationToken.None);

    [Fact]
    public async Task OpenAiRequestMapsRolesPartsToolsAndSampling()
    {
        var png64 = Convert.ToBase64String(PngBytes);
        var request = await OpenAi("""
            {"model":"m","temperature":0.5,"top_p":0.9,"top_k":40,"seed":7,"presence_penalty":0.1,"frequency_penalty":0.2,
             "max_tokens":10,"max_completion_tokens":20,"stop":"END","reasoning_effort":"minimal",
             "tool_choice":{"type":"function","function":{"name":"lookup"}},
             "tools":[{"type":"function","function":{"name":"lookup","description":"find","parameters":{"type":"object"}}}],
             "messages":[
               {"role":"developer","content":"be brief"},
               {"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,PNG64"}}]},
               {"role":"assistant","content":null,"reasoning_content":"hmm","tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"q\":1}"}}]},
               {"role":"tool","tool_call_id":"c1","content":"found"}]}
            """.Replace("PNG64", png64));

        Assert.Equal(20u, request.MaxTokens);
        Assert.Equal("low", request.ReasoningEffort);
        Assert.Equal("lookup", request.ToolChoice);
        Assert.Equal(["END"], request.Stop);
        Assert.Equal(0.5f, request.Sampling.Temperature);
        Assert.Equal(40, request.Sampling.TopK);
        Assert.Equal(7ul, request.Sampling.Seed);
        var tool = Assert.Single(request.Tools);
        Assert.Equal("""{"type":"object"}""", tool.ParametersJson);
        Assert.Equal([Role.System, Role.User, Role.Assistant, Role.Tool], request.Messages.Select(m => m.Role));
        Assert.Equal("look", request.Messages[1].Content[0].Text);
        Assert.Equal(PngBytes, request.Messages[1].Content[1].Image.Data.ToByteArray());
        Assert.Equal("image/png", request.Messages[1].Content[1].Image.MimeType);
        Assert.Equal("hmm", request.Messages[2].Reasoning);
        var call = Assert.Single(request.Messages[2].ToolCalls);
        Assert.Equal(("c1", "lookup", """{"q":1}"""), (call.Id, call.Name, call.ArgumentsJson));
        Assert.Equal("c1", request.Messages[3].ToolCallId);
    }

    [Fact]
    public async Task HttpImagesAreFetchedServerSide()
    {
        var seen = new List<Uri>();
        var images = Images(r =>
        {
            seen.Add(r.RequestUri!);
            return Png();
        });

        var request = await OpenAi("""{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.test/cat.png"}}]}]}""", images);

        Assert.Equal(new Uri("https://example.test/cat.png"), Assert.Single(seen));
        Assert.Equal(PngBytes, request.Messages[0].Content[0].Image.Data.ToByteArray());
    }

    [Theory]
    [InlineData("data:image/png,notbase64", "base64")]
    [InlineData("data:text/plain;base64,aGk=", "Unsupported image type")]
    [InlineData("ftp://example.test/a.png", "http(s)")]
    [InlineData("data:image/png;base64,@@@@", "valid base64")]
    public async Task BadImageUrlsAre400(string url, string expected)
    {
        var e = await Assert.ThrowsAsync<LlmApiException>(() => Images().LoadAsync(url, CancellationToken.None));

        Assert.Equal(400, e.Status);
        Assert.Contains(expected, e.Message);
    }

    [Fact]
    public async Task RemoteImagesAreCheckedForTypeSizeAndStatus()
    {
        var notImage = await Assert.ThrowsAsync<LlmApiException>(() => Images(_ => Png(type: "text/html")).LoadAsync("https://example.test/a", CancellationToken.None));
        Assert.Contains("Unsupported image type", notImage.Message);

        var missing = await Assert.ThrowsAsync<LlmApiException>(() => Images().LoadAsync("https://example.test/a", CancellationToken.None));
        Assert.Contains("HTTP 404", missing.Message);

        var huge = await Assert.ThrowsAsync<LlmApiException>(() => Images(_ => Png(new byte[ImageLoader.MaxBytes + 1])).LoadAsync("https://example.test/a", CancellationToken.None));
        Assert.Contains("20 MB", huge.Message);

        // Without a Content-Length the body is cut off as soon as it passes the limit.
        var streamed = new HttpResponseMessage(HttpStatusCode.OK) { Content = new StreamContent(new EndlessStream()) { Headers = { ContentType = new("image/png") } } };
        var endless = await Assert.ThrowsAsync<LlmApiException>(() => Images(_ => streamed).LoadAsync("https://example.test/a", CancellationToken.None));
        Assert.Contains("20 MB", endless.Message);
    }

    [Fact]
    public async Task AnImageOverTheLimitInBase64IsRefusedBeforeDecoding()
    {
        var tooBig = Convert.ToBase64String(new byte[ImageLoader.MaxBytes + 4096]);

        var e = await Assert.ThrowsAsync<LlmApiException>(() => Images().LoadAsync($"data:image/png;base64,{tooBig}", CancellationToken.None));

        Assert.Contains("20 MB", e.Message);
    }

    [Theory]
    [InlineData("""{"model":"m","messages":[{"role":"user","content":"x"}],"tool_choice":"sometimes"}""", "tool_choice")]
    [InlineData("""{"model":"m","messages":[{"role":"user","content":"x"}],"stop":[1]}""", "stop")]
    [InlineData("""{"model":"m","messages":[{"role":"user","content":"x"}],"max_tokens":0}""", "max_tokens")]
    [InlineData("""{"model":"m","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{}}]}""", "tools")]
    public async Task InvalidOpenAiFieldsNameThemselves(string json, string param)
    {
        var e = await Assert.ThrowsAsync<LlmApiException>(() => OpenAi(json));

        Assert.Equal(param, e.Param);
    }

    [Fact]
    public async Task AnthropicRequestMapsSystemBlocksToolsAndThinking()
    {
        var request = await Anthropic("""
            {"model":"m","max_tokens":100,"stop_sequences":["STOP"],"top_k":5,
             "system":[{"type":"text","text":"rule one"},{"type":"text","text":"rule two"}],
             "thinking":{"type":"enabled","budget_tokens":20000},
             "tool_choice":{"type":"any"},
             "tools":[{"name":"lookup","description":"find","input_schema":{"type":"object"}},{"type":"web_search_20250305","name":"web_search"}],
             "messages":[
               {"role":"user","content":"find it"},
               {"role":"assistant","content":[{"type":"thinking","thinking":"ponder","signature":"x"},{"type":"text","text":"ok"},{"type":"tool_use","id":"t1","name":"lookup","input":{"q":1}}]},
               {"role":"user","content":[{"type":"text","text":"and then"},{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"found"}]}]}]}
            """);

        Assert.Equal(100u, request.MaxTokens);
        Assert.Equal("high", request.ReasoningEffort);
        Assert.Equal("required", request.ToolChoice);
        Assert.Equal(["STOP"], request.Stop);
        Assert.Equal(5, request.Sampling.TopK);
        Assert.Equal("lookup", Assert.Single(request.Tools).Name); // provider-run tools have no schema and are skipped
        Assert.Equal([Role.System, Role.User, Role.Assistant, Role.Tool, Role.User], request.Messages.Select(m => m.Role));
        Assert.Equal("rule one\n\nrule two", request.Messages[0].Content[0].Text);
        Assert.Equal("ponder", request.Messages[2].Reasoning);
        Assert.Equal("ok", request.Messages[2].Content[0].Text);
        var call = Assert.Single(request.Messages[2].ToolCalls);
        Assert.Equal(("t1", "lookup", """{"q":1}"""), (call.Id, call.Name, call.ArgumentsJson));
        // The tool result is its own message, placed before the rest of the user turn.
        Assert.Equal(("t1", "found"), (request.Messages[3].ToolCallId, request.Messages[3].Content[0].Text));
        Assert.Equal("and then", request.Messages[4].Content[0].Text);
    }

    [Theory]
    [InlineData("""{"model":"m","messages":[{"role":"user","content":"x"}]}""", "max_tokens")]
    [InlineData("""{"model":"m","max_tokens":5,"messages":[]}""", "messages")]
    [InlineData("""{"model":"m","max_tokens":5,"messages":[{"role":"user","content":[{"type":"video"}]}]}""", "unsupported content block")]
    [InlineData("""{"model":"m","max_tokens":5,"messages":[{"role":"user","content":[{"type":"text"}]}]}""", "malformed")]
    [InlineData("""{"model":"m","max_tokens":5,"tool_choice":{"type":"tool"},"messages":[{"role":"user","content":"x"}]}""", "tool_choice")]
    public async Task InvalidAnthropicRequestsAre400(string json, string expected)
    {
        var e = await Assert.ThrowsAsync<LlmApiException>(() => Anthropic(json));

        Assert.Equal(400, e.Status);
        Assert.Contains(expected, e.Message);
    }

    [Fact]
    public async Task AnthropicLeadingSystemMessagesJoinTheSystemPrompt()
    {
        var request = await Anthropic("""
            {"model":"m","max_tokens":5,"system":"top",
             "messages":[{"role":"system","content":"first"},{"role":"system","content":[{"type":"text","text":"second"}]},{"role":"user","content":"hi"}]}
            """);

        Assert.Equal([Role.System, Role.User], request.Messages.Select(m => m.Role));
        Assert.Equal("top\n\nfirst\n\nsecond", request.Messages[0].Content[0].Text);
    }

    [Fact]
    public async Task AnthropicLaterSystemMessageBecomesUserReminder()
    {
        var request = await Anthropic("""
            {"model":"m","max_tokens":5,
             "messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"},{"role":"system","content":"note"},{"role":"user","content":"more"}]}
            """);

        Assert.Equal([Role.User, Role.Assistant, Role.User, Role.User], request.Messages.Select(m => m.Role));
        Assert.Equal("<system-reminder>\nnote\n</system-reminder>", request.Messages[2].Content[0].Text);
    }

    [Fact]
    public async Task AnthropicUnknownRoleIsStill400()
    {
        var e = await Assert.ThrowsAsync<LlmApiException>(() => Anthropic("""{"model":"m","max_tokens":5,"messages":[{"role":"tool","content":"x"}]}"""));

        Assert.Equal(400, e.Status);
        Assert.Contains("role", e.Message);
    }

    [Theory]
    [InlineData("""{"output_config":{"effort":"low"}}""", "low")]
    [InlineData("""{"output_config":{"effort":"medium"}}""", "medium")]
    [InlineData("""{"output_config":{"effort":"high"}}""", "high")]
    [InlineData("""{"output_config":{"effort":"xhigh"}}""", "high")]
    [InlineData("""{"output_config":{"effort":"max"}}""", "high")]
    [InlineData("""{"output_config":{"effort":"low"},"thinking":{"type":"enabled","budget_tokens":20000}}""", "low")]
    [InlineData("""{"output_config":{},"thinking":{"type":"enabled","budget_tokens":1024}}""", "low")]
    [InlineData("""{"thinking":{"type":"enabled","budget_tokens":4000}}""", "medium")]
    [InlineData("""{"thinking":{"type":"adaptive"}}""", "medium")]
    [InlineData("""{"thinking":{"type":"disabled"}}""", "")]
    [InlineData("""{"stream":false}""", "")]
    public async Task AnthropicEffortMapping(string extra, string expected)
    {
        var request = await Anthropic("""{"model":"m","max_tokens":5,"messages":[{"role":"user","content":"x"}],""" + extra.TrimStart('{'));

        Assert.Equal(expected, request.ReasoningEffort);
    }

    [Fact]
    public async Task AnthropicUnknownFieldsAreIgnored()
    {
        var request = await Anthropic("""
            {"model":"m","max_tokens":5,"metadata":{"user_id":"u"},"context_management":{"edits":[]},"container":"c",
             "output_config":{"effort":"low","format":{"type":"json_schema"},"other":1},
             "messages":[{"role":"user","content":"x"}]}
            """);

        Assert.Equal("low", request.ReasoningEffort);
    }

    [Fact]
    public async Task TokenCountingDoesNotNeedMaxTokens()
    {
        var request = await Anthropic("""{"model":"m","messages":[{"role":"user","content":"x"}]}""", requireMaxTokens: false);

        Assert.Equal(0u, request.MaxTokens);
    }

    [Fact]
    public async Task AnthropicImagesComeFromBase64OrUrl()
    {
        var b64 = Convert.ToBase64String(PngBytes);
        var request = await Anthropic("""
            {"model":"m","max_tokens":5,"messages":[{"role":"user","content":[
              {"type":"image","source":{"type":"base64","media_type":"image/png","data":"PNG64"}}]}]}
            """.Replace("PNG64", b64));

        Assert.Equal(PngBytes, request.Messages[0].Content[0].Image.Data.ToByteArray());
    }

    private sealed class EndlessStream : Stream
    {
        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => throw new NotSupportedException();

        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }

        public override void Flush()
        {
        }

        public override int Read(byte[] buffer, int offset, int count) => count;

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default) => ValueTask.FromResult(buffer.Length);

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}
