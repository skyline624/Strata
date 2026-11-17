using System.Text.Json.Nodes;
using Grpc.Core;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Modules.Llm.Http;

/// <summary>The wire formats the public API speaks (LibreTranslate for the translation routes).</summary>
public enum Provider
{
    OpenAi,
    Anthropic,
    LibreTranslate,
}

/// <summary>A failure reported to the caller in the envelope of the provider it called.</summary>
public sealed class LlmApiException(int status, string message, string? code = null, string? param = null) : Exception(message)
{
    public int Status { get; } = status;

    /// <summary>OpenAI <c>error.code</c> (for example <c>model_not_found</c>).</summary>
    public string? Code { get; } = code;

    /// <summary>OpenAI <c>error.param</c>: the request field at fault.</summary>
    public string? Param { get; } = param;

    public static LlmApiException BadRequest(string message, string? param = null) => new(StatusCodes.Status400BadRequest, message, "invalid_request", param);

    public static LlmApiException ModelNotFound(string model) =>
        new(StatusCodes.Status404NotFound, $"The model '{model}' does not exist or is not available.", "model_not_found", "model");

    /// <summary>Turns whatever the scheduler, the engine or the transport threw into what the caller should see.</summary>
    public static LlmApiException From(Exception e) => e switch
    {
        LlmApiException api => api,
        SchedulerRejectedException => new(StatusCodes.Status503ServiceUnavailable, $"The request cannot be served on this host: {e.Message}"),
        EngineStartException => new(StatusCodes.Status503ServiceUnavailable, $"The engine failed to start: {e.Message}"),
        RpcException { StatusCode: StatusCode.Unavailable } => new(StatusCodes.Status503ServiceUnavailable, "The engine is not reachable."),
        RpcException { StatusCode: StatusCode.InvalidArgument } rpc => BadRequest(rpc.Status.Detail),
        RpcException { StatusCode: StatusCode.ResourceExhausted } rpc => new(StatusCodes.Status400BadRequest, rpc.Status.Detail, "context_length_exceeded"),
        RpcException rpc => new(StatusCodes.Status502BadGateway, $"The engine failed: {rpc.Status.Detail}"),
        BadHttpRequestException bad => BadRequest(bad.Message),
        System.Text.Json.JsonException json => BadRequest($"Invalid JSON: {json.Message}"),
        _ => new(StatusCodes.Status500InternalServerError, "Internal error."),
    };
}

/// <summary>Error bodies: <c>{"error":{message,type,param,code}}</c> for OpenAI, <c>{"type":"error","error":{type,message}}</c> for Anthropic, <c>{"error":"message"}</c> for LibreTranslate.</summary>
public static class ProviderErrors
{
    public static JsonObject Body(Provider provider, LlmApiException e) => provider switch
    {
        Provider.LibreTranslate => new JsonObject { ["error"] = e.Message },
        Provider.OpenAi => new JsonObject
        {
            ["error"] = new JsonObject
            {
                ["message"] = e.Message,
                ["type"] = OpenAiType(e.Status),
                ["param"] = e.Param,
                ["code"] = e.Code,
            },
        },
        _ => new JsonObject
        {
            ["type"] = "error",
            ["error"] = new JsonObject { ["type"] = AnthropicType(e.Status), ["message"] = e.Message },
        },
    };

    public static Task WriteAsync(HttpResponse response, Provider provider, LlmApiException e, CancellationToken ct = default)
    {
        response.StatusCode = e.Status;
        return response.WriteAsJsonAsync(Body(provider, e), ct);
    }

    private static string OpenAiType(int status) => status switch
    {
        401 => "authentication_error",
        403 => "permission_error",
        429 => "rate_limit_error",
        >= 500 => "server_error",
        _ => "invalid_request_error",
    };

    private static string AnthropicType(int status) => status switch
    {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 or 529 => "overloaded_error",
        _ => status >= 500 ? "api_error" : "invalid_request_error",
    };
}
