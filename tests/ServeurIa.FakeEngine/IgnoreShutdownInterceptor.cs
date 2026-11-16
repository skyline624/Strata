using Grpc.Core;
using Grpc.Core.Interceptors;
using ServeurIa.Contracts.Engine.V1;

namespace ServeurIa.FakeEngine;

/// <summary>Answers Shutdown without stopping, like an engine stuck in a native call (tests the forced stop).</summary>
internal sealed class IgnoreShutdownInterceptor : Interceptor
{
    public override Task<TResponse> UnaryServerHandler<TRequest, TResponse>(
        TRequest request,
        ServerCallContext context,
        UnaryServerMethod<TRequest, TResponse> continuation) =>
        request is ShutdownRequest
            ? Task.FromResult((TResponse)(object)new ShutdownReply())
            : continuation(request, context);
}
