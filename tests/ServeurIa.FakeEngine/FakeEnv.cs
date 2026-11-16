namespace ServeurIa.FakeEngine;

internal static class FakeEnv
{
    public static int Int(string name, int fallback) =>
        int.TryParse(Environment.GetEnvironmentVariable(name), out var value) ? value : fallback;
}
