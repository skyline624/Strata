namespace ServeurIa.Core.Configuration;

public sealed class BrainOptions
{
    public string DataDir { get; set; } = "./data";

    public string ModelsDir { get; set; } = "";

    public string EnginesDir { get; set; } = "";

    public string SocketDir { get; set; } = "";
}
