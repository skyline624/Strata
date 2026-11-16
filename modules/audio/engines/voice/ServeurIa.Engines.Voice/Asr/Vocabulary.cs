namespace ServeurIa.Engines.Voice.Asr;

/// <summary>Parakeet vocabulary (<c>vocab.txt</c>, one "token id" per line). SentencePiece: a leading U+2581 starts a word.</summary>
public sealed class Vocabulary
{
    public const char WordMarker = '▁';

    private readonly string[] _tokens;

    public Vocabulary(IEnumerable<string> lines)
    {
        // "<token> <id>" per line, ordered by id: keep what precedes the last space.
        _tokens = [.. lines
            .Select(l => l.TrimEnd('\r', '\n'))
            .Where(l => l.Length > 0)
            .Select(static l => l.LastIndexOf(' ') is > 0 and var i ? l[..i] : l)];
        if (_tokens.Length == 0)
        {
            throw new InvalidDataException("vocab.txt is empty");
        }

        Blank = IndexOf("<blk>", "<blank>") ?? _tokens.Length - 1;
        Bos = IndexOf("<s>", "<bos>", "<sos>") ?? 0;
        Eos = IndexOf("</s>", "<eos>") ?? _tokens.Length - 2;
    }

    public int Size => _tokens.Length;

    public int Blank { get; }

    public int Bos { get; }

    public int Eos { get; }

    public bool IsSpecial(int id) => id < 0 || id >= _tokens.Length || id == Blank || id == Bos || id == Eos;

    /// <summary>Raw piece, including the word marker.</summary>
    public string Piece(int id) => _tokens[id];

    public static Vocabulary Load(string path) => new(File.ReadLines(path));

    private int? IndexOf(params string[] names)
    {
        for (var i = 0; i < _tokens.Length; i++)
        {
            if (names.Contains(_tokens[i], StringComparer.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return null;
    }
}
