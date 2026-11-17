using System.Text.RegularExpressions;

namespace ServeurIa.Modules.Llm.LibreTranslate;

/// <summary>The languages of the LibreTranslate list, what clients may call them, and a cheap "is it already in that language".</summary>
public static partial class LibreLanguages
{
    /// <summary>LibreTranslate code to English name (the name goes into the prompt and into <c>GET /languages</c>).</summary>
    public static readonly IReadOnlyDictionary<string, string> Names = new Dictionary<string, string>
    {
        ["ar"] = "Arabic",
        ["az"] = "Azerbaijani",
        ["bg"] = "Bulgarian",
        ["bn"] = "Bengali",
        ["ca"] = "Catalan",
        ["cs"] = "Czech",
        ["da"] = "Danish",
        ["de"] = "German",
        ["el"] = "Greek",
        ["en"] = "English",
        ["eo"] = "Esperanto",
        ["es"] = "Spanish",
        ["et"] = "Estonian",
        ["eu"] = "Basque",
        ["fa"] = "Persian",
        ["fi"] = "Finnish",
        ["fr"] = "French",
        ["ga"] = "Irish",
        ["gl"] = "Galician",
        ["he"] = "Hebrew",
        ["hi"] = "Hindi",
        ["hu"] = "Hungarian",
        ["id"] = "Indonesian",
        ["it"] = "Italian",
        ["ja"] = "Japanese",
        ["ko"] = "Korean",
        ["ky"] = "Kyrgyz",
        ["lt"] = "Lithuanian",
        ["lv"] = "Latvian",
        ["ms"] = "Malay",
        ["nb"] = "Norwegian",
        ["nl"] = "Dutch",
        ["pl"] = "Polish",
        ["pt"] = "Portuguese",
        ["pt-BR"] = "Brazilian Portuguese",
        ["ro"] = "Romanian",
        ["ru"] = "Russian",
        ["sk"] = "Slovak",
        ["sl"] = "Slovenian",
        ["sq"] = "Albanian",
        ["sr"] = "Serbian",
        ["sv"] = "Swedish",
        ["th"] = "Thai",
        ["tl"] = "Tagalog",
        ["tr"] = "Turkish",
        ["uk"] = "Ukrainian",
        ["ur"] = "Urdu",
        ["vi"] = "Vietnamese",
        ["zh"] = "Chinese (Simplified)",
        ["zt"] = "Chinese (Traditional)",
    };

    // Other spellings of the same code (SillyTavern sends zh-CN, zh-TW, pt-BR...), lower case.
    private static readonly Dictionary<string, string> Synonyms = new()
    {
        ["zh-cn"] = "zh",
        ["zh-hans"] = "zh",
        ["zh-sg"] = "zh",
        ["zh-tw"] = "zt",
        ["zh-hk"] = "zt",
        ["zh-hant"] = "zt",
        ["pt-br"] = "pt-BR",
        ["pt-pt"] = "pt",
        ["no"] = "nb",
        ["nn"] = "nb",
        ["iw"] = "he",
        ["in"] = "id",
        ["fil"] = "tl",
    };

    private static readonly Dictionary<string, string> Lower = Names.Keys.ToDictionary(k => k.ToLowerInvariant());

    /// <summary>The table's code for what a client sends (case, <c>_</c> or <c>-</c>, regional suffix), or null.</summary>
    public static string? Resolve(string value)
    {
        var code = value.Trim().ToLowerInvariant().Replace('_', '-');
        return Synonyms.TryGetValue(code, out var synonym) ? synonym
            : Lower.TryGetValue(code, out var exact) ? exact
            : Lower.GetValueOrDefault(code.Split('-')[0]);
    }

    /// <summary>The code without its variant (zt to zh, pt-BR to pt), as <see cref="Detect"/> returns it.</summary>
    public static string Base(string code) => code == "zt" ? "zh" : code.Split('-')[0];

    // Common words of the languages people chat in. Crude detection, enough to skip a model call on a text that is already
    // in the target language and to check the answer is not still in the source language.
    private static readonly Dictionary<string, HashSet<string>> CommonWords = new()
    {
        ["fr"] = Words("le la les un une des du de et est que qui pas ne je tu il elle nous vous ils elles mon ma mes ton ta tes son sa ses avec pour dans sur au aux ce cette mais ou donc car tout plus tres bien suis es sont etait"),
        ["en"] = Words("the a an and is are was were that which who not no i you he she we they my your his her their with for in on at to of this these but or so all very it be have has had do does did"),
        ["es"] = Words("el la los las un una y es que de del en por para con no se lo le su sus pero muy esta este yo tu"),
        ["de"] = Words("der die das ein eine und ist sind war nicht ich du er sie wir ihr mit fur auf zu von den dem des aber"),
        ["it"] = Words("il lo la gli le un una e di che non per con su sono era ma anche questo questa io tu lui lei"),
        ["pt"] = Words("o a os as um uma e de que nao para com em no na por mas muito eu voce ele ela seu sua sao era"),
    };

    /// <summary>The probable language of <paramref name="text"/> among fr, en, es, de, it, pt; null when unsure (short or mixed text).</summary>
    public static string? Detect(string text)
    {
        var folded = Fold(text.ToLowerInvariant());
        var words = WordPattern().Matches(folded).Select(m => m.Value.Trim('\'')).ToList();
        var scores = CommonWords
            .Select(kv => (Score: words.Count(kv.Value.Contains), Code: kv.Key))
            .OrderByDescending(s => s.Score)
            .ThenByDescending(s => s.Code, StringComparer.Ordinal)
            .ToList();
        return scores[0].Score >= 3 && scores[0].Score >= 1.5 * scores[1].Score + 1 ? scores[0].Code : null;
    }

    private static HashSet<string> Words(string words) => [.. words.Split(' ')];

    private static string Fold(string text) =>
        string.Create(text.Length, text, (span, source) =>
        {
            const string From = "àâäéèêëîïôöùûüçñ";
            const string To = "aaaeeeeiioouuucn";
            for (var i = 0; i < source.Length; i++)
            {
                var at = From.IndexOf(source[i], StringComparison.Ordinal);
                span[i] = at >= 0 ? To[at] : source[i];
            }
        });

    [GeneratedRegex("[a-zÀ-ſ']+")]
    private static partial Regex WordPattern();
}
