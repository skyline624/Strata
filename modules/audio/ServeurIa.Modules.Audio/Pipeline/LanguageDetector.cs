namespace ServeurIa.Modules.Audio.Pipeline;

/// <summary>
/// Language of a transcript from its most common words. The voice engine does not report the language it heard
/// (its <c>Transcript.language</c> only echoes the request), so the Brain guesses it. Covers the languages people speak most here.
/// </summary>
public static class LanguageDetector
{
    private static readonly Dictionary<string, HashSet<string>> Stopwords = new()
    {
        ["en"] = Words("the and of to a in is it you that he was for on are with as i his they be at one have this from or had by not but what all were we when there can an your which their said if do will each about how up out them then she many some so these would other into has her two like him see time could no make than first been its who now people my made over did down only way find use may water long little very after words called just where most know"),
        ["fr"] = Words("le la les de des du un une et est en que qui dans pour pas sur au aux avec ce cette ces il elle ils elles nous vous je tu on ne se son sa ses leur leurs mais ou donc or ni car plus par comme tout tous très aussi bien être avoir fait faire dit oui non alors si y a ça c'est qu'il j'ai"),
        ["es"] = Words("el la los las de del un una y es en que por con para no se su sus al lo como más pero sus le ya o este sí porque esta entre cuando muy sin sobre también me hasta hay donde quien desde todo nos durante todos uno les ni contra otros ese eso ante ellos e esto mí antes algunos qué unos yo otro otras otra él tanto esa estos mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros"),
        ["de"] = Words("der die das und ist in den von zu mit sich des auf für nicht ein eine als auch es an werden aus er hat dass sie nach wird bei einer um am sind noch wie einem über einen so zum war haben nur oder aber vor zur bis mehr durch man sein wurde sei ich du wir ihr das dem im"),
        ["it"] = Words("il lo la i gli le di a da in con su per tra fra un uno una e è non che si come più ma anche se ho hai ha abbiamo hanno sono sei siamo siete questo questa quello quella mi ti ci vi del della dei delle al alla ai alle nel nella sul dal"),
        ["pt"] = Words("o a os as de do da dos das um uma e é em que não se por para com na no nas nos como mais mas foi ao ele ela eles elas eu tu nós você já também só pelo pela até isso esse essa este esta seu sua quando muito há nos são tem"),
        ["nl"] = Words("de het een en van ik te dat die in is niet zijn op aan met als voor had er maar om hem dan zou of wat mijn men dit zo door over ze zich bij ook tot je mij uit der daar haar naar heb hoe heeft hebben deze u want nog zal me zij nu ge geen omdat iets worden toch al waren veel meer doen toen moet ben zonder kan hun dus alles onder ja eens hier wie werd altijd doch wordt wezen kunnen ons zelf tegen na reeds wil kon niets uw iemand geweest andere"),
    };

    /// <summary>The ISO 639-1 code, or null when the text is too short or no language clearly wins.</summary>
    public static string? Detect(string text)
    {
        var tokens = text.ToLowerInvariant()
            .Split([' ', '\n', '\t', ',', '.', ';', ':', '!', '?', '"', '(', ')', '…'], StringSplitOptions.RemoveEmptyEntries);
        if (tokens.Length < 8)
        {
            return null;
        }

        var scores = Stopwords
            .Select(l => (Language: l.Key, Score: tokens.Count(t => l.Value.Contains(t.Trim('\'', '’', '-')))))
            .OrderByDescending(x => x.Score)
            .ToList();
        // The winner must cover a fair share of the words and clearly beat the runner-up (the languages share words: "a", "e", "no").
        return scores[0].Score >= tokens.Length * 0.15 && scores[0].Score > scores[1].Score * 1.25 ? scores[0].Language : null;
    }

    private static HashSet<string> Words(string list) => [.. list.Split(' ', StringSplitOptions.RemoveEmptyEntries)];
}
