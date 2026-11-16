namespace ServeurIa.Modules.Audio.Pipeline;

/// <summary>
/// Summary prompt templates (port of the former <c>summary/prompts.py</c>), in French and English.
/// The wording decides the quality of a summary more than the model does, so it lives here, versioned and tested.
/// </summary>
public static class SummaryPrompts
{
    public const string Structured = "structured";
    public const string Narrative = "narrative";

    public static readonly IReadOnlyList<string> Styles = [Structured, Narrative];

    public static readonly IReadOnlyList<string> Languages = ["fr", "en"];

    private const string CommonFr = """
        Tu rédiges à partir de la transcription automatique d'une conversation.

        Contraintes que tu dois respecter :
        - N'invente rien. Si une information est absente ou inaudible, ne la déduis pas.
        - La transcription comporte des erreurs de reconnaissance : un mot qui n'a pas
          de sens dans le contexte est probablement mal transcrit. Ne le cite pas
          comme s'il était sûr.
        - Conserve les noms de locuteurs fournis dans la transcription. Les locuteurs
          non reconnus restent anonymes (SPEAKER_00, SPEAKER_01…). N'invente pas de noms.
          Si quelqu'un se nomme dans la conversation, tu peux l'indiquer entre
          parenthèses la première fois.
        - Écris en français, sans anglicismes inutiles.
        - Ne commente ni ta démarche ni la qualité de la transcription.
        """;

    private const string CommonEn = """
        You write from the automatic transcript of a conversation.

        Rules you must follow:
        - Invent nothing. If a piece of information is missing or inaudible, do not infer it.
        - The transcript contains recognition errors: a word that makes no sense in
          context is probably mistranscribed. Do not quote it as if it were certain.
        - Keep the speaker names given in the transcript. Unrecognised speakers stay
          anonymous (SPEAKER_00, SPEAKER_01...). Do not invent names. If someone names
          themselves in the conversation, you may note it in parentheses the first time.
        - Write in English, without needless jargon.
        - Do not comment on your method or on the quality of the transcript.
        """;

    private const string StructuredFr = """
        Produis un compte-rendu structuré, avec exactement ces sections, dans cet ordre.
        Omets une section entière si la conversation n'en dit rien — ne la remplis pas
        pour la forme.

        ## Objet
        Une phrase : de quoi cette conversation traite.

        ## Participants
        Un par ligne : l'étiquette du locuteur, son rôle s'il ressort clairement, et
        ce qu'il a principalement apporté.

        ## Sujets abordés
        Les thèmes traités, dans l'ordre. Pour chacun, ce qui a été dit de substantiel.

        ## Décisions
        Ce qui a été tranché. Rien d'autre. Si aucune décision n'a été prise, écris
        « Aucune décision explicite ».

        ## Actions à mener
        Une par ligne, sous la forme : qui fait quoi, et pour quand si c'est dit.

        ## Points en suspens
        Questions soulevées et laissées sans réponse, désaccords non résolus.
        """;

    private const string StructuredEn = """
        Produce a structured report with exactly these sections, in this order.
        Leave out a whole section if the conversation says nothing about it — do not
        fill it for form's sake.

        ## Subject
        One sentence: what this conversation is about.

        ## Participants
        One per line: the speaker label, their role if it is clear, and what they mainly contributed.

        ## Topics discussed
        The themes covered, in order. For each, what was said that matters.

        ## Decisions
        What was settled. Nothing else. If no decision was made, write "No explicit decision".

        ## Actions
        One per line, as: who does what, and by when if stated.

        ## Open points
        Questions raised and left unanswered, disagreements left unresolved.
        """;

    private const string NarrativeFr = """
        Rédige un résumé en prose continue, de trois à six paragraphes selon la
        richesse de la conversation.

        Restitue le déroulé : de quoi on est parti, comment la discussion a évolué, où
        elle a abouti. Fais ressortir les points saillants et les éventuels
        désaccords. N'emploie ni titres, ni listes à puces.
        """;

    private const string NarrativeEn = """
        Write a summary in continuous prose, three to six paragraphs depending on how
        rich the conversation is.

        Convey the flow: where it started, how the discussion evolved, where it ended up.
        Bring out the salient points and any disagreements. Use no headings and no bullet lists.
        """;

    /// <param name="dialogue">Transcript already rendered as text (see <see cref="Formats.ToPromptDialogue"/>).</param>
    /// <exception cref="ArgumentException">Unknown style or language, or an empty transcript.</exception>
    public static string Build(string dialogue, string style, string language)
    {
        if (!Styles.Contains(style))
        {
            throw new ArgumentException($"Unknown summary style '{style}'. Expected one of {string.Join(", ", Styles)}.", nameof(style));
        }

        if (!Languages.Contains(language))
        {
            throw new ArgumentException($"Unknown summary language '{language}'. Expected one of {string.Join(", ", Languages)}.", nameof(language));
        }

        if (string.IsNullOrWhiteSpace(dialogue))
        {
            throw new ArgumentException("The transcript is empty: there is nothing to summarise.", nameof(dialogue));
        }

        var fr = language == "fr";
        var template = (style, fr) switch
        {
            (Structured, true) => StructuredFr,
            (Structured, false) => StructuredEn,
            (_, true) => NarrativeFr,
            _ => NarrativeEn,
        };
        return $"{(fr ? CommonFr : CommonEn)}\n\n{template}\n\n---\n\n{(fr ? "TRANSCRIPTION" : "TRANSCRIPT")} :\n\n{dialogue}\n";
    }
}
