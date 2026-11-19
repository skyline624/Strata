using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Tests.Audio;

public class AlignmentTests
{
    [Fact]
    public void IndependentChannelsKeepTheirSpeakersDuringOverlappingSpeech()
    {
        var transcript = new ServeurIa.Contracts.Audio.V1.Transcript { ChannelsAligned = true };
        foreach (var (speaker, text) in new[] { ("A", "Bonjour"), ("B", "Salut") })
        {
            transcript.Segments.Add(new ServeurIa.Contracts.Audio.V1.Segment
            {
                Speaker = speaker,
                Start = 1,
                End = 2,
                Text = text,
                Words = { new ServeurIa.Contracts.Audio.V1.Word { Text = text, Start = 1, End = 2 } },
            });
        }
        var (turns, speakers) = ServeurIa.Modules.Audio.TranscriptionPipeline.Build(
            new ServeurIa.Modules.Audio.EngineAnalysis(transcript, null), new AudioOptions());
        Assert.Equal(new[] { "A", "B" }, turns.Select(t => t.Speaker));
        Assert.Equal(2, speakers.Count);
        Assert.Equal("Salut", turns[1].Words.Single().Text);
    }

    private static TimedWord W(string text, double start, double end) => new(text, start, end);

    private static SpeakerSegment S(string speaker, double start, double end) => new(speaker, start, end);

    [Fact]
    public void AWordTakesTheSpeakerWhoseSegmentOverlapsItMost()
    {
        var segments = new[] { S("A", 0, 1.2), S("B", 1.2, 3) };

        Assert.Equal("A", Alignment.AssignSpeaker(W("x", 0.9, 1.4), segments, null)); // 0.3 s in A, 0.2 s in B
        Assert.Equal("B", Alignment.AssignSpeaker(W("x", 1.0, 1.5), segments, null)); // 0.2 s in A, 0.3 s in B
        Assert.Equal("A", Alignment.AssignSpeaker(W("x", 0.1, 0.4), segments, null));
    }

    [Fact]
    public void ATieGoesToTheSegmentThatStartsFirstWhateverTheInputOrder()
    {
        var word = W("x", 1, 2);

        Assert.Equal("A", Alignment.AssignSpeaker(word, [S("A", 0, 1.5), S("B", 1.5, 3)], null));
        Assert.Equal("A", Alignment.AssignSpeaker(word, [S("B", 1.5, 3), S("A", 0, 1.5)], null));
        // identical bounds: the lowest label
        Assert.Equal("A", Alignment.AssignSpeaker(word, [S("B", 0, 3), S("A", 0, 3)], null));
    }

    [Fact]
    public void OverlappingSegmentsPickTheLargestOverlap()
    {
        var segments = new[] { S("A", 0, 2), S("B", 1, 5) };

        Assert.Equal("B", Alignment.AssignSpeaker(W("x", 1.5, 3), segments, null));
    }

    [Fact]
    public void AWordOutsideEverySegmentKeepsThePreviousSpeakerOrNone()
    {
        var segments = new[] { S("A", 0, 1) };

        Assert.Equal("A", Alignment.AssignSpeaker(W("x", 5, 6), segments, "A"));
        Assert.Null(Alignment.AssignSpeaker(W("x", 5, 6), segments, null));
        Assert.Null(Alignment.AssignSpeaker(W("x", 5, 6), [], null));
        Assert.Equal("B", Alignment.AssignSpeaker(W("x", 5, 6), [], "B"));
    }

    [Fact]
    public void AZeroLengthWordIsTestedByItsPoint()
    {
        var segments = new[] { S("A", 0, 1), S("B", 1, 2) };

        Assert.Equal("B", Alignment.AssignSpeaker(W("x", 1.5, 1.5), segments, "A"));
        Assert.Equal("A", Alignment.AssignSpeaker(W("x", 3, 3), segments, "A"));
    }

    [Fact]
    public void ATouchingBoundaryIsNotAnOverlap()
    {
        Assert.Null(Alignment.AssignSpeaker(W("x", 1, 2), [S("A", 0, 1)], null));
    }

    [Fact]
    public void TurnsSplitOnSpeakerChangeAndOnLongSilence()
    {
        var words = new[] { W("a", 0, 0.4), W("b", 0.5, 0.9), W("c", 1.0, 1.4), W("d", 4.0, 4.4), W("e", 4.5, 4.9) };
        var segments = new[] { S("A", 0, 1.0), S("B", 1.0, 6) };

        var turns = Alignment.GroupIntoTurns(words, segments);

        Assert.Collection(
            turns,
            t => Assert.Equal(("A", 0.0, 0.9, "a b"), (t.Speaker, t.Start, t.End, t.Text)),
            t => Assert.Equal(("B", 1.0, 1.4, "c"), (t.Speaker, t.Start, t.End, t.Text)),
            t => Assert.Equal(("B", 4.0, 4.9, "d e"), (t.Speaker, t.Start, t.End, t.Text)));
        Assert.Equal(2, turns[0].Words.Count);
    }

    [Fact]
    public void WordsBeforeAnyTurnHaveNoSpeakerAndGapsKeepTheSpeaker()
    {
        var words = new[] { W("a", 0, 0.5), W("b", 1.0, 1.5), W("c", 2.0, 2.5) };
        var segments = new[] { S("A", 0.9, 1.1) }; // covers only the middle word

        var turns = Alignment.GroupIntoTurns(words, segments);

        // "a" has no speaker; "b" is A; "c" falls in a diarization gap and stays with A
        Assert.Equal([null, "A"], turns.Select(t => t.Speaker));
        Assert.Equal("b c", turns[1].Text);
    }

    [Fact]
    public void EmptyTokensDoNotLeaveDoubleSpaces()
    {
        var turns = Alignment.GroupIntoTurns([W("a", 0, 0.1), W("", 0.1, 0.2), W("b", 0.2, 0.3)], [S("A", 0, 1)]);

        Assert.Equal("a b", Assert.Single(turns).Text);
    }

    [Fact]
    public void NoWordsMeansNoTurns() => Assert.Empty(Alignment.GroupIntoTurns([], [S("A", 0, 1)]));

    [Fact]
    public void ALongGapWithTheSameSpeakerStartsANewTurnButAShortOneDoesNot()
    {
        var segments = new[] { S("A", 0, 10) };

        Assert.Single(Alignment.GroupIntoTurns([W("a", 0, 1), W("b", 2, 3)], segments));
        Assert.Equal(2, Alignment.GroupIntoTurns([W("a", 0, 1), W("b", 2.01, 3)], segments).Count);
        Assert.Single(Alignment.GroupIntoTurns([W("a", 0, 1), W("b", 2.5, 3)], segments, 2));
    }
}

public class RecognitionTests
{
    private const string Model = "eres2net";

    private static float[] Unit(double angle) => [(float)Math.Cos(angle), (float)Math.Sin(angle), 0, 0];

    private static KnownPerson Person(Guid id, double angle, string model = Model) => new(id, [new KnownPrint(model, Unit(angle))]);

    private static SpeakerVoice Voice(string label, double angle, double seconds = 10, string model = Model) => new(label, model, Unit(angle), seconds);

    // The thresholds of the former pyannote system: these tests are about the rules, not about the shipped defaults.
    private static readonly AudioOptions Options = new() { Threshold = 0.75, Margin = 0.08 };

    [Fact]
    public void CosineOfParallelOrthogonalAndMismatchedVectors()
    {
        Assert.Equal(1.0, Recognition.Cosine([1, 2, 3], [2, 4, 6]), 6);
        Assert.Equal(0.0, Recognition.Cosine([1, 0], [0, 1]), 6);
        Assert.Equal(-1.0, Recognition.Cosine([1, 0], [-1, 0]), 6);
        Assert.Equal(0.0, Recognition.Cosine([1, 0], [1, 0, 0]));
        Assert.Equal(0.0, Recognition.Cosine([0, 0], [1, 0]));
    }

    [Fact]
    public void AClearMatchIsRecognised()
    {
        var alice = Guid.NewGuid();
        var bob = Guid.NewGuid();

        var match = Assert.Single(Recognition.Recognize([Voice("S0", 0.05)], [Person(alice, 0), Person(bob, 1.5)], Options));

        Assert.Equal((alice, "S0"), (match.PersonId, match.Label));
        Assert.True(match.Score > 0.99);
    }

    [Fact]
    public void BelowTheThresholdNothingMatches()
    {
        // cos(0.8 rad) = 0.697 < 0.75
        Assert.Empty(Recognition.Recognize([Voice("S0", 0.8)], [Person(Guid.NewGuid(), 0)], Options));
        // cos(0.7 rad) = 0.765 >= 0.75
        Assert.Single(Recognition.Recognize([Voice("S0", 0.7)], [Person(Guid.NewGuid(), 0)], Options));
    }

    [Fact]
    public void TwoCloseCandidatesAreAmbiguousAndNeitherIsChosen()
    {
        // both within 0.08 of each other
        Assert.Empty(Recognition.Recognize([Voice("S0", 0.1)], [Person(Guid.NewGuid(), 0), Person(Guid.NewGuid(), 0.25)], Options));
        // far enough apart: the closer one wins
        var near = Guid.NewGuid();
        var match = Assert.Single(Recognition.Recognize([Voice("S0", 0.0)], [Person(near, 0), Person(Guid.NewGuid(), 0.6)], Options));
        Assert.Equal(near, match.PersonId);
    }

    [Fact]
    public void AVoiceWithTooLittleSpeechIsNotCompared()
    {
        var person = Person(Guid.NewGuid(), 0);

        Assert.Empty(Recognition.Recognize([Voice("S0", 0, seconds: 2.99)], [person], Options));
        Assert.Single(Recognition.Recognize([Voice("S0", 0, seconds: 3.0)], [person], Options));
    }

    [Fact]
    public void PrintsOfAnotherEmbeddingModelAreIgnored()
    {
        var other = Person(Guid.NewGuid(), 0, model: "other-model");

        Assert.Empty(Recognition.Recognize([Voice("S0", 0)], [other], Options));
        // and they do not count as a competitor either
        var mine = Guid.NewGuid();
        var match = Assert.Single(Recognition.Recognize([Voice("S0", 0)], [other, Person(mine, 0)], Options));
        Assert.Equal(mine, match.PersonId);
    }

    [Fact]
    public void ThePersonScoreIsTheBestOfItsPrints()
    {
        var alice = new KnownPerson(Guid.NewGuid(), [new KnownPrint(Model, Unit(1.4)), new KnownPrint(Model, Unit(0.02))]);

        Assert.Single(Recognition.Recognize([Voice("S0", 0)], [alice], Options));
    }

    [Fact]
    public void TwoSpeakersNeverShareAPerson()
    {
        var alice = Guid.NewGuid();

        var matches = Recognition.Recognize([Voice("S0", 0.2), Voice("S1", 0.02)], [Person(alice, 0)], Options);

        var match = Assert.Single(matches);
        Assert.Equal("S1", match.Label); // the closer voice keeps her
    }

    [Fact]
    public void NoPeopleOrNoVectorMeansNoMatch()
    {
        Assert.Empty(Recognition.Recognize([Voice("S0", 0)], [], Options));
        Assert.Empty(Recognition.Recognize([new SpeakerVoice("S0", Model, [], 10)], [Person(Guid.NewGuid(), 0)], Options));
    }
}

public class FormatTests
{
    private static readonly Turn[] Turns =
    [
        new("Alice", 0.0, 1.5, "Hello there.", []),
        new(null, 3661.5, 3662.0, "Who is this?", []),
    ];

    [Fact]
    public void TimestampsRoundToMillisecondsAndCarryHours()
    {
        Assert.Equal("00:00:00,000", Formats.Timestamp(0));
        Assert.Equal("01:01:01,500", Formats.Timestamp(3661.5));
        Assert.Equal("00:00:01.235", Formats.Timestamp(1.2346, '.'));
        Assert.Equal("00:00:00,000", Formats.Timestamp(-2));
        Assert.Equal("100:00:00,000", Formats.Timestamp(360_000));
        Assert.Equal("01:01:01.50", Formats.ShortTimestamp(3661.5));
    }

    [Fact]
    public void SrtNumbersTheCuesAndSeparatesThemWithABlankLine()
    {
        Assert.Equal(
            "1\n00:00:00,000 --> 00:00:01,500\nAlice: Hello there.\n\n2\n01:01:01,500 --> 01:01:02,000\nWho is this?\n",
            Formats.ToSrt(Turns));
    }

    [Fact]
    public void VttStartsWithTheHeaderAndUsesDots()
    {
        Assert.Equal(
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nAlice: Hello there.\n\n01:01:01.500 --> 01:01:02.000\nWho is this?\n",
            Formats.ToVtt(Turns));
    }

    [Fact]
    public void DialogueNamesUnknownSpeakersAndTextJoinsTurns()
    {
        Assert.Equal("[00:00:00.00] Alice: Hello there.\n[01:01:01.50] UNKNOWN: Who is this?", Formats.ToDialogue(Turns));
        Assert.Equal("Hello there. Who is this?", Formats.ToPlainText(Turns));
    }

    [Fact]
    public void EmptyInputRendersEmpty()
    {
        Assert.Equal("", Formats.ToSrt([]));
        Assert.Equal("WEBVTT\n\n", Formats.ToVtt([]));
        Assert.Equal("", Formats.ToDialogue([]));
    }

    [Fact]
    public void PromptDialogueSkipsEmptyTurnsAndUsesTheGivenUnknownLabel()
    {
        var text = Formats.ToPromptDialogue([.. Turns, new Turn("Bob", 5, 6, "", [])], "INCONNU");

        Assert.Equal("[00:00:00] Alice: Hello there.\n[01:01:01] INCONNU: Who is this?", text);
    }
}

public class SummaryPromptTests
{
    [Theory]
    [InlineData("structured", "fr", "## Décisions")]
    [InlineData("structured", "en", "## Decisions")]
    [InlineData("narrative", "fr", "prose continue")]
    [InlineData("narrative", "en", "continuous prose")]
    public void PromptHoldsTheTemplateAndTheTranscript(string style, string language, string expected)
    {
        var prompt = SummaryPrompts.Build("[00:00:00] Alice: hi", style, language);

        Assert.Contains(expected, prompt);
        Assert.EndsWith("[00:00:00] Alice: hi\n", prompt);
    }

    [Fact]
    public void BadInputIsRefused()
    {
        Assert.Throws<ArgumentException>(() => SummaryPrompts.Build("x", "poem", "en"));
        Assert.Throws<ArgumentException>(() => SummaryPrompts.Build("x", "narrative", "de"));
        Assert.Throws<ArgumentException>(() => SummaryPrompts.Build("  ", "narrative", "en"));
    }
}

public class LanguageDetectorTests
{
    [Theory]
    [InlineData("So we went to the market and it was the first time that I had seen all of them together", "en")]
    [InlineData("Alors nous sommes allés au marché et c'est la première fois que je les voyais tous ensemble dans la rue", "fr")]
    [InlineData("Wir sind auf den Markt gegangen und es war das erste Mal, dass ich sie alle zusammen gesehen habe", "de")]
    [InlineData("Fuimos al mercado y era la primera vez que los veía a todos juntos en la calle", "es")]
    public void TheMostCommonWordsTellTheLanguage(string text, string expected) => Assert.Equal(expected, LanguageDetector.Detect(text));

    [Theory]
    [InlineData("")]
    [InlineData("hello there")]
    [InlineData("xyzzy plugh quux frobnicate wibble wobble flob blorp snarf")]
    public void TooLittleOrUnknownTextGivesNothing(string text) => Assert.Null(LanguageDetector.Detect(text));
}
