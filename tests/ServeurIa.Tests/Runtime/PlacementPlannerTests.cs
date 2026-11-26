using ServeurIa.Core.Engines;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Tests.Runtime;

/// <summary>Pure scenarios: the planner gets a state and a request, nothing runs.</summary>
public class PlacementPlannerTests
{
    private static readonly DateTimeOffset T0 = new(2026, 1, 1, 12, 0, 0, TimeSpan.Zero);

    // Maya: both cards and 88 GB of RAM. Whisper: one card, short transcriptions.
    private static readonly EngineManifest Maya = Engine("maya", "llm", gpuMin: 2, gpuMax: 2, vramMib: 22000, ramMib: 88000);
    private static readonly EngineManifest Whisper = Engine("whisper", "audio", vramMib: 6000, ramMib: 4000);

    private static EngineManifest Engine(string id, string module, int gpuMin = 1, int gpuMax = 1, int vramMib = 8000, int ramMib = 1000, int maxConcurrency = 1, string? cc = null) =>
        new(
            id,
            module,
            "1.0.0",
            new EngineRuntime(RuntimeKind.Native, ["x"], null, new Dictionary<string, string>()),
            new EngineRequirements(new GpuRange(gpuMin, gpuMax), vramMib, ramMib, cc, 30, maxConcurrency),
            new Dictionary<string, EngineProfile>(),
            []);

    private static GpuInfo Gpu(int index, int usedMib = 0, int temperatureC = 40, string cc = "8.6") =>
        new(index, $"GPU-{index}", "NVIDIA GeForce RTX 3090", 24576, usedMib, temperatureC, cc);

    private static HostInfo Host(IEnumerable<GpuInfo>? gpus = null, long ramTotalMib = 131072, long ramAvailableMib = 120000) =>
        new("Linux", false, 16, ramTotalMib, ramAvailableMib, [.. gpus ?? [Gpu(0), Gpu(1)]]);

    private static PlacedInstance Instance(
        EngineManifest engine,
        int[] gpus,
        int leases = 0,
        InstanceState state = InstanceState.Ready,
        int minutesAgo = 10,
        string? modelId = null) =>
        new(
            Guid.NewGuid(),
            engine.Id,
            modelId,
            state,
            gpus,
            engine.Requirements.VramMibPerGpu,
            engine.Requirements.HostRamMib,
            leases,
            engine.Requirements.MaxConcurrency,
            T0.AddMinutes(-minutesAgo));

    private static PlacementState State(
        HostInfo? host = null,
        IEnumerable<PlacedInstance>? instances = null,
        Profile? profile = null,
        int maxTemperatureC = 85,
        params EngineManifest[] catalog) =>
        new(
            catalog.Length > 0 ? catalog : [Maya, Whisper],
            host ?? Host(),
            [.. instances ?? []],
            profile ?? Profile.Normal,
            maxTemperatureC);

    private static WorkRequest Request(string module = "audio", string? engineId = null, WorkPriority priority = WorkPriority.Interactive, string? modelId = null, int? vramMib = null) =>
        new(Guid.NewGuid(), module, engineId, modelId, priority, Guid.NewGuid(), vramMib);

    private static Profile Allowing(params (string Gpu, string[] Engines)[] rules) =>
        new("custom", "normal", rules.ToDictionary(r => r.Gpu, r => (IReadOnlyList<string>)r.Engines));

    [Fact]
    public void AnOptionalGpuIsUsedWhenFreeAndNeverRequiresEviction()
    {
        var voice = Engine("voice", "audio", gpuMin: 0, gpuMax: 1, vramMib: 12000);
        var free = Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(Host([Gpu(0)]), catalog: [voice]), Request()));
        Assert.Equal([0], free.GpuIndexes);

        var occupied = Instance(Maya, [0, 1]);
        var fallback = Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(Host(), [occupied], catalog: [voice, Maya]), Request()));
        Assert.Empty(fallback.GpuIndexes);
        Assert.Empty(fallback.Evict);
    }

    [Fact]
    public void APreferredSecondGpuUsesSpareCapacityWithoutEvictingOtherEngines()
    {
        var image = Engine("image-qwen", "image", gpuMax: 2, vramMib: 18500);
        image = image with { Requirements = image.Requirements with { PreferAvailableGpus = true } };
        var request = Request(module: "image");
        var voice = Engine("voice", "audio", vramMib: 8000);

        var free = Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(catalog: [image, voice]), request));
        Assert.Equal([0, 1], free.GpuIndexes);

        var occupied = Instance(voice, [1], leases: 1);
        var one = Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(instances: [occupied], catalog: [image, voice]), request));
        Assert.Equal([0], one.GpuIndexes);
        Assert.Empty(one.Evict);

        var idle0 = Instance(voice, [0]);
        var idle1 = Instance(voice, [1]);
        var evict = Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(instances: [idle0, idle1], catalog: [image, voice]), request));
        Assert.Single(evict.GpuIndexes);
        Assert.Single(evict.Evict);
    }

    [Fact]
    public void AnAsleepEngineUsesItsWakeBudgetOnItsOriginalCards()
    {
        var inkling = Engine("inkling", "llm", gpuMin: 2, gpuMax: 2, vramMib: 23000);
        inkling = inkling with { Requirements = inkling.Requirements with { StandbyWakeVramMibPerGpu = 21504 } };
        var sleeping = Instance(inkling, [0, 1], state: InstanceState.Sleeping) with { VramMibPerGpu = 0 };
        var host = Host([Gpu(0, usedMib: 2200), Gpu(1, usedMib: 1000)]);

        var resume = Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(host, [sleeping], catalog: [inkling]), Request("llm")));
        Assert.Equal(sleeping.Id, resume.ResumeId);
        Assert.Equal([0, 1], resume.GpuIndexes);
        Assert.Empty(resume.Evict);
        Assert.IsType<WaitPlan>(PlacementPlanner.Plan(State(host, catalog: [inkling]), Request("llm")));
    }

    [Fact]
    public void AnAsleepCudaContextCanBeReclaimedForAColdEngine()
    {
        var inkling = Engine("inkling", "llm", gpuMin: 2, gpuMax: 2, vramMib: 23000);
        var voice = Engine("voice", "audio");
        var maya = Engine("maya", "llm", gpuMin: 2, gpuMax: 2, vramMib: 22900);
        var sleepingInkling = Instance(inkling, [0, 1], state: InstanceState.Sleeping) with { VramMibPerGpu = 1024 };
        var sleepingVoice = Instance(voice, [0], state: InstanceState.Sleeping) with { VramMibPerGpu = 896 };
        var host = Host([Gpu(0, usedMib: 2000), Gpu(1, usedMib: 1100)]);

        var start = Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(host, [sleepingInkling, sleepingVoice],
            catalog: [inkling, voice, maya]), Request("llm", engineId: "maya")));

        Assert.Single(start.Evict);
        Assert.Equal([0, 1], start.GpuIndexes.Order());
    }

    [Fact]
    public void ReusesAReadyInstanceOfTheEngine()
    {
        var ready = Instance(Whisper, [1]);

        var plan = PlacementPlanner.Plan(State(instances: [ready]), Request());

        Assert.Equal(ready.Id, Assert.IsType<ReusePlan>(plan).InstanceId);
    }

    [Fact]
    public void DoesNotReuseAnInstanceWithoutFreeConcurrency()
    {
        var busy = Instance(Whisper, [0], leases: 1);

        var plan = PlacementPlanner.Plan(State(instances: [busy]), Request());

        var start = Assert.IsType<StartPlan>(plan);
        Assert.Empty(start.Evict);
        Assert.Equal([1], start.GpuIndexes);
    }

    [Fact]
    public void SharesAnInstanceThatAllowsConcurrency()
    {
        var whisper2 = Engine("whisper", "audio", vramMib: 6000, maxConcurrency: 2);
        var shared = Instance(whisper2, [0], leases: 1);

        var plan = PlacementPlanner.Plan(State(instances: [shared], catalog: [whisper2]), Request());

        Assert.Equal(shared.Id, Assert.IsType<ReusePlan>(plan).InstanceId);
    }

    [Fact]
    public void ReusesAnInstanceStillStartingRatherThanStartingAnother()
    {
        var starting = Instance(Whisper, [0], leases: 0, state: InstanceState.Starting);

        var plan = PlacementPlanner.Plan(State(instances: [starting]), Request());

        Assert.Equal(starting.Id, Assert.IsType<ReusePlan>(plan).InstanceId);
    }

    [Fact]
    public void ReuseRespectsTheRequestedModel()
    {
        var qwen = Instance(Whisper, [0], modelId: "qwen");

        var other = PlacementPlanner.Plan(State(instances: [qwen]), Request(modelId: "llama"));
        var same = PlacementPlanner.Plan(State(instances: [qwen]), Request(modelId: "qwen"));

        Assert.IsType<StartPlan>(other);
        Assert.IsType<ReusePlan>(same);
    }

    [Fact]
    public void StartsOnTheFreestCard()
    {
        var host = Host([Gpu(0, usedMib: 10000), Gpu(1, usedMib: 2000)]);

        var plan = PlacementPlanner.Plan(State(host), Request());

        var start = Assert.IsType<StartPlan>(plan);
        Assert.Equal([1], start.GpuIndexes);
        Assert.Empty(start.Evict);
        Assert.Equal("whisper", start.Engine.Id);
    }

    [Fact]
    public void CountsVramReservedByOurOwnEnginesEvenBeforeTheyLoadIt()
    {
        // Card 0 holds an engine that reserves 22000 MiB but only uses 1000 so far.
        var loading = Instance(Maya, [0, 1], leases: 1);
        var host = Host([Gpu(0, usedMib: 1000), Gpu(1, usedMib: 1000)]);

        var plan = PlacementPlanner.Plan(State(host, [loading]), Request());

        Assert.IsType<WaitPlan>(plan);
    }

    [Fact]
    public void ForeignVramUseReducesWhatIsFree()
    {
        // A game holds 20000 MiB on card 0; whisper needs 6000.
        var host = Host([Gpu(0, usedMib: 20000), Gpu(1)]);

        var plan = PlacementPlanner.Plan(State(host), Request());

        Assert.Equal([1], Assert.IsType<StartPlan>(plan).GpuIndexes);
    }

    [Fact]
    public void MayaIdleOnBothCardsIsEvictedForATranscription()
    {
        var maya = Instance(Maya, [0, 1], leases: 0);
        var host = Host([Gpu(0, usedMib: 22000), Gpu(1, usedMib: 22000)], ramAvailableMib: 40000);

        var plan = PlacementPlanner.Plan(State(host, [maya]), Request());

        var start = Assert.IsType<StartPlan>(plan);
        Assert.Equal([maya.Id], start.Evict);
        Assert.Single(start.GpuIndexes);
        Assert.Equal("whisper", start.Engine.Id);
    }

    [Fact]
    public void MayaWithAnActiveLeaseIsNeverEvicted()
    {
        var maya = Instance(Maya, [0, 1], leases: 1);
        var host = Host([Gpu(0, usedMib: 22000), Gpu(1, usedMib: 22000)], ramAvailableMib: 40000);

        var plan = PlacementPlanner.Plan(State(host, [maya]), Request());

        var wait = Assert.IsType<WaitPlan>(plan);
        Assert.Contains("VRAM", wait.Reason, StringComparison.Ordinal);
    }

    [Fact]
    public void EvictsTheLeastRecentlyUsedIdleInstanceOnly()
    {
        var older = Instance(Whisper, [0], minutesAgo: 30);
        var newer = Instance(Whisper, [1], minutesAgo: 5);
        var llm = Engine("llama", "llm", vramMib: 20000);
        var host = Host([Gpu(0, usedMib: 6000), Gpu(1, usedMib: 6000)]);

        var plan = PlacementPlanner.Plan(State(host, [older, newer], catalog: [Whisper, llm]), Request("llm"));

        var start = Assert.IsType<StartPlan>(plan);
        Assert.Equal([older.Id], start.Evict);
        Assert.Equal([0], start.GpuIndexes);
    }

    [Fact]
    public void KeepsIdleInstancesThatDoNotHelp()
    {
        // Evicting by recency alone would stop `quiet` first, but only `blocking` holds the card the engine can use.
        var quiet = Instance(Whisper, [1], minutesAgo: 60);
        var blocking = Instance(Whisper, [0], minutesAgo: 5);
        var llm = Engine("llama", "llm", vramMib: 20000);
        var profile = Allowing(("0", ["llama", "whisper"]), ("1", ["whisper"]));
        var host = Host([Gpu(0, usedMib: 6000), Gpu(1, usedMib: 6000)]);

        var plan = PlacementPlanner.Plan(State(host, [quiet, blocking], profile, catalog: [Whisper, llm]), Request("llm"));

        var start = Assert.IsType<StartPlan>(plan);
        Assert.Equal([blocking.Id], start.Evict);
    }

    [Fact]
    public void InteractiveGoesBeforeBatchEvenWhenQueuedLater()
    {
        var host = Host([Gpu(0)]);
        var batch = Request(priority: WorkPriority.Batch);
        var interactive = Request(priority: WorkPriority.Interactive);

        var next = PlacementPlanner.Next(State(host), [batch, interactive]);

        Assert.Equal(interactive.Id, next!.Value.Request.Id);
    }

    [Fact]
    public void SamePriorityKeepsArrivalOrder()
    {
        var first = Request(priority: WorkPriority.Batch);
        var second = Request(priority: WorkPriority.Batch);

        var next = PlacementPlanner.Next(State(Host([Gpu(0)])), [first, second]);

        Assert.Equal(first.Id, next!.Value.Request.Id);
    }

    [Fact]
    public void AWaitingRequestDoesNotBlockASmallerOneBehindIt()
    {
        var host = Host([Gpu(0, usedMib: 20000), Gpu(1, usedMib: 20000)]);
        var bigLlm = Request("llm");
        var tiny = Engine("tiny", "tiny", vramMib: 1000);

        var next = PlacementPlanner.Next(State(host, catalog: [Maya, tiny]), [bigLlm, Request("tiny")]);

        Assert.Equal("tiny", Assert.IsType<StartPlan>(next!.Value.Plan).Engine.Id);
    }

    [Fact]
    public void ARequestReusingAnIdleEngineGoesBeforeOneThatWouldUnloadIt()
    {
        // One card: whisper idle on it, llama needs it, a whisper request queued behind llama.
        var whisper = Instance(Whisper, [0]);
        var state = State(Host([Gpu(0, usedMib: 6000)]), [whisper], catalog: [Whisper, Engine("llama", "llm", vramMib: 20000)]);
        var unloads = Request("llm");
        var reuses = Request();

        var next = PlacementPlanner.Next(state, [unloads, reuses]);

        Assert.Equal(reuses.Id, next!.Value.Request.Id);
        Assert.Equal(whisper.Id, Assert.IsType<ReusePlan>(next.Value.Plan).InstanceId);
    }

    [Fact]
    public void AffinityGivesWayToALongWaitAndToPriority()
    {
        var whisper = Instance(Whisper, [0]);
        var state = State(Host([Gpu(0, usedMib: 6000)]), [whisper], catalog: [Whisper, Engine("llama", "llm", vramMib: 20000)]);
        var unloads = Request("llm");

        var afterLongWait = PlacementPlanner.Next(state, [unloads, Request()], new HashSet<Guid> { unloads.Id });
        var overBatch = PlacementPlanner.Next(state, [unloads, Request(priority: WorkPriority.Batch)]);

        Assert.Equal([whisper.Id], Assert.IsType<StartPlan>(afterLongWait!.Value.Plan).Evict);
        Assert.Equal(unloads.Id, overBatch!.Value.Request.Id);
    }

    [Fact]
    public void NextIsNullWhenEverythingWaits()
    {
        var host = Host([Gpu(0, usedMib: 24000)]);

        Assert.Null(PlacementPlanner.Next(State(host), [Request()]));
    }

    [Fact]
    public void ACardAboveTheTemperatureLimitIsSkipped()
    {
        var host = Host([Gpu(0, usedMib: 0, temperatureC: 90), Gpu(1, usedMib: 5000, temperatureC: 60)]);

        var plan = PlacementPlanner.Plan(State(host), Request());

        Assert.Equal([1], Assert.IsType<StartPlan>(plan).GpuIndexes);
    }

    [Fact]
    public void WaitsWhenEveryCardIsTooHot()
    {
        var host = Host([Gpu(0, temperatureC: 90), Gpu(1, temperatureC: 88)]);

        var plan = PlacementPlanner.Plan(State(host), Request());

        var wait = Assert.IsType<WaitPlan>(plan);
        Assert.Contains("85 C", wait.Reason, StringComparison.Ordinal);
    }

    [Fact]
    public void TheTemperatureLimitIsConfigurable()
    {
        var host = Host([Gpu(0, temperatureC: 90)]);

        Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(host, maxTemperatureC: 95), Request()));
        Assert.IsType<WaitPlan>(PlacementPlanner.Plan(State(host, maxTemperatureC: 80), Request()));
    }

    [Fact]
    public void AProfileCanForbidACard()
    {
        // The game profile keeps card 1 for the game; card 1 is also the freest.
        var game = Allowing(("0", ["*"]));
        var host = Host([Gpu(0, usedMib: 12000), Gpu(1)]);

        var plan = PlacementPlanner.Plan(State(host, profile: game), Request());

        Assert.Equal([0], Assert.IsType<StartPlan>(plan).GpuIndexes);
    }

    [Fact]
    public void AProfileCanForbidAnEngineOnACard()
    {
        var profile = Allowing(("any", ["*"]), ("1", ["whisper"]));
        var llm = Engine("llama", "llm", vramMib: 8000);
        var host = Host([Gpu(0, usedMib: 20000), Gpu(1)]);

        var plan = PlacementPlanner.Plan(State(host, profile: profile, catalog: [llm, Whisper]), Request("llm"));

        Assert.IsType<WaitPlan>(plan);
    }

    [Fact]
    public void WaitsWithTheProfileAsReasonWhenItLeavesNoCard()
    {
        var plan = PlacementPlanner.Plan(State(profile: Allowing(("any", []))), Request());

        var wait = Assert.IsType<WaitPlan>(plan);
        Assert.Contains("profile 'custom'", wait.Reason, StringComparison.Ordinal);
    }

    [Fact]
    public void DoesNotReuseAnInstanceOnACardTheProfileForbids()
    {
        var onForbidden = Instance(Whisper, [1]);
        var profile = Allowing(("0", ["*"]));

        var plan = PlacementPlanner.Plan(State(instances: [onForbidden], profile: profile), Request());

        Assert.Equal([0], Assert.IsType<StartPlan>(plan).GpuIndexes);
    }

    [Fact]
    public void WaitsForHostRamWithTheNumbersInTheReason()
    {
        // Maya needs 88000 MiB of RAM, only 40000 are available and nothing can be evicted.
        var plan = PlacementPlanner.Plan(State(Host(ramAvailableMib: 40000)), Request("llm"));

        var wait = Assert.IsType<WaitPlan>(plan);
        Assert.Contains("RAM", wait.Reason, StringComparison.Ordinal);
        Assert.Contains("88000", wait.Reason, StringComparison.Ordinal);
        Assert.Contains("40000", wait.Reason, StringComparison.Ordinal);
    }

    [Fact]
    public void EvictingAnIdleEngineFreesItsRamForTheGuard()
    {
        var bigIdle = Instance(Engine("big", "big", gpuMin: 1, vramMib: 1000, ramMib: 60000), [0]);
        var host = Host([Gpu(0, usedMib: 1000), Gpu(1)], ramAvailableMib: 40000);
        var needs = Engine("needy", "needy", vramMib: 1000, ramMib: 80000);

        var plan = PlacementPlanner.Plan(State(host, [bigIdle], catalog: [needs]), Request("needy"));

        var start = Assert.IsType<StartPlan>(plan);
        Assert.Equal([bigIdle.Id], start.Evict);
    }

    [Fact]
    public void TwoCardsMeansTwoFreeCards()
    {
        // Card 1 only has 4000 MiB left: Maya (2 x 22000) cannot start.
        var oneBusy = Host([Gpu(0), Gpu(1, usedMib: 20000)]);
        var bothFree = Host([Gpu(0), Gpu(1)]);

        Assert.IsType<WaitPlan>(PlacementPlanner.Plan(State(oneBusy), Request("llm")));
        var start = Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(bothFree), Request("llm")));
        Assert.Equal([0, 1], start.GpuIndexes);
    }

    [Fact]
    public void PrefersTheFewestCardsWhenTheEngineAcceptsARange()
    {
        var flexible = Engine("flex", "flex", gpuMin: 1, gpuMax: 2, vramMib: 8000);

        var plan = PlacementPlanner.Plan(State(catalog: [flexible]), Request("flex"));

        Assert.Single(Assert.IsType<StartPlan>(plan).GpuIndexes);
    }

    [Fact]
    public void AnEngineWithoutCardsStartsWithoutGpuIndexes()
    {
        var cpu = Engine("cpu", "cpu", gpuMin: 0, gpuMax: 0, vramMib: 0, ramMib: 500);

        var plan = PlacementPlanner.Plan(State(Host([]), catalog: [cpu]), Request("cpu"));

        Assert.Empty(Assert.IsType<StartPlan>(plan).GpuIndexes);
    }

    [Fact]
    public void AnEstimateInTheRequestOverridesTheManifestVram()
    {
        var host = Host([Gpu(0, usedMib: 20000)]);

        Assert.IsType<WaitPlan>(PlacementPlanner.Plan(State(host), Request(vramMib: 8000)));
        Assert.IsType<StartPlan>(PlacementPlanner.Plan(State(host), Request(vramMib: 2000)));
    }

    [Fact]
    public void ACardBelowTheMinimumComputeCapabilityIsIgnored()
    {
        var modern = Engine("modern", "modern", cc: "8.9");
        var host = Host([Gpu(0, cc: "8.6"), Gpu(1, cc: "8.9")]);

        var plan = PlacementPlanner.Plan(State(host, catalog: [modern]), Request("modern"));

        Assert.Equal([1], Assert.IsType<StartPlan>(plan).GpuIndexes);
    }

    [Fact]
    public void RejectsWhatTheHostCanNeverRun()
    {
        Assert.IsType<RejectPlan>(PlacementPlanner.Plan(State(), Request(engineId: "nope")));
        Assert.IsType<RejectPlan>(PlacementPlanner.Plan(State(), Request(module: "studio")));
        Assert.IsType<RejectPlan>(PlacementPlanner.Plan(State(Host([Gpu(0)])), Request("llm"))); // Maya needs 2 cards
        Assert.IsType<RejectPlan>(PlacementPlanner.Plan(State(Host(ramTotalMib: 16000)), Request("llm"))); // and 88000 MiB of RAM
    }

    [Fact]
    public void ResolvesTheEngineOfAModuleWhenNoneIsNamed()
    {
        var plan = PlacementPlanner.Plan(State(), Request("audio"));

        Assert.Equal("whisper", Assert.IsType<StartPlan>(plan).Engine.Id);
    }

    [Fact]
    public void WaitsForAnInstanceThatIsStoppingInsteadOfEvictingAgain()
    {
        var stopping = Instance(Maya, [0, 1], state: InstanceState.Stopping);
        var host = Host([Gpu(0, usedMib: 22000), Gpu(1, usedMib: 22000)], ramAvailableMib: 40000);

        var plan = PlacementPlanner.Plan(State(host, [stopping]), Request());

        var wait = Assert.IsType<WaitPlan>(plan);
        Assert.Contains("maya", wait.Reason, StringComparison.Ordinal);
    }
}
