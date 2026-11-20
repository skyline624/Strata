namespace ServeurIa.Modules.Model3d;

/// <summary>Steps of the three samplers of Pixal3D. What is left out takes the default of <see cref="Model3dRules"/>.</summary>
public sealed record StageSteps(int? Structure = null, int? Shape = null, int? Texture = null);

/// <summary>Guidance strength of the three samplers of Pixal3D. What is left out takes the default of <see cref="Model3dRules"/>.</summary>
public sealed record StageGuidance(double? Structure = null, double? Shape = null, double? Texture = null);

/// <summary>
/// A 3D generation. Everything but <see cref="ImageId"/> is optional: what is left out takes the default of
/// <see cref="Model3dRules"/> for the <see cref="Engine"/>. <see cref="MeshId"/> switches to texturing (TRELLIS.2 only): the mesh keeps
/// its shape and gets a texture from the image. <see cref="Steps"/>, <see cref="Guidance"/> and <see cref="Fov"/> (degrees) are Pixal3D's.
/// </summary>
public sealed record Model3dRequest(
    Guid ImageId,
    Guid? MeshId = null,
    Dictionary<string, Guid>? Views = null,
    bool? Symmetric = null,
    string? Resolution = null,
    int? Seed = null,
    int? Faces = null,
    int? TextureSize = null,
    bool? RemoveBackground = null,
    string? Engine = null,
    StageSteps? Steps = null,
    StageGuidance? Guidance = null,
    double? Fov = null);

/// <summary>The samplers of a Pixal3D request, defaults filled in.</summary>
public sealed record Sampling(int StructureSteps, int ShapeSteps, int TextureSteps, double StructureGuidance, double ShapeGuidance, double TextureGuidance);

/// <summary>A request that passed <see cref="Model3dRules.Validate"/>, with the defaults filled in. <see cref="Sampling"/> is Pixal3D's only.</summary>
public sealed record Model3dSettings(
    string Engine,
    bool Texturing,
    string Resolution,
    int Seed,
    int Faces,
    int TextureSize,
    bool RemoveBackground,
    bool Symmetric,
    IReadOnlyDictionary<string, Guid> Views,
    Sampling? Sampling = null,
    double? Fov = null);

/// <summary>
/// What each engine accepts. TRELLIS.2: resolutions are <c>MODELES_PAR_RESOLUTION</c> and <c>MODELES_TEXTURAGE</c>, view names the keys of
/// <c>orientation_des_vues</c> (modules/3d/trellis/trellis2_etape.py), "face" being the main image; their weights are all in trellis2.toml.
/// Pixal3D: the cascades and the side views of modules/3d/engines/pixal3d (serveur_ia_model3d/plan.py), samplers as in pixal3d_engine.
/// </summary>
public static class Model3dRules
{
    public const string Trellis2 = "trellis2";
    public const string Pixal3d = "pixal3d";

    /// <summary>Id of the resident engine of Pixal3D (modules/3d/engines/pixal3d/engine.yaml). TRELLIS.2 runs in "image-creative".</summary>
    public const string Pixal3dEngineId = "model3d-pixal3d";

    public const string TrellisEngineId = "image-creative";

    public static readonly string[] Engines = [Trellis2, Pixal3d];
    public static readonly string[] Resolutions = ["512", "1024", "1024_cascade", "1536_cascade"];
    public static readonly string[] TexturingResolutions = ["512", "1024"];
    // 1536_cascade is left out: on two 3090s the final decode runs out of memory (GPU 1 already peaks at 23.1 GB in 1024, 2026-11-20).
    public static readonly string[] PixalResolutions = ["1024_cascade"];
    public static readonly string[] Views = ["arriere", "gauche", "droite"];

    // The pipeline sets no list: o_voxel bakes any size; these are the usual ones.
    public static readonly int[] TextureSizes = [1024, 2048, 4096];

    public const string DefaultResolution = "512";
    public const int DefaultSeed = 42;
    public const int DefaultFaces = 100_000;
    public const int DefaultTextureSize = 1024;

    // 1 000 000 is FACES_ENTREE_MAX, the biggest mesh the studio produces.
    public const int MinFaces = 10_000;
    public const int MaxFaces = 1_000_000;

    public const string PixalDefaultResolution = "1024_cascade";
    public const int PixalDefaultFaces = 1_000_000;
    public const int PixalDefaultTextureSize = 4096;
    public const int PixalDefaultSteps = 12;
    public const int PixalMinSteps = 4;
    public const int PixalMaxSteps = 50;

    // Guidance 1 is no guidance; Pixal3D uses 7.5 for the structure and the shape, 1 for the texture.
    public const double PixalDefaultStructureGuidance = 7.5;
    public const double PixalDefaultShapeGuidance = 7.5;
    public const double PixalDefaultTextureGuidance = 1.0;
    public const double PixalMinGuidance = 1.0;
    public const double PixalMaxGuidance = 15.0;

    // Horizontal field of view of the picture, in degrees.
    public const double PixalMinFov = 10;
    public const double PixalMaxFov = 120;

    /// <summary>
    /// What <c>GET /api/3d/options</c> answers, so the console does not hard-code any of it: one entry per engine.
    /// <paramref name="available"/> says whether the engine of that id is installed on this server.
    /// </summary>
    public static object Options(Func<string, bool> available) => new
    {
        defaultEngine = Trellis2,
        engines = new object[]
        {
            new
            {
                id = Trellis2,
                available = available(Trellis2),
                resolutions = Resolutions,
                texturingResolutions = TexturingResolutions,
                views = Views,
                textureSizes = TextureSizes,
                seed = new { min = 0, max = int.MaxValue, @default = DefaultSeed },
                faces = new { min = MinFaces, max = MaxFaces, @default = DefaultFaces },
                defaults = new { resolution = DefaultResolution, textureSize = DefaultTextureSize, removeBackground = true, symmetric = false },
                supports = new { texturing = true, symmetric = true, sampling = false, fov = false },
            },
            new
            {
                id = Pixal3d,
                available = available(Pixal3d),
                resolutions = PixalResolutions,
                texturingResolutions = Array.Empty<string>(),
                views = Views,
                textureSizes = TextureSizes,
                seed = new { min = 0, max = int.MaxValue, @default = DefaultSeed },
                faces = new { min = MinFaces, max = MaxFaces, @default = PixalDefaultFaces },
                steps = new { min = PixalMinSteps, max = PixalMaxSteps, @default = PixalDefaultSteps },
                guidance = new
                {
                    min = PixalMinGuidance,
                    max = PixalMaxGuidance,
                    defaults = new { structure = PixalDefaultStructureGuidance, shape = PixalDefaultShapeGuidance, texture = PixalDefaultTextureGuidance },
                },
                fov = new { min = PixalMinFov, max = PixalMaxFov },
                defaults = new { resolution = PixalDefaultResolution, textureSize = PixalDefaultTextureSize, removeBackground = true, symmetric = false },
                supports = new { texturing = false, symmetric = false, sampling = true, fov = true },
            },
        },
    };

    /// <exception cref="Model3dException">400 with a message the caller can show.</exception>
    public static Model3dSettings Validate(Model3dRequest body)
    {
        var engine = body.Engine ?? Trellis2;
        return engine switch
        {
            Trellis2 => ValidateTrellis(body),
            Pixal3d => ValidatePixal3d(body),
            _ => throw Bad($"Moteur inconnu « {engine} » (attendu : {string.Join(", ", Engines)})."),
        };
    }

    private static Model3dSettings ValidateTrellis(Model3dRequest body)
    {
        if (body.Steps is not null || body.Guidance is not null || body.Fov is not null)
        {
            throw Bad("Les pas, la guidance et le champ de vision sont des réglages de Pixal3D.");
        }

        var texturing = body.MeshId is not null;
        var views = body.Views ?? [];
        var symmetric = body.Symmetric ?? false;
        if (texturing)
        {
            if (views.Count > 0)
            {
                throw Bad("Les autres vues ne servent pas à texturer un maillage.");
            }

            if (symmetric)
            {
                throw Bad("La symétrie ne sert pas à texturer un maillage.");
            }

            if (body.Faces is not null)
            {
                throw Bad("Le nombre de faces ne s’applique pas au texturage : le maillage garde sa topologie.");
            }
        }

        CheckViews(views);
        if (symmetric && !views.ContainsKey("gauche") && !views.ContainsKey("droite"))
        {
            throw Bad("La symétrie complète un flanc : fournissez la vue gauche ou la vue droite.");
        }

        var resolution = body.Resolution ?? DefaultResolution;
        var allowed = texturing ? TexturingResolutions : Resolutions;
        if (!allowed.Contains(resolution))
        {
            throw Bad($"Résolution inconnue « {resolution} » (attendu : {string.Join(", ", allowed)}).");
        }

        var seed = CheckSeed(body.Seed);
        var faces = CheckFaces(body.Faces ?? DefaultFaces);
        var textureSize = CheckTextureSize(body.TextureSize ?? DefaultTextureSize);
        return new Model3dSettings(Trellis2, texturing, resolution, seed, faces, textureSize, body.RemoveBackground ?? true, symmetric, views);
    }

    private static Model3dSettings ValidatePixal3d(Model3dRequest body)
    {
        if (body.MeshId is not null)
        {
            throw Bad("Pixal3D ne texture pas un maillage existant : utilisez TRELLIS.2.");
        }

        if (body.Symmetric == true)
        {
            throw Bad("La symétrie n’existe pas avec Pixal3D : fournissez les vues utiles.");
        }

        var views = body.Views ?? [];
        CheckViews(views);
        var resolution = body.Resolution ?? PixalDefaultResolution;
        if (!PixalResolutions.Contains(resolution))
        {
            throw Bad($"Résolution inconnue « {resolution} » (attendu : {string.Join(", ", PixalResolutions)}).");
        }

        var steps = body.Steps ?? new StageSteps();
        var guidance = body.Guidance ?? new StageGuidance();
        var sampling = new Sampling(
            CheckSteps("de la structure", steps.Structure),
            CheckSteps("de la forme", steps.Shape),
            CheckSteps("de la texture", steps.Texture),
            CheckGuidance("de la structure", guidance.Structure, PixalDefaultStructureGuidance),
            CheckGuidance("de la forme", guidance.Shape, PixalDefaultShapeGuidance),
            CheckGuidance("de la texture", guidance.Texture, PixalDefaultTextureGuidance));
        if (body.Fov is { } fov && !(double.IsFinite(fov) && fov is >= PixalMinFov and <= PixalMaxFov))
        {
            throw Bad($"Le champ de vision doit être compris entre {PixalMinFov:0} et {PixalMaxFov:0} degrés.");
        }

        return new Model3dSettings(
            Pixal3d,
            false,
            resolution,
            CheckSeed(body.Seed),
            CheckFaces(body.Faces ?? PixalDefaultFaces),
            CheckTextureSize(body.TextureSize ?? PixalDefaultTextureSize),
            body.RemoveBackground ?? true,
            false,
            views,
            sampling,
            body.Fov);
    }

    private static void CheckViews(Dictionary<string, Guid> views)
    {
        foreach (var name in views.Keys)
        {
            if (!Views.Contains(name))
            {
                throw Bad($"Vue inconnue « {name} » (attendu : {string.Join(", ", Views)}).");
            }
        }
    }

    private static int CheckSeed(int? value)
    {
        var seed = value ?? DefaultSeed;
        return seed >= 0 ? seed : throw Bad("La graine doit être positive ou nulle.");
    }

    private static int CheckFaces(int faces) =>
        faces is >= MinFaces and <= MaxFaces ? faces : throw Bad($"Le nombre de faces doit être compris entre {MinFaces} et {MaxFaces}.");

    private static int CheckTextureSize(int size) =>
        TextureSizes.Contains(size) ? size : throw Bad($"Taille de texture inconnue (attendu : {string.Join(", ", TextureSizes)}).");

    private static int CheckSteps(string stage, int? steps)
    {
        var value = steps ?? PixalDefaultSteps;
        return value is >= PixalMinSteps and <= PixalMaxSteps
            ? value
            : throw Bad($"Le nombre de pas {stage} doit être compris entre {PixalMinSteps} et {PixalMaxSteps}.");
    }

    private static double CheckGuidance(string stage, double? guidance, double fallback)
    {
        var value = guidance ?? fallback;
        return double.IsFinite(value) && value is >= PixalMinGuidance and <= PixalMaxGuidance
            ? value
            : throw Bad($"La guidance {stage} doit être comprise entre {PixalMinGuidance:0} et {PixalMaxGuidance:0}.");
    }

    private static Model3dException Bad(string message) => new(400, message);
}
