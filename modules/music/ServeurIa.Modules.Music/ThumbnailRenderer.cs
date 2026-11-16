using System.Text.RegularExpressions;
using SkiaSharp;

namespace ServeurIa.Modules.Music;

/// <summary>What the thumbnail says: a title in big capitals, an optional subtitle, the neon colour and where the text sits.</summary>
public sealed record ThumbnailSpec(string Title, string? Subtitle, string Color, string Position);

/// <summary>
/// The 1280x720 YouTube thumbnail: an image cropped to fill, a dark veil on the side of the text, a neon glow in the chosen colour,
/// the title in Audiowide capitals (white, dark outline) on one or two lines, and a smaller subtitle. Port of the old
/// <c>miniature.py</c> (Pillow) to SkiaSharp; the font ships in the assembly (SIL Open Font License, see <c>Fonts/OFL.txt</c>).
/// </summary>
public static partial class ThumbnailRenderer
{
    public const int Width = 1280;
    public const int Height = 720;
    public const int TitleMax = 80;
    public const int SubtitleMax = 100;
    public static readonly IReadOnlyList<string> Positions = ["top", "center", "bottom"];

    private const int MarginX = 90;
    private const int MarginY = 56;
    private const int MaxTitleSize = 150;
    private const int MinSize = 12;

    /// <summary>YouTube refuses a thumbnail above 2 MB: the quality goes down until the file fits.</summary>
    private const int MaxBytes = 2_000_000;

    private const float VeilMax = 0.78f;

    private static readonly int[] Qualities = [92, 88, 84, 78, 70];
    private static readonly SKColor Outline = new(12, 8, 28);
    private static readonly SKColor VeilColor = new(6, 4, 16);

    private static readonly Lazy<SKTypeface> Face = new(() =>
    {
        using var stream = typeof(ThumbnailRenderer).Assembly.GetManifestResourceStream("Audiowide-Regular.ttf")
            ?? throw new InvalidOperationException("The Audiowide font is missing from the assembly.");
        using var memory = new MemoryStream();
        stream.CopyTo(memory);
        return SKTypeface.FromData(SKData.CreateCopy(memory.ToArray())) ?? throw new InvalidOperationException("The Audiowide font could not be loaded.");
    });

    /// <summary>Checks the texts of a request: a title of 1 to 80 characters, a subtitle of 100 at most, #rgb or #rrggbb, a known position.</summary>
    public static ThumbnailSpec Validate(string? title, string? subtitle, string? color, string? position)
    {
        var cleanTitle = Chapters.OneLine(title ?? "");
        var cleanSubtitle = Chapters.OneLine(subtitle ?? "");
        if (cleanTitle.Length == 0)
        {
            throw new MusicException(400, "The thumbnail needs a title.");
        }

        if (cleanTitle.Length > TitleMax)
        {
            throw new MusicException(400, $"The thumbnail title has at most {TitleMax} characters.");
        }

        if (cleanSubtitle.Length > SubtitleMax)
        {
            throw new MusicException(400, $"The thumbnail subtitle has at most {SubtitleMax} characters.");
        }

        var hex = color ?? Domain.Playlist.DefaultThumbnailColor;
        if (!HexColor().IsMatch(hex))
        {
            throw new MusicException(400, "The colour is written #rrggbb (for example #ff3ec8).");
        }

        var place = (position ?? "bottom").ToLowerInvariant();
        return Positions.Contains(place)
            ? new ThumbnailSpec(cleanTitle, cleanSubtitle.Length > 0 ? cleanSubtitle : null, hex, place)
            : throw new MusicException(400, "The position is top, center or bottom.");
    }

    /// <summary>The JPEG of the thumbnail made from the image file at <paramref name="imagePath"/>.</summary>
    public static byte[] Render(string imagePath, ThumbnailSpec spec)
    {
        // shortcut: the EXIF orientation of a photo is ignored; upgrade with SKCodec.EncodedOrigin if rotated backgrounds appear.
        using var source = SKBitmap.Decode(imagePath) ?? throw new MusicException(400, "The image cannot be read.");
        var info = new SKImageInfo(Width, Height, SKColorType.Rgba8888, SKAlphaType.Premul);
        using var surface = SKSurface.Create(info);
        var canvas = surface.Canvas;

        DrawCover(canvas, source);
        DrawVeil(canvas, spec.Position);

        var (lines, size) = TitleLayout(spec.Title.ToUpperInvariant(), Width - 2 * MarginX);
        using var titleFont = Font(size);
        var capHeight = CapHeight(titleFont);
        var leading = (int)Math.Round(capHeight * 0.30);
        var block = lines.Count * capHeight + (lines.Count - 1) * leading;

        // Subtitle: about a third of the title, smaller when it would not fit.
        var subtitle = spec.Subtitle ?? "";
        var subSize = 0;
        var gap = 0;
        var subCap = 0;
        if (subtitle.Length > 0)
        {
            subSize = Math.Max(24, (int)Math.Round(size * 0.32));
            while (subSize > MinSize && TextWidth(subtitle, subSize) > Width - 2 * MarginX)
            {
                subSize--;
            }

            gap = (int)Math.Round(capHeight * 0.45);
            using var subFont = Font(subSize);
            subCap = CapHeight(subFont);
            block += gap + subCap;
        }

        var baseline = spec.Position switch
        {
            "top" => MarginY,
            "center" => (Height - block) / 2,
            _ => Height - MarginY - block,
        };

        // (text, font size, baseline) of every line.
        var texts = new List<(string Text, int Size, int Baseline)>();
        foreach (var line in lines)
        {
            baseline += capHeight;
            texts.Add((line, size, baseline));
            baseline += leading;
        }

        if (subtitle.Length > 0)
        {
            texts.Add((subtitle, subSize, baseline - leading + gap + subCap));
        }

        DrawGlow(canvas, texts, SKColor.Parse(spec.Color), size);
        foreach (var (text, textSize, y) in texts)
        {
            using var font = Font(textSize);
            var outline = Math.Max(3, (int)Math.Round(textSize / 12.0));
            using var stroke = new SKPaint { IsAntialias = true, Color = Outline, Style = SKPaintStyle.Stroke, StrokeWidth = 2 * outline, StrokeJoin = SKStrokeJoin.Round };
            using var fill = new SKPaint { IsAntialias = true, Color = SKColors.White };
            canvas.DrawText(text, Width / 2f, y, SKTextAlign.Center, font, stroke);
            canvas.DrawText(text, Width / 2f, y, SKTextAlign.Center, font, fill);
        }

        using var image = surface.Snapshot();
        using var pixels = image.PeekPixels();
        byte[] jpeg = [];
        foreach (var quality in Qualities)
        {
            using var data = new SKDynamicMemoryWStream();
            pixels.Encode(data, new SKJpegEncoderOptions(quality, SKJpegEncoderDownsample.Downsample444, SKJpegEncoderAlphaOption.Ignore));
            using var encoded = data.DetachAsData();
            jpeg = encoded.ToArray();
            if (jpeg.Length <= MaxBytes)
            {
                break;
            }
        }

        return jpeg;
    }

    /// <summary>
    /// The biggest title that fits <paramref name="maxWidth"/> on one or two lines (two lines are cut where the wider one is the
    /// narrowest). One line wins unless it is much smaller than two.
    /// </summary>
    public static (IReadOnlyList<string> Lines, int Size) TitleLayout(string title, int maxWidth)
    {
        var words = title.Split(' ', StringSplitOptions.RemoveEmptyEntries);

        (IReadOnlyList<string>, int)? Best(bool two)
        {
            for (var size = MaxTitleSize; size >= MinSize; size -= 2)
            {
                IReadOnlyList<string> lines = two && words.Length > 1 ? TwoLines(words, size) : [title];
                if (lines.Max(l => TextWidth(l, size)) <= maxWidth)
                {
                    return (lines, size);
                }
            }

            return null;
        }

        var one = Best(false);
        var two = words.Length > 1 ? Best(true) : null;
        if (one is null && two is null)
        {
            throw new MusicException(400, "This title does not fit on the thumbnail. Shorten it.");
        }

        return one is null ? two!.Value : two is null || one.Value.Item2 >= 0.75 * two.Value.Item2 ? one.Value : two.Value;
    }

    private static IReadOnlyList<string> TwoLines(string[] words, int size) =>
        Enumerable.Range(1, words.Length - 1)
            .Select(cut => (IReadOnlyList<string>)[string.Join(' ', words[..cut]), string.Join(' ', words[cut..])])
            .MinBy(lines => lines.Max(l => TextWidth(l, size)))!;

    private static SKFont Font(int size) => new(Face.Value, size) { Edging = SKFontEdging.SubpixelAntialias, Subpixel = true };

    private static float TextWidth(string text, int size)
    {
        using var font = Font(size);
        return font.MeasureText(text);
    }

    private static int CapHeight(SKFont font)
    {
        font.MeasureText("H", out var bounds);
        return (int)Math.Round(-bounds.Top);
    }

    /// <summary>The image scaled to cover the thumbnail and cropped on its centre.</summary>
    private static void DrawCover(SKCanvas canvas, SKBitmap source)
    {
        var scale = Math.Max(Width / (float)source.Width, Height / (float)source.Height);
        var cropWidth = Width / scale;
        var cropHeight = Height / scale;
        var crop = SKRect.Create((source.Width - cropWidth) / 2, (source.Height - cropHeight) / 2, cropWidth, cropHeight);
        using var image = SKImage.FromBitmap(source);
        using var paint = new SKPaint { IsAntialias = true };
        canvas.DrawImage(image, crop, SKRect.Create(Width, Height), new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear), paint);
    }

    /// <summary>A dark gradient behind the text: full on the side of the text, melting into the rest of the image (smoothstep).</summary>
    private static void DrawVeil(SKCanvas canvas, string position)
    {
        using var paint = new SKPaint();
        for (var row = 0; row < Height; row++)
        {
            var y = row / (Height - 1.0);
            var curve = Math.Clamp(position switch
            {
                "bottom" => (y - 0.30) / 0.55,
                "top" => (0.70 - y) / 0.55,
                _ => 1.0 - Math.Abs(y - 0.5) / 0.32,
            }, 0.0, 1.0);
            curve = curve * curve * (3 - 2 * curve);
            paint.Color = VeilColor.WithAlpha((byte)(curve * VeilMax * 255));
            canvas.DrawRect(0, row, Width, 1, paint);
        }
    }

    /// <summary>
    /// The neon halo: the text blurred at two scales, tinted with the colour. Drawn with the "plus" blend into a transparent layer,
    /// the alphas add up and stop at full, like the old addition of two masks.
    /// </summary>
    private static void DrawGlow(SKCanvas canvas, List<(string Text, int Size, int Baseline)> texts, SKColor color, int titleSize)
    {
        using var layer = SKSurface.Create(new SKImageInfo(Width, Height, SKColorType.Rgba8888, SKAlphaType.Premul));
        var wide = (float)Math.Max(8, titleSize * 0.18);
        var tight = (float)Math.Max(3, titleSize * 0.06);
        // The wide halo counts twice (the old mask was doubled).
        foreach (var sigma in new[] { wide, wide, tight })
        {
            using var blur = SKImageFilter.CreateBlur(sigma, sigma);
            using var paint = new SKPaint { IsAntialias = true, Color = color.WithAlpha(255), Style = SKPaintStyle.StrokeAndFill, StrokeWidth = 4, StrokeJoin = SKStrokeJoin.Round, BlendMode = SKBlendMode.Plus, ImageFilter = blur };
            foreach (var (text, size, y) in texts)
            {
                using var font = Font(size);
                layer.Canvas.DrawText(text, Width / 2f, y, SKTextAlign.Center, font, paint);
            }
        }

        canvas.DrawSurface(layer, 0, 0);
    }

    [GeneratedRegex("^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")]
    private static partial Regex HexColor();
}
