using Google.Protobuf;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Web;

namespace ServeurIa.Modules.Llm.Http;

/// <summary>Turns an <c>image_url</c> (data URI or http(s) address) or a base64 payload into the engine's <see cref="Image"/>.</summary>
public sealed class ImageLoader(IWebFetcher fetcher)
{
    public const int MaxBytes = 20 * 1024 * 1024;

    /// <summary>data:&lt;mime&gt;;base64,&lt;payload&gt; or http(s)://...</summary>
    public async Task<Image> LoadAsync(string url, CancellationToken ct)
    {
        if (url.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            var comma = url.IndexOf(',', StringComparison.Ordinal);
            var header = comma < 0 ? "" : url[5..comma];
            if (comma < 0 || !header.EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
            {
                throw LlmApiException.BadRequest("Image data URIs must be base64 encoded (data:<mime>;base64,<data>).");
            }

            return FromBase64(header[..^";base64".Length], url[(comma + 1)..]);
        }

        if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) || uri.Scheme is not ("http" or "https"))
        {
            throw LlmApiException.BadRequest("An image must be a base64 data URI or an http(s) URL.");
        }

        return await FetchAsync(uri, ct);
    }

    public static Image FromBase64(string mimeType, string base64)
    {
        RequireImageType(mimeType);
        // Base64 carries 3 bytes per 4 characters: refuse before decoding what could not fit.
        if (base64.Length / 4L * 3 > MaxBytes)
        {
            throw TooLarge();
        }

        try
        {
            return new Image { Data = ByteString.CopyFrom(Convert.FromBase64String(base64)), MimeType = mimeType.ToLowerInvariant() };
        }
        catch (FormatException)
        {
            throw LlmApiException.BadRequest("The image is not valid base64.");
        }
    }

    /// <summary>The fetch goes through the shared <see cref="IWebFetcher"/>: public addresses only, redirects checked, size and time capped.</summary>
    private async Task<Image> FetchAsync(Uri uri, CancellationToken ct)
    {
        try
        {
            var page = await fetcher.FetchAsync(
                uri,
                new FetchOptions { MaxBytes = MaxBytes, Timeout = TimeSpan.FromSeconds(20), ContentTypes = ["image/*"] },
                ct);
            return new Image { Data = ByteString.CopyFrom(page.Body), MimeType = page.ContentType };
        }
        catch (WebFetchException e) when (e.Reason == WebFetchFailure.TooLarge)
        {
            throw TooLarge();
        }
        catch (WebFetchException e) when (e.Reason == WebFetchFailure.ContentType)
        {
            throw LlmApiException.BadRequest($"Unsupported image type for {uri}: {e.Message}");
        }
        catch (WebFetchException e) when (e.Reason == WebFetchFailure.HttpStatus)
        {
            throw LlmApiException.BadRequest($"The image {uri} could not be downloaded (HTTP {e.HttpStatus}).");
        }
        catch (WebFetchException e) when (e.Reason == WebFetchFailure.Timeout)
        {
            throw LlmApiException.BadRequest($"The image {uri} took too long to download.");
        }
        catch (WebFetchException e)
        {
            throw LlmApiException.BadRequest($"The image {uri} could not be downloaded: {e.Message}");
        }
    }

    private static void RequireImageType(string mimeType)
    {
        if (!mimeType.StartsWith("image/", StringComparison.OrdinalIgnoreCase))
        {
            throw LlmApiException.BadRequest($"Unsupported image type '{mimeType}'.");
        }
    }

    private static LlmApiException TooLarge() => LlmApiException.BadRequest($"An image is larger than {MaxBytes / (1024 * 1024)} MB.");
}
