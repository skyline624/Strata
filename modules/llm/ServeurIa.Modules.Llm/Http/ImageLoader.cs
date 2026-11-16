using System.Net.Http.Headers;
using Google.Protobuf;
using ServeurIa.Contracts.Llm.V1;

namespace ServeurIa.Modules.Llm.Http;

/// <summary>Turns an <c>image_url</c> (data URI or http(s) address) or a base64 payload into the engine's <see cref="Image"/>.</summary>
public sealed class ImageLoader(IHttpClientFactory httpClients)
{
    public const string HttpClientName = "llm-images";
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

    // shortcut: no filter on private or loopback addresses, so a key holder can make the brain fetch internal URLs; add one if keys are ever handed to untrusted parties.
    private async Task<Image> FetchAsync(Uri uri, CancellationToken ct)
    {
        using var client = httpClients.CreateClient(HttpClientName);
        try
        {
            using var response = await client.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, ct);
            if (!response.IsSuccessStatusCode)
            {
                throw LlmApiException.BadRequest($"The image {uri} could not be downloaded (HTTP {(int)response.StatusCode}).");
            }

            if (response.Content.Headers.ContentLength > MaxBytes)
            {
                throw TooLarge();
            }

            var mime = response.Content.Headers.ContentType?.MediaType ?? "";
            RequireImageType(mime);
            using var buffer = new MemoryStream();
            await using var body = await response.Content.ReadAsStreamAsync(ct);
            var chunk = new byte[81920];
            int read;
            while ((read = await body.ReadAsync(chunk, ct)) > 0)
            {
                buffer.Write(chunk, 0, read);
                if (buffer.Length > MaxBytes)
                {
                    throw TooLarge();
                }
            }

            return new Image { Data = ByteString.CopyFrom(buffer.GetBuffer(), 0, (int)buffer.Length), MimeType = mime.ToLowerInvariant() };
        }
        catch (HttpRequestException e)
        {
            throw LlmApiException.BadRequest($"The image {uri} could not be downloaded: {e.Message}");
        }
        catch (TaskCanceledException) when (!ct.IsCancellationRequested)
        {
            throw LlmApiException.BadRequest($"The image {uri} took too long to download.");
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

    /// <summary>For the HTTP client: the download timeout.</summary>
    public static void Configure(HttpClient client)
    {
        client.Timeout = TimeSpan.FromSeconds(20);
        client.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("serveur-ia", "1"));
    }
}
