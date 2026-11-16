namespace ServeurIa.Engines.Voice.Tts;

/// <summary>Thread-safe least-recently-used cache of heavy disposable engines (F5-TTS exports): the evicted one is disposed.</summary>
public sealed class LruCache<T>(int capacity) : IDisposable
    where T : class, IDisposable
{
    private readonly Lock _gate = new();
    private readonly List<(string Key, T Value)> _entries = []; // most recent first

    /// <summary>Returns the cached value or builds it. <paramref name="factory"/> runs outside the lock (loading is slow).</summary>
    public T GetOrLoad(string key, Func<T> factory)
    {
        lock (_gate)
        {
            if (Touch(key) is { } hit)
            {
                return hit;
            }
        }

        var created = factory();
        lock (_gate)
        {
            if (Touch(key) is { } raced)
            {
                created.Dispose(); // another thread loaded it meanwhile
                return raced;
            }

            _entries.Insert(0, (key, created));
            while (_entries.Count > capacity)
            {
                _entries[^1].Value.Dispose();
                _entries.RemoveAt(_entries.Count - 1);
            }

            return created;
        }
    }

    public IReadOnlyList<string> Keys
    {
        get
        {
            lock (_gate)
            {
                return [.. _entries.Select(e => e.Key)];
            }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            _entries.ForEach(e => e.Value.Dispose());
            _entries.Clear();
        }
    }

    private T? Touch(string key)
    {
        var index = _entries.FindIndex(e => e.Key == key);
        if (index < 0)
        {
            return null;
        }

        var entry = _entries[index];
        _entries.RemoveAt(index);
        _entries.Insert(0, entry);
        return entry.Value;
    }
}
