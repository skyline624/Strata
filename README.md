# serveur-ia

One system that receives AI requests (text, audio, studio, search) and runs them on the GPUs of a single host. A C# Brain schedules the work; out-of-process Engines execute the models over gRPC.

**Status: pre-alpha.** LLM, Audio, Video, Image, Music and Search are implemented, with a shared console and MCP. The OSINT console is a navigable preview with simulated data (`/mockups/osint.html`); its SpiderFoot backend is documented in the [OSINT guide](docs/guide/osint.md).

Install with Docker: [quick start](docs/guide/quickstart.md), [hardware](docs/guide/hardware.md), [security](docs/guide/security.md), [backup](docs/guide/backup.md), [web search](docs/guide/search.md), [model licences](docs/guide/licenses.md).

See [`docs/`](docs/) for the implementation plan and architecture decisions, and [`GLOSSARY.md`](GLOSSARY.md) for the vocabulary.

License: MIT.
