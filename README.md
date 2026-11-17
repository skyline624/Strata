# serveur-ia

One system that receives AI requests (text, audio, studio, search) and runs them on the GPUs of a single host. A C# Brain schedules the work; out-of-process Engines execute the models over gRPC.

**Status: pre-alpha.** The LLM and Audio modules, the console and MCP work; the Studio and Search modules do not exist yet. The OSINT module (SpiderFoot, off by default) is in: [OSINT guide](docs/guide/osint.md).

Install with Docker: [quick start](docs/guide/quickstart.md), [hardware](docs/guide/hardware.md), [security](docs/guide/security.md), [backup](docs/guide/backup.md), [model licences](docs/guide/licenses.md), [OSINT](docs/guide/osint.md).

See [`docs/`](docs/) for the implementation plan and architecture decisions, and [`GLOSSARY.md`](GLOSSARY.md) for the vocabulary.

License: MIT.
