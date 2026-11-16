# serveur-ia

One system that receives AI requests (text, audio, studio, search) and runs them on the GPUs of a single host. A C# Brain schedules the work; out-of-process Engines execute the models over gRPC.

**Status: pre-alpha.** Only the repository foundations exist; nothing is usable yet.

See [`docs/`](docs/) for the implementation plan and architecture decisions, and [`GLOSSARY.md`](GLOSSARY.md) for the vocabulary.

License: MIT.
