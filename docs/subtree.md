# Strata and Maya subtrees

Both engines live in this repository as squashed `git subtree` imports (decision: [ADR 0003](adr/0003-strata-et-maya-integres-sans-vllm.md)).

| Prefix | Upstream | Imported commit |
|---|---|---|
| `modules/llm/engines/strata` | `https://github.com/Niko1221/Strata.git` | `146df3c468739147f520ac3816de806f71232571` |
| `modules/llm/engines/maya` | `https://github.com/mw00/project-maya.git` | `22fc101f2c109b7e7174c975ff3c2d8e9ce0a867` |

A second commit after each import removes heavy folders that are not needed to build or serve: `bench/`, `ref/`, `apps/` (Strata), `docs/media`, `docs/terminal-previews`, Maya synthetic dumps and wheels. After a pull, delete them again (`git rm -r`) if they come back.

## Local patches

Everything local is marked `serveur-ia patch` or lives in a separate file, to keep pulls easy:

- `serve/grpc_adapter.py` in each engine (new file, no conflict).
- A hook `on_service_ready` in each `serve/server.py` (`main()`): a few lines, marked `# serveur-ia patch`.
- `engine.yaml` in each engine directory (new file).

## Updating

```sh
git subtree pull --prefix=modules/llm/engines/strata https://github.com/Niko1221/Strata.git <ref> --squash
git subtree pull --prefix=modules/llm/engines/maya   https://github.com/mw00/project-maya.git <ref> --squash
```

`<ref>` is a branch, tag or full commit hash. Then:

1. Resolve conflicts in `serve/server.py` (keep the `serveur-ia patch` blocks).
2. Re-delete the heavy folders listed above.
3. Update the commit hashes in this file and in `docs/references.md`.
4. Run the adapter tests (see below).

If a commit is not reachable by `subtree` (not a branch tip), fetch it first: `git fetch <url> <sha>` then `git subtree pull --prefix=... <url> <sha> --squash` works the same way with GitHub. Otherwise use `git subtree merge --prefix=... FETCH_HEAD --squash`.

## Engine venv and adapters

Each engine runs from its own venv (`runtime.kind: python-venv`, `{engineDir}/.venv`). The adapter needs `grpcio` and the repository SDK there (the SDK pulls `grpcio` and `protobuf`):

```sh
cd modules/llm/engines/strata            # or maya
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -e ../../../../engines/python-sdk   # Maya: see the comment in maya/engine.yaml
```

The launch command is `python -m serve.grpc_adapter --socket S --config <json template> --models-dir D --data-dir D`. The template's `{engineDir}`, `{modelsDir}` and `{dataDir}` are expanded into `<dataDir>/config/<engine-id>.json`, and `"gpu"` indices are mapped through `CUDA_VISIBLE_DEVICES`. Extra arguments reach the engine's `serve/server.py` unchanged (`--engine mock` for tests).

## Adapter tests

No GPU needed (the engines' mock engine), Unix sockets required (Linux, WSL or Docker):

```sh
pip install -r modules/llm/engines/strata/requirements.txt -e engines/python-sdk pytest
pytest engines/python-sdk/tests modules/llm/engines/tests
```
