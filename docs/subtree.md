# Maya subtree

Maya lives in this repository as a squashed `git subtree` import (decision: [ADR 0003](adr/0003-strata-et-maya-integres-sans-vllm.md)).

| Prefix | Source | Imported commit |
|---|---|---|
| `modules/llm/engines/maya` | `https://github.com/skyline624/project-maya.git` (branch `drama3`) | `0e53db515da995df0c075e0ffb069b950db1adf4` (v1.1.86) |

The imported directory is the complete, tested fork tree (`8bdf6db316061097586aafb67c4d85346dba85e6`). It includes the serveur-ia adapter and engine configuration. The original upstream is `https://github.com/mw00/project-maya.git`; the previous import was `22fc101f2c109b7e7174c975ff3c2d8e9ce0a867` (v1.1.56).

## Updating

```sh
git subtree pull --prefix=modules/llm/engines/maya https://github.com/skyline624/project-maya.git <ref> --squash
```

Resolve conflicts against the intended fork revision, update the commit hashes here and in `docs/references.md`, and run the adapter tests below. When an exact tested tree is required, compare `git rev-parse HEAD:modules/llm/engines/maya` with `git rev-parse <ref>^{tree}` after committing.

## Engine venv and adapters

Each engine runs from its own venv (`runtime.kind: python-venv`, `{engineDir}/.venv`). The adapter needs `grpcio` and the repository SDK there (the SDK pulls `grpcio` and `protobuf`):

```sh
cd modules/llm/engines/maya
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -e ../../../../engines/python-sdk   # Maya: see the comment in maya/engine.yaml
```

The launch command is `python -m serve.grpc_adapter --socket S --config <json template> --models-dir D --data-dir D`. The template's `{engineDir}`, `{modelsDir}` and `{dataDir}` are expanded into `<dataDir>/config/<engine-id>.json`, and `"gpu"` indices are mapped through `CUDA_VISIBLE_DEVICES`. Extra arguments reach the engine's `serve/server.py` unchanged (`--engine mock` for tests).

## Adapter tests

No GPU needed (the engines' mock engine), Unix sockets required (Linux, WSL or Docker):

```sh
pip install -r modules/llm/engines/maya/requirements.txt -e engines/python-sdk pytest
pytest engines/python-sdk/tests modules/llm/engines/tests
```
