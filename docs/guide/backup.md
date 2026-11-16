# Backup and restore

## What to keep

| Folder (host side, `SERVEURIA_HOME`) | Container | Content | Back it up? |
|---|---|---|---|
| `data/` | `/data` | `serveur-ia.db` (accounts, keys, conversations, transcriptions, persons, voices, tasks, settings), uploaded media, `tls/` (certificate and key), `run/` | **Yes**. This is your installation |
| `models/` | `/models` | Downloaded models (and links to imported ones) | No: it can be fetched again. Imported weights are yours: keep them where they are |
| `engines/` | `/engines` | Installed engines with their Python environments | No: install them again from the artifacts |
| `.env`, `compose.yaml` | | Your settings (no secret unless you added `HF_TOKEN`) | Yes |

The database runs in WAL mode: `serveur-ia.db`, `serveur-ia.db-wal` and `serveur-ia.db-shm` belong together. Never copy
`serveur-ia.db` alone while the brain runs.

## Backup

Stop the brain (a few seconds; running tasks are marked failed and can be started again), copy, start:

```sh
cd deploy
docker compose stop
tar -C "$SERVEURIA_HOME" -czf "serveur-ia-data-$(date +%F).tar.gz" data
cp .env "env-$(date +%F).bak"
docker compose start
```

The administration also exports the configuration (profiles, enabled modules) as YAML without stopping anything:
`GET /api/config/export` with an admin session or key. `POST /api/config/import` restores it. That file does not hold
accounts, keys or history.

## Restore

On the same machine or a new one, with the same image tag or a newer one:

```sh
deploy/install.sh --check-only
mkdir -p "$SERVEURIA_HOME" && tar -C "$SERVEURIA_HOME" -xzf serveur-ia-data-2026-11-16.tar.gz
sudo chown -R 1000:1000 "$SERVEURIA_HOME"/data
docker compose up -d
```

Then, in the console, reinstall the engines you use (Setup or `POST /api/engines/{id}/install`) and import or download the
models again: the database remembers which models were ready, but the files are not in the backup. The TLS certificate
comes back with `data/tls`; delete that folder to get a new one.

Older databases are migrated forward at start. Do not start an older image on a database that a newer one has migrated.

## Weights you imported

Imported models are never copied: `models/<model id>/...` holds links to the original files. Keep the originals where
they are, and mount their folder on the same path (read only) after a restore, then import again.
