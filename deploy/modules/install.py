"""Install isolated native module runtimes on a Linux systemd host."""

import argparse
import hashlib
import json
import os
import platform
import pwd
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile

DEPLOY = Path(__file__).resolve().parents[1]
SEARX_BUNDLE = DEPLOY / "searxng" / "bundle" / "linux-amd64.tar.xz"
SEARX_BUNDLE_SHA256 = "850f58a5292b0dd811ba4016fbbc45b75a6edf3f81dba68ae1ae729495ccaf8a"
CRAWL = "unclecode/crawl4ai:0.9.2@sha256:bd36741e7bdd35ddc1a05d9183e1d6d8cefb61dd640d944a25d026b76e917690"
ENGINES = {
    "searxng": (
        None,
        "/usr/local/searxng",
        "/usr/sbin/python3",
        "/tmp/searx.sock /usr/local/searxng/.venv/bin/granian --uds /tmp/searx.sock --interface wsgi searx.webapp:app",
    ),
    "yacy": (
        "serveur-ia-native-yacy",
        "/opt/yacy_search_server",
        "/usr/bin/python3",
        "18090 /bin/sh /opt/yacy_search_server/startYACY.sh -f",
    ),
    "playwright": (
        "serveur-ia-native-playwright",
        "/",
        "/usr/bin/python3",
        "3000 /usr/bin/playwright-core run-server --host 127.0.0.1 --port 3000",
    ),
    "crawl4ai": (
        CRAWL,
        "/tmp",
        "/usr/local/bin/python3",
        "11235 /usr/local/bin/python3 /studio-extract.py",
    ),
    "qdrant": (
        "serveur-ia-native-qdrant",
        "/qdrant",
        "/usr/bin/python3",
        "6333 /qdrant/qdrant",
    ),
    "spiderfoot": (
        "serveur-ia-native-spiderfoot",
        "/home/spiderfoot",
        "/usr/local/bin/python3",
        "/tmp/spiderfoot.sock /opt/venv/bin/python /studio-spiderfoot.py",
    ),
}


def call(*args):
    return subprocess.check_output(args, text=True).strip()


def install_searxng(root):
    if platform.machine() != "x86_64":
        raise RuntimeError("The bundled SearXNG runtime requires Linux x86-64.")
    target = root / "images" / SEARX_BUNDLE_SHA256
    if target.is_dir():
        return target

    with SEARX_BUNDLE.open("rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != SEARX_BUNDLE_SHA256:
            raise RuntimeError("The bundled SearXNG runtime failed its SHA-256 check.")
        archive.seek(0)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp) / "root"
            stage.mkdir()
            # This pinned filesystem must preserve its ownership and root-relative symlinks.
            with tarfile.open(fileobj=archive, mode="r:xz") as bundle:
                bundle.extractall(stage, numeric_owner=True, filter="fully_trusted")
            stage.rename(target)
    return target


def install_image(engine, root):
    if engine == "searxng":
        return install_searxng(root)

    image = ENGINES[engine][0]
    if engine == "yacy":
        subprocess.run(
            ["docker", "build", "-t", image, "-f", str(DEPLOY / "modules/Dockerfile.yacy"), str(DEPLOY / "modules")],
            check=True,
        )
    elif engine == "qdrant":
        subprocess.run(
            [
                "docker",
                "build",
                "-t",
                image,
                "-f",
                str(DEPLOY / "modules/Dockerfile.qdrant"),
                str(DEPLOY / "modules"),
            ],
            check=True,
        )
    elif engine == "playwright":
        subprocess.run(
            ["docker", "build", "-t", image, str(DEPLOY / "playwright")], check=True
        )
    elif engine == "spiderfoot":
        subprocess.run(
            ["docker", "build", "-t", image, str(DEPLOY / "osint")], check=True
        )
    elif subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode:
        subprocess.run(["docker", "pull", image], check=True)
    current = call(
        "docker", "image", "inspect", "--format", "{{json .RootFS.Layers}}", image
    )
    digest = hashlib.sha256(current.encode()).hexdigest()
    target = root / "images" / digest
    if target.is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "root"
        stage.mkdir()
        container = call("docker", "create", image)
        try:
            with subprocess.Popen(
                ["docker", "export", container], stdout=subprocess.PIPE
            ) as stream:
                subprocess.run(
                    ["tar", "--extract", "--numeric-owner", "--directory", str(stage)],
                    stdin=stream.stdout,
                    check=True,
                )
                if stream.wait():
                    raise RuntimeError("incomplete engine filesystem")
        finally:
            subprocess.run(
                ["docker", "rm", "-v", container], check=True, stdout=subprocess.DEVNULL
            )
        stage.rename(target)
    return target


def install(engine, home, env):
    root = home / "module-runtimes"
    artifact = install_image(engine, root).resolve(strict=True)
    user = "sia-" + engine
    try:
        uid = pwd.getpwnam(user).pw_uid
    except KeyError:
        subprocess.run(
            [
                "useradd",
                "--system",
                "--no-create-home",
                "--shell",
                "/usr/sbin/nologin",
                user,
            ],
            check=True,
        )
        uid = pwd.getpwnam(user).pw_uid
    sockdir = root / "sockets" / engine
    io = sockdir / "io"
    state = root / "state" / engine
    egress = root / "browser-egress"
    for directory, owner in [(io, uid), (state, uid), (egress, 1000)]:
        directory.mkdir(parents=True, exist_ok=True)
        os.chown(directory, owner, 1000)
        os.chmod(directory, 0o770)
    conf = root / "config" / engine
    conf.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DEPLOY / "modules/worker.py", conf / "worker.py")
    unit = "serveur-ia-module-" + engine
    _, cwd, python, command = ENGINES[engine]
    binds = [
        f"BindReadOnlyPaths={conf}/worker.py:/studio-worker.py",
        f"BindPaths={io}:/run/studio-engine {state}:/state",
    ]
    engine_path = "/usr/local/bin:/usr/bin:/bin:/usr/sbin"
    if engine == "yacy":
        engine_path = "/opt/java/openjdk/bin:" + engine_path
    settings = [
        "HOME=/state",
        "PYTHONDONTWRITEBYTECODE=1",
        f"PATH={engine_path}",
    ]
    key = None
    if engine == "searxng":
        settings_text = (DEPLOY / "searxng/settings.yml").read_text()
        if env.get("SERVEURIA_SEARCH__YACYENABLED", "").lower() == "true":
            settings_text = settings_text.replace("  - name: yacy\n    inactive: true", "  - name: yacy\n    inactive: false", 1)
        # The worker can use a host-local proxy while the brain keeps its container-reachable address.
        tor = (env.get("SERVEURIA_SEARCH__SEARXNGTORPROXYURL") or env.get("SERVEURIA_SEARCH__TORPROXYURL") or "").strip()
        if tor:
            block = chr(10).join([
                '',
                '# Written by the installer from SERVEURIA_SEARCH__TORPROXYURL.',
                'outgoing:',
                '  proxies:',
                '    all://:',
                f'      - {json.dumps(tor)}',
                '  using_tor_proxy: true',
                # Tor circuits take longer to build than a direct connection: the engines get a wider window.
                '  extra_proxy_timeout: 10',
                '',
            ])
            settings_text += block
            if shutil.which("tor") is None:
                print(
                    "warning: tor is not installed; SearXNG engines will be unreachable. "
                    "Install the 'tor' package (apt install tor) and start the tor service.",
                    file=sys.stderr,
                )
        (conf / "settings.yml").write_text(settings_text)
        binds.append(
            f"BindReadOnlyPaths={conf}/settings.yml:/etc/searxng/settings.yml /etc/resolv.conf:/etc/resolv.conf"
        )
        settings.extend(
            [
                "SEARXNG_SETTINGS_PATH=/etc/searxng/settings.yml",
                "SEARXNG_DATA_PATH=/state",
                "GRANIAN_WORKERS=1",
            ]
        )
        key = ("SEARXNG_SECRET", env.get("SEARXNG_SECRET") or secrets.token_hex(32))
    if engine == "yacy":
        binds.extend([
            f"BindPaths={state}:/opt/yacy_search_server/DATA",
            "BindReadOnlyPaths=/etc/resolv.conf:/etc/resolv.conf",
        ])
        yacy_settings = state / "SETTINGS"
        yacy_settings.mkdir(mode=0o700, exist_ok=True)
        os.chown(yacy_settings, uid, 1000)
        yacy_conf = yacy_settings / "yacy.conf"
        if not yacy_conf.exists():
            with yacy_conf.open("x") as config:
                os.fchmod(config.fileno(), 0o600)
                os.fchown(config.fileno(), uid, 1000)
                config.write(
                    "allowDistributeIndex=false\n"
                    "allowReceiveIndex=false\n"
                    "allowReceiveIndex.search=false\n"
                    "browserPopUpTrigger=false\n"
                    "adminAccountForLocalhost=true\n"
                    f"adminAccountBase64MD5=MD5:{secrets.token_hex(16)}\n"
                )
        settings.extend([
            "JAVA_TOOL_OPTIONS=-XX:ActiveProcessorCount=4",
            "YACY_HOST=127.0.0.1",
            "YACY_PORT=18090",
            "YACY_SERVER_HTTPS=false",
            "YACY_UPNP_ENABLED=false",
            "YACY_CLUSTER_MODE=privatepeer",
        ])
    if engine == "playwright":
        binds.append(f"BindReadOnlyPaths={egress}:/run/studio-egress")
        settings.extend(["STUDIO_PROXY=1", "PLAYWRIGHT_BROWSERS_PATH=/ms-playwright"])
    if engine == "crawl4ai":
        shutil.copyfile(DEPLOY / "osint/extract.py", conf / "extract.py")
        binds.append(f"BindReadOnlyPaths={conf}/extract.py:/studio-extract.py")
    if engine == "spiderfoot":
        shutil.copyfile(DEPLOY / "modules/spiderfoot.py", conf / "entry.py")
        binds.append(
            f"BindReadOnlyPaths={conf}/entry.py:/studio-spiderfoot.py /etc/resolv.conf:/etc/resolv.conf"
        )
        binds.extend(
            [
                "IPAddressDeny=localhost link-local 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10 fc00::/7",
                "IPAddressAllow=127.0.0.53/32",
            ]
        )
        settings.extend(
            [
                "SPIDERFOOT_DATA=/state",
                "SPIDERFOOT_LOGS=/state/log",
                "SPIDERFOOT_CACHE=/state/cache",
            ]
        )
    if engine == "qdrant":
        if not env.get("SERVEURIA_QDRANT_KEY"):
            raise ValueError("SERVEURIA_QDRANT_KEY is required")
        key = ("QDRANT__SERVICE__API_KEY", env["SERVEURIA_QDRANT_KEY"])
        settings.extend(
            [
                "QDRANT__STORAGE__STORAGE_PATH=/state/storage",
                "QDRANT__STORAGE__SNAPSHOTS_PATH=/state/snapshots",
                "QDRANT__AUDIT__DIR=/state/storage/audit",
                "QDRANT__SERVICE__HOST=127.0.0.1",
                "QDRANT__TELEMETRY_DISABLED=true",
            ]
        )
    if key:
        if not re.fullmatch(r"[A-Za-z0-9_+=/.-]+", key[1]):
            raise ValueError("Unsupported environment-file key encoding")
        secret = conf / "worker.env"
        with tempfile.NamedTemporaryFile(mode="w", dir=conf, delete=False) as f:
            f.write(f"{key[0]}={key[1]}\n")
        os.replace(f.name, secret)
        binds.append(f"EnvironmentFile={secret}")
    units = Path("/etc/systemd/system")
    (units / (unit + ".socket")).write_text(f"""[Unit]
Description=Studio IA {engine} control socket
[Socket]
ListenStream={sockdir}/control.sock
SocketUser=1000
SocketMode=0600
Accept=yes
MaxConnections=1
RemoveOnStop=true
[Install]
WantedBy=sockets.target
""")
    (units / (unit + "@.service")).write_text(
        f"""[Unit]
Description=Studio IA {engine} module process
[Service]
User={user}
Group=1000
RootDirectory={artifact}
WorkingDirectory={cwd}
StandardInput=socket
StandardOutput=journal
StandardError=journal
PrivateNetwork={"no" if engine in ("searxng", "yacy", "spiderfoot") else "yes"}
PrivateDevices=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome={"no" if engine == "spiderfoot" else "yes"}
MountAPIVFS=yes
NoNewPrivileges=yes
CapabilityBoundingSet=
MemoryMax={"2G" if engine in ("playwright", "yacy") else "1G"}
TasksMax=512
UMask=0007
KillMode=control-group
TimeoutStopSec=30
Environment={" ".join(settings)}
"""
        + "\n".join(binds)
        + f"\nExecStart={python} /studio-worker.py {command}\n"
    )
    subprocess.run(["systemctl", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "enable", "--now", unit + ".socket"], check=True)


if __name__ == "__main__":
    # Systemd's unprivileged worker needs to traverse the installed filesystem. Secret files have their own 0600 mode.
    os.umask(0o022)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path)
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("engines", nargs="+", choices=ENGINES)
    args = parser.parse_args()
    home = args.home.resolve(strict=True)
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(home)):
        parser.error("Use a service directory without whitespace or systemd specifiers")
    env = dict(
        line.split("=", 1)
        for line in args.env_file.read_text().splitlines()
        if "=" in line and not line.startswith("#")
    )
    for name in args.engines:
        install(name, home, env)
