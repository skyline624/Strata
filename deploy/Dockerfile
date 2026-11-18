# syntax=docker/dockerfile:1
# The brain, the compiled console and what the engines need to run. The engines themselves are not in the image:
# the brain installs them into /engines from release artifacts (deploy/engines/build-artifact-*.sh).
# Build from the repository root:  docker build -f deploy/Dockerfile -t serveur-ia .

# ---- console
FROM node:24-bookworm-slim AS web
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# ---- brain
FROM mcr.microsoft.com/dotnet/sdk:10.0 AS brain
WORKDIR /src
COPY global.json Directory.Build.props Directory.Packages.props ServeurIa.slnx ./
COPY protos protos
COPY src src
COPY modules modules
RUN dotnet publish src/ServeurIa.Brain -c Release -r linux-x64 --self-contained false -o /out/app
# Engine manifests ship with the brain, so it knows what to install and which models to fetch.
RUN set -eu; mkdir -p /out/app/manifests; \
    for f in $(find modules -name engine.yaml -not -path '*/bin/*' -not -path '*/obj/*'); do \
      id=$(sed -n 's/^id: *//p' "$f" | head -n 1); \
      mkdir -p "/out/app/manifests/$id"; cp "$f" "/out/app/manifests/$id/engine.yaml"; \
    done

# ---- Python engine SDK, installed into the virtual environment of each Python engine
FROM python:3.12-slim-bookworm AS sdk
COPY engines/python-sdk /src/python-sdk
RUN pip wheel --no-deps -w /wheels /src/python-sdk

# ---- runtime: CUDA 12 + cuDNN 9 for the voice engine, ASP.NET Core for the brain and C# engines
FROM nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04
ARG ASPNET_VERSION=10.0.15
ENV DEBIAN_FRONTEND=noninteractive \
    DOTNET_ROOT=/usr/share/dotnet \
    DOTNET_CLI_TELEMETRY_OPTOUT=1 \
    DOTNET_NOLOGO=1 \
    PATH=/usr/share/dotnet:$PATH

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg libicu74 python3.12 python3.12-venv python3.12-dev gcc \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh \
 && bash /tmp/dotnet-install.sh --runtime aspnetcore --version "$ASPNET_VERSION" --install-dir /usr/share/dotnet \
 && rm /tmp/dotnet-install.sh

# uid 1000 is also the first user of most hosts, so bind-mounted folders are writable without a chown.
RUN userdel -r ubuntu 2>/dev/null || true; \
    useradd --uid 1000 --create-home --shell /usr/sbin/nologin sia \
 && mkdir -p /data /models /engines /import \
 && chown sia:sia /data /models /engines /import

COPY --from=brain /out/app /opt/serveur-ia/app
# The NuGet driver ships owner-only execution; the brain runs as sia.
RUN chmod 755 /opt/serveur-ia/app/.playwright/node/linux-x64/node
COPY --from=web /src/web/dist /opt/serveur-ia/app/wwwroot
COPY --from=sdk /wheels /opt/serveur-ia/app/sdk

COPY modules/audio/engines/voice/ServeurIa.Engines.Voice/Tts/requirements.txt /tmp/qwen-tts-requirements.txt
RUN python3.12 -m venv /opt/qwen-tts \
 && /opt/qwen-tts/bin/pip install --no-cache-dir -r /tmp/qwen-tts-requirements.txt \
 && rm /tmp/qwen-tts-requirements.txt

ENV SERVEURIA_DATADIR=/data \
    SERVEURIA_MODELSDIR=/models \
    SERVEURIA_ENGINESDIR=/engines \
    SERVEURIA_HTTPPORT=8080 \
    SERVEURIA_HTTPSPORT=8443 \
    VOICE_PYTHON_PATH=/opt/qwen-tts/bin/python

USER sia
WORKDIR /opt/serveur-ia/app
RUN .playwright/node/linux-x64/node --version
VOLUME ["/data", "/models", "/engines"]
EXPOSE 8080 8443
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["dotnet", "ServeurIa.Brain.dll"]
