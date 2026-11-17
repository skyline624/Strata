# SpiderFoot 4.0.0 (MIT, github.com/smicallef/spiderfoot) for the OSINT module of serveur-ia.
# The upstream image is on Alpine 3.12 and Python 3.8 (both end of life); this one builds the pinned source on a maintained base.
# The source tarball is checked against its SHA-256: a changed or different archive fails the build.
#   docker build -t serveur-ia-spiderfoot:4.0.0 deploy/osint
FROM python:3.12-slim-bookworm AS build
ARG SPIDERFOOT_TAG=v4.0
ARG SPIDERFOOT_SHA256=8b5dac6b846ae854f85243839e3a16c7412cdfbb87b2c3689829a5e40d3ccf4e
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates build-essential swig libxml2-dev libxslt1-dev libffi-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN curl -fsSL -o spiderfoot.tar.gz "https://github.com/smicallef/spiderfoot/archive/refs/tags/${SPIDERFOOT_TAG}.tar.gz" \
    && echo "${SPIDERFOOT_SHA256}  spiderfoot.tar.gz" | sha256sum -c - \
    && tar -xzf spiderfoot.tar.gz --strip-components=1 \
    && rm spiderfoot.tar.gz
COPY requirements.txt /requirements.txt
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r /requirements.txt
COPY dump-modules.py /dump-modules.py
RUN /opt/venv/bin/python /dump-modules.py

FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.title="serveur-ia SpiderFoot" \
      org.opencontainers.image.description="SpiderFoot 4.0.0 (MIT) for the serveur-ia OSINT module" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/smicallef/spiderfoot"
RUN apt-get update && apt-get install -y --no-install-recommends libxml2 libxslt1.1 && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --home-dir /home/spiderfoot spiderfoot \
    && mkdir -p /var/lib/spiderfoot && chown spiderfoot:spiderfoot /var/lib/spiderfoot
ENV SPIDERFOOT_DATA=/var/lib/spiderfoot \
    SPIDERFOOT_LOGS=/var/lib/spiderfoot/log \
    SPIDERFOOT_CACHE=/var/lib/spiderfoot/cache \
    PYTHONDONTWRITEBYTECODE=1
COPY --from=build /opt/venv /opt/venv
COPY --from=build --chown=spiderfoot:spiderfoot /src /home/spiderfoot
USER spiderfoot
WORKDIR /home/spiderfoot
EXPOSE 5001
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD ["/opt/venv/bin/python", "-c", "import urllib.request,sys; sys.exit(0 if b'SUCCESS' in urllib.request.urlopen('http://127.0.0.1:5001/ping', timeout=4).read() else 1)"]
ENTRYPOINT ["/opt/venv/bin/python", "sf.py"]
CMD ["-l", "0.0.0.0:5001"]
