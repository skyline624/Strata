# Image for scripts/gpu-smoke.sh: .NET 10 SDK + ffmpeg on top of the CUDA 12 / cuDNN 9 runtime that ONNX Runtime 1.23 needs.
# It also serves as the reference runtime image of the engine (dotnet ServeurIa.Engines.Voice.dll needs ffmpeg and CUDA 12 + cuDNN 9).
FROM nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive DOTNET_ROOT=/usr/share/dotnet DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 PATH=$PATH:/usr/share/dotnet
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates libicu74 git procps python3.12-venv \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh \
 && bash /tmp/dotnet-install.sh --channel 10.0 --install-dir /usr/share/dotnet \
 && rm /tmp/dotnet-install.sh
COPY ServeurIa.Engines.Voice/Tts/requirements.txt /tmp/qwen-requirements.txt
RUN python3.12 -m venv /opt/qwen-tts \
 && /opt/qwen-tts/bin/pip install --no-cache-dir -r /tmp/qwen-requirements.txt
ENV VOICE_PYTHON_PATH=/opt/qwen-tts/bin/python
