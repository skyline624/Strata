#!/usr/bin/env bash
# Configure boot ordering for a host Tor proxy bound to a Docker bridge.
set -euo pipefail

if [ "$#" -ne 1 ] || [ "$(id -u)" -ne 0 ]; then
  echo "Usage: sudo bash $0 DOCKER_GATEWAY_IPV4" >&2
  exit 2
fi

gateway=$(python3 -c 'from ipaddress import IPv4Address; import sys; print(IPv4Address(sys.argv[1]))' "$1")
tmp=$(mktemp)
trap 'rm -f -- "$tmp"' EXIT

cat > "$tmp" <<EOF
[Unit]
Wants=docker.service
After=docker.service

[Service]
# The container uses this bridge address to reach the SOCKS proxy.
ExecStartPre=/bin/sh -ec 'until /usr/sbin/ip -o -4 address show to $gateway/32 | /usr/bin/grep -q .; do /usr/bin/sleep 1; done'
RestartSec=5s
EOF

install -D -o root -g root -m 0644 "$tmp" /etc/systemd/system/tor@default.service.d/20-serveur-ia-docker.conf
systemctl daemon-reload
