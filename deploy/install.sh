#!/usr/bin/env bash
# One-step setup of the fast realtime server for the current user (no root needed):
#   * a Python environment with the few packages the server needs
#   * a settings file at ~/.config/dh-live/config.env (fill in your API address and models)
#   * an HTTPS certificate for this machine's addresses (see deploy/make_cert.sh)
#   * a systemd user service, dh-live, that keeps the server running and starts it at boot
# Run it again after an update: it keeps your settings and certificates.
#
# Optional environment variables:
#   DH_VENV        Python environment folder   (default ~/.local/share/dh-live/venv)
#   DH_PYTHON      Python version for uv       (default 3.12)
#   DH_PORT        HTTPS port                  (default 8888)
#   DH_LOCAL_PORT  plain HTTP port on 127.0.0.1 only, 0 = off (default 8889)
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA=${XDG_DATA_HOME:-$HOME/.local/share}
CONFIG_HOME=${XDG_CONFIG_HOME:-$HOME/.config}
VENV=${DH_VENV:-$DATA/dh-live/venv}
CONF=$CONFIG_HOME/dh-live
PORT=${DH_PORT:-8888}
LOCAL_PORT=${DH_LOCAL_PORT:-8889}
UNIT_DIR=$CONFIG_HOME/systemd/user
UNIT=dh-live.service

say() { printf '\n== %s\n' "$*"; }

say "Python environment: $VENV"
UV=$(command -v uv || true)
if [ -z "$UV" ] && [ -x "$HOME/.local/bin/uv" ]; then
    UV=$HOME/.local/bin/uv
fi
if [ ! -x "$VENV/bin/python" ]; then
    mkdir -p "$(dirname "$VENV")"
    if [ -n "$UV" ]; then
        "$UV" venv --python "${DH_PYTHON:-3.12}" "$VENV"
    else
        python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
            || { echo "needs Python 3.10 or newer (or install uv)" >&2; exit 1; }
        python3 -m venv "$VENV"
    fi
fi
if [ -n "$UV" ]; then
    "$UV" pip install --quiet --python "$VENV/bin/python" -r "$REPO/deploy/requirements_fast.txt"
else
    "$VENV/bin/python" -m pip install --quiet --upgrade pip
    "$VENV/bin/python" -m pip install --quiet -r "$REPO/deploy/requirements_fast.txt"
fi

say "Settings: $CONF/config.env"
mkdir -p "$CONF"
chmod 700 "$CONF"
NEW_CONFIG=0
if [ ! -f "$CONF/config.env" ]; then
    install -m 600 "$REPO/deploy/config.example.env" "$CONF/config.env"
    NEW_CONFIG=1
    echo "created it from deploy/config.example.env"
else
    echo "kept your existing settings"
fi

say "HTTPS certificate: $CONF/tls"
if [ ! -s "$CONF/tls/server.crt" ] || [ ! -s "$CONF/tls/server.key" ]; then
    names=()
    for ip in $(hostname -I 2>/dev/null || true); do
        names+=("$ip")
    done
    names+=("$(hostname).local")
    "$REPO/deploy/make_cert.sh" "$CONF/tls" "${names[@]}"
else
    echo "kept the existing certificate (run deploy/make_cert.sh to renew it or add addresses)"
fi

say "Service: $UNIT_DIR/$UNIT"
mkdir -p "$UNIT_DIR"
cat > "$UNIT_DIR/$UNIT" <<EOF
[Unit]
Description=DH_live digital human (fast realtime server)

[Service]
Type=exec
WorkingDirectory=$REPO
EnvironmentFile=$CONF/config.env
Environment=PYTHONUNBUFFERED=1
ExecStart="$VENV/bin/python" "$REPO/web_demo/server_fast.py" --port $PORT --cert "$CONF/tls/server.crt" --key "$CONF/tls/server.key" --local-http-port $LOCAL_PORT
Restart=always
RestartSec=2
NoNewPrivileges=yes

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --quiet "$UNIT"
systemctl --user restart "$UNIT"

check='import ssl, sys, urllib.request
ctx = ssl.create_default_context(cafile=sys.argv[1])
urllib.request.urlopen(sys.argv[2], context=ctx, timeout=2).read()'
ok=0
for _ in $(seq 1 30); do
    if "$VENV/bin/python" -I -c "$check" "$CONF/tls/ca.crt" "https://localhost:$PORT/api/health" >/dev/null 2>&1; then
        ok=1
        break
    fi
    sleep 0.5
done
if [ "$ok" = 1 ]; then
    echo "the server is running"
else
    echo "the server did not answer yet; see: journalctl --user -u dh-live -e" >&2
fi

if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || true)" != "yes" ]; then
    echo
    echo "To start it at boot without logging in, run once: sudo loginctl enable-linger $USER"
fi
if [ "$NEW_CONFIG" = 1 ]; then
    echo
    echo "Next: fill in $CONF/config.env (API address, key file, models),"
    echo "then run: systemctl --user restart dh-live"
fi
echo
echo "Open one of these in a browser (a firewall may need port $PORT open):"
for ip in $(hostname -I 2>/dev/null || true); do
    case "$ip" in
        *:*) ;;
        *) echo "  https://$ip:$PORT/" ;;
    esac
done
echo "Devices trust the address after installing https://<address>:$PORT/ca.crt (see deploy/README_FAST.md)."
