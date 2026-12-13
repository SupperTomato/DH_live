#!/usr/bin/env bash
# Makes a small private certificate authority (CA) and an HTTPS certificate for this server.
# Browsers only allow the microphone on HTTPS pages. A phone or laptop trusts the server once
# it installs the CA's public certificate, which the server offers at /ca.crt.
#
# Usage: make_cert.sh DIR [ADDRESS ...]
#   DIR       where the files go (kept private to your user)
#   ADDRESS   an IP address or host name the server is reached at, like 192.168.1.20 or
#             myhost.local; localhost and 127.0.0.1 are always included
#
# Running it again keeps the CA, so devices that already trust it keep working, and issues a
# fresh server certificate for the addresses given. The server certificate lasts 820 days
# (Apple devices refuse longer ones); run this again before then and restart the server.
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 DIR [ADDRESS ...]" >&2
    exit 2
fi
command -v openssl >/dev/null || { echo "openssl is not installed" >&2; exit 1; }

DIR=$1
shift
umask 077
mkdir -p "$DIR"
cd "$DIR"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

SAN="DNS:localhost,IP:127.0.0.1"
for name in "$@"; do
    case "$name" in
        localhost|127.0.0.1|"") continue ;;
    esac
    if [[ $name =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ || $name == *:* ]]; then
        SAN+=",IP:$name"
    elif [[ $name =~ ^[A-Za-z0-9.-]+$ ]]; then
        SAN+=",DNS:$name"
    else
        echo "skipping unusual address: $name" >&2
    fi
done

if [ ! -s ca.key ] || [ ! -s ca.crt ]; then
    cat > "$TMP/ca.cnf" <<EOF
[req]
distinguished_name = dn
prompt = no
[dn]
CN = DH_live local CA $(openssl rand -hex 3)
[v3_ca]
basicConstraints = critical, CA:TRUE, pathlen:0
keyUsage = critical, keyCertSign, cRLSign
subjectKeyIdentifier = hash
EOF
    openssl ecparam -name prime256v1 -genkey -noout -out ca.key
    openssl req -x509 -new -key ca.key -sha256 -days 3650 \
        -config "$TMP/ca.cnf" -extensions v3_ca -out ca.crt
    echo "made a new certificate authority: $DIR/ca.crt"
fi

cat > "$TMP/server.cnf" <<EOF
[req]
distinguished_name = dn
prompt = no
[dn]
CN = DH_live server
[v3_server]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature
extendedKeyUsage = serverAuth
subjectAltName = $SAN
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always
EOF
openssl ecparam -name prime256v1 -genkey -noout -out "$TMP/server.key"
openssl req -new -key "$TMP/server.key" -config "$TMP/server.cnf" -out "$TMP/server.csr"
openssl x509 -req -in "$TMP/server.csr" -CA ca.crt -CAkey ca.key \
    -set_serial "0x$(openssl rand -hex 15)" -days 820 -sha256 \
    -extfile "$TMP/server.cnf" -extensions v3_server -out "$TMP/server.crt"
openssl verify -CAfile ca.crt "$TMP/server.crt" >/dev/null
mv -f "$TMP/server.key" server.key
mv -f "$TMP/server.crt" server.crt
chmod 600 ca.key server.key
chmod 644 ca.crt server.crt

echo "server certificate: $DIR/server.crt"
echo "  addresses: $SAN"
echo "  $(openssl x509 -in server.crt -noout -enddate)"
echo "CA fingerprint (compare it when a device installs ca.crt):"
echo "  $(openssl x509 -in ca.crt -noout -fingerprint -sha256)"
