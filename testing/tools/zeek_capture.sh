#!/bin/sh
set -eu

mkdir -p /zeek-logs
cd /zeek-logs

iface="${ZEEK_INTERFACE:-}"

if [ -z "$iface" ]; then
    iface="$(
        awk -F: '
            /^[[:space:]]*br-/ {
                name = $1
                stats = $2
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", name)
                gsub(/^[[:space:]]+/, "", stats)
                split(stats, fields, /[[:space:]]+/)
                if ((fields[1] + fields[9]) > 0) {
                    print name
                    exit
                }
            }
        ' /proc/net/dev
    )"
fi

if [ -z "$iface" ]; then
    iface="$(awk -F: '/^[[:space:]]*docker0:/ { gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1); print $1; exit }' /proc/net/dev)"
fi

if [ -z "$iface" ]; then
    iface="$(awk -F: '/^[[:space:]]*eth0:/ { gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1); print $1; exit }' /proc/net/dev)"
fi

if [ -z "$iface" ]; then
    echo "No capture interface found. Visible interfaces:"
    cat /proc/net/dev
    exit 1
fi

echo "Zeek capturing on interface: $iface"

if [ "${ZEEK_DRY_RUN:-0}" = "1" ]; then
    echo "Dry run only; Zeek was not started."
    exit 0
fi

exec zeek -C -i "$iface"
