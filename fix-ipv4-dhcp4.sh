#!/bin/bash
# fix-ipv4-dhcp4.sh — restore host IPv4 by enabling DHCPv4 on the cabled-in port.
#
# Why (diagnosed 2026-10-16, see SYSTEM-SPEC.md banner):
#   * `ping 8.8.8.8` -> "Network is unreachable": the host has NO IPv4 address and no
#     IPv4 default route in any table.
#   * The LAN cable is in enp66s0f0np0 (port 3 of the USW-Flex-2.5G-8, 192.168.1.x LAN),
#     but the netplan config gives that port IPv6-only (DHCPv6 + SLAAC). The running
#     networkd has never acquired a DHCPv4 lease on it.
#   * The other 10G port, enp66s0f1np1, is the one with the DHCPv4 config — but its
#     link is down (no cable). IPv4 died with its link at 17:19.
#   * IPv6 works end-to-end (DNS + HTTPS 200); Tailscale works over IPv6.
#
# What this script does (no changes to the installer config file):
#   1. Backs up /etc/netplan/00-installer-config.yaml to /var/tmp (dated).
#   2. Adds /etc/netplan/20-dhcp4-enp66s0f0np0.yaml containing only `dhcp4: true`
#      for that interface. Netplan merges files by sorted name — properties on the
#      same interface are combined, and on a key conflict the later file wins — so
#      this override is safe regardless of what the base file says.
#   3. `netplan apply` (non-disruptive on the networkd backend; no link bounce).
#   4. Waits for the lease, then verifies: v4 address on the port, default v4 route,
#      and `ping 8.8.8.8`.
#
# Usage:
#   bash fix-ipv4-dhcp4.sh            # apply + verify  (sudo password once)
#   bash fix-ipv4-dhcp4.sh --status   # just show where the host stands; no changes
#   bash fix-ipv4-dhcp4.sh --rollback # remove the override file, re-apply, show status
#
# Reversible: rollback = `sudo rm /etc/netplan/20-dhcp4-enp66s0f0np0.yaml && sudo netplan apply`
set -u
IFACE="${IFACE:-enp66s0f0np0}"
OVERRIDE="/etc/netplan/20-dhcp4-${IFACE}.yaml"
BASE="/etc/netplan/00-installer-config.yaml"

log(){ echo "[fix-ipv4] $*"; }
die(){ log "ERROR: $*"; exit 1; }

# --- privileged command helper -------------------------------------------
# Run as praneet: prompts for the sudo password once; as root: no-op.
SUDO="sudo"
[ "$(id -u)" = "0" ] && SUDO=""
need_root(){
  if [ -n "$SUDO" ]; then
    $SUDO -v || die "sudo not available/authorized — re-run with the password"
  fi
}
root(){ if [ -n "$SUDO" ]; then $SUDO "$@"; else "$@"; fi; }

# --- status ---------------------------------------------------------------
show_status(){
  log "=== current state ==="
  local v4
  v4="$(ip -4 -o addr show "$IFACE" 2>/dev/null | grep -o 'inet [0-9.]*' || true)"
  if [ -n "$v4" ]; then log "  $IFACE IPv4: $v4"; else log "  $IFACE IPv4: <none>"; fi
  log "  $IFACE carrier: $(cat /sys/class/net/$IFACE/carrier 2>/dev/null)"
  local dflt
  dflt="$(ip -4 route show default 2>/dev/null || true)"
  if [ -n "$dflt" ]; then log "  v4 default route: $dflt"; else log "  v4 default route: <none>"; fi
  if test -e "$OVERRIDE"; then log "  override file: $OVERRIDE (present)"; else log "  override file: $OVERRIDE (absent)"; fi
}

wait_for_v4(){
  local deadline=$(( $(date +%s) + 30 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if ip -4 -o addr show "$IFACE" 2>/dev/null | grep -q 'inet '; then return 0; fi
    sleep 2
  done
  return 1
}

verify(){
  log "=== verify ==="
  if ip -4 -o addr show "$IFACE" | grep -q 'inet '; then
    log "  PASS: $IFACE has $(ip -4 -o addr show "$IFACE" | grep -o 'inet [0-9.]*' | head -1)"
  else
    log "  FAIL: no IPv4 address on $IFACE after netplan apply"; return 1
  fi
  local dflt
  dflt="$(ip -4 route show default || true)"
  [ -n "$dflt" ] && log "  PASS: default route: $dflt" || { log "  FAIL: still no v4 default route"; return 1; }
  if ping -c 3 -W 2 8.8.8.8 >/dev/null 2>&1; then
    log "  PASS: ping 8.8.8.8 works"
  else
    log "  WARN: IPv4 up but ping 8.8.8.8 still fails (router/egress problem, not this fix)"
  fi
  return 0
}

# --- actions --------------------------------------------------------------
action_status(){ show_status; exit 0; }

action_rollback(){
  [ "$(id -u)" = "0" ] || need_root
  if root test -e "$OVERRIDE"; then
    root rm -f "$OVERRIDE"
    log "removed $OVERRIDE"
  else
    log "override file already absent; nothing to roll back"
  fi
  root netplan apply
  show_status
}

action_apply(){
  [ "$(id -u)" = "0" ] || need_root

  # Already fixed? (idempotent)
  if ip -4 route show default | grep -q "dev ${IFACE}\|dev "; then
    if ip -4 -o addr show "$IFACE" | grep -q 'inet '; then
      log "$IFACE already has IPv4 + a default route exists — nothing to do:"
      verify && exit 0
    fi
  fi

  [ -e "$BASE" ] || die "base config $BASE not found — aborting"
  [ "$(cat /sys/class/net/$IFACE/carrier 2>/dev/null)" = "1" ] \
    || die "$IFACE has no carrier — check the cable first (this script does not fix a down link)"

  # 1. Backup (dated)
  local bak="/var/tmp/netplan-base-backup-$(date +%Y%m%d-%H%M%S).yaml"
  root cp -p "$BASE" "$bak"
  log "backup: $BASE -> $bak"

  # 2. Override file (netplan merges by sorted name; later file wins per key)
  root install -m 600 /dev/stdin "$OVERRIDE" <<EOF
network:
  version: 2
  ethernets:
    ${IFACE}:
      dhcp4: true
EOF
  log "wrote $OVERRIDE"

  # 3. Apply
  root netplan apply
  log "netplan apply done; waiting for DHCPv4 lease (up to 30 s)..."

  # 4. Wait + verify
  if wait_for_v4; then
    sleep 2   # let the route table settle
    verify || die "netplan applied but verification failed — inspect with: $0 --status"
    log "DONE. IPv4 restored on $IFACE."
    log "Rollback if ever needed:  bash $0 --rollback"
    log "Note: docker-bridge DNS (embedded 8.8.8.8, broken since 2026-10-12)"
    log "      should now work for bridge-networked containers too."
  else
    log "no IPv4 lease within 30 s."
    journalctl -u systemd-networkd --since "-2 min" --no-pager | grep -ai dhcp | tail -15
    die "DHCPv4 lease not acquired — check the router (192.168.1.254) and re-run after fix"
  fi
}

case "${1:---apply}" in
  --status)   action_status ;;
  --rollback) action_rollback ;;
  --apply)    action_apply ;;
  *) echo "usage: $0 [--status | --apply | --rollback]"; exit 2 ;;
esac
