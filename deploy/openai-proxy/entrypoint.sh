#!/usr/bin/env bash
set -Eeuo pipefail

umask 077

if (( $# == 0 )); then
    echo "gflow-entrypoint: no command supplied" >&2
    exit 64
fi

export DISPLAY="${DISPLAY:-:99}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/gflow-runtime}"

if [[ ! "$DISPLAY" =~ ^:([0-9]+)(\.[0-9]+)?$ ]]; then
    echo "gflow-entrypoint: DISPLAY must look like :99 (got: $DISPLAY)" >&2
    exit 64
fi

display_number="${BASH_REMATCH[1]}"
display_socket="/tmp/.X11-unix/X${display_number}"
xvfb_screen="${GFLOW_XVFB_SCREEN:-1280x800x24}"

mkdir -p /tmp/.X11-unix "$XDG_RUNTIME_DIR"
chmod 0700 "$XDG_RUNTIME_DIR"

declare -a helper_pids=()
declare -a critical_pids=()
main_pid=""

cleanup() {
    trap - EXIT

    # Give the API/auth command first chance to close its Playwright context
    # cleanly while Xvfb is still available. Docker's stop_grace_period bounds
    # this wait for long-running generations.
    if [[ -n "$main_pid" ]] && kill -0 "$main_pid" 2>/dev/null; then
        kill -TERM "$main_pid" 2>/dev/null || true
        wait "$main_pid" 2>/dev/null || true
    fi

    local pid
    for pid in "${helper_pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    for pid in "${helper_pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

echo "gflow-entrypoint: starting Xvfb on ${DISPLAY} (${xvfb_screen})" >&2
Xvfb "$DISPLAY" \
    -screen 0 "$xvfb_screen" \
    -dpi 96 \
    -nolisten tcp \
    -ac \
    >/tmp/gflow-xvfb.log 2>&1 &
xvfb_pid=$!
helper_pids+=("$xvfb_pid")
critical_pids+=("$xvfb_pid")

for _ in {1..100}; do
    if [[ -S "$display_socket" ]]; then
        break
    fi
    if ! kill -0 "$xvfb_pid" 2>/dev/null; then
        echo "gflow-entrypoint: Xvfb exited during startup" >&2
        cat /tmp/gflow-xvfb.log >&2 || true
        exit 1
    fi
    sleep 0.1
done

if [[ ! -S "$display_socket" ]]; then
    echo "gflow-entrypoint: timed out waiting for ${display_socket}" >&2
    cat /tmp/gflow-xvfb.log >&2 || true
    exit 1
fi

openbox >/tmp/gflow-openbox.log 2>&1 &
openbox_pid=$!
helper_pids+=("$openbox_pid")

if [[ "${GFLOW_ENABLE_NOVNC:-0}" == "1" ]]; then
    vnc_password_file="$XDG_RUNTIME_DIR/x11vnc.passwd"
    declare -a vnc_auth_args

    if [[ -n "${GFLOW_NOVNC_PASSWORD:-}" ]]; then
        x11vnc -storepasswd "$GFLOW_NOVNC_PASSWORD" "$vnc_password_file" \
            >/dev/null 2>&1
        unset GFLOW_NOVNC_PASSWORD
        vnc_auth_args=(-rfbauth "$vnc_password_file")
    else
        echo "gflow-entrypoint: warning: noVNC has no VNC password; keep port 6080 bound to localhost" >&2
        vnc_auth_args=(-nopw)
    fi

    x11vnc \
        -display "$DISPLAY" \
        -localhost \
        -forever \
        -shared \
        -rfbport 5900 \
        -o /tmp/gflow-x11vnc.log \
        "${vnc_auth_args[@]}" &
    x11vnc_pid=$!
    helper_pids+=("$x11vnc_pid")
    critical_pids+=("$x11vnc_pid")

    websockify \
        --web=/usr/share/novnc/ \
        0.0.0.0:6080 \
        127.0.0.1:5900 \
        >/tmp/gflow-novnc.log 2>&1 &
    novnc_pid=$!
    helper_pids+=("$novnc_pid")
    critical_pids+=("$novnc_pid")

    echo "gflow-entrypoint: noVNC ready on container port 6080" >&2
fi

"$@" &
main_pid=$!
critical_pids+=("$main_pid")

set +e
wait -n "${critical_pids[@]}"
status=$?
set -e

if kill -0 "$main_pid" 2>/dev/null; then
    echo "gflow-entrypoint: a required display service exited unexpectedly" >&2
    status=1
fi

exit "$status"
