#!/usr/bin/env bash
# run-capped.sh — Host-adaptive cgroup v2 memory ceiling & concurrency wrapper.
#
# Enforces bounded physical RAM (`MemorySwapMax=0`, zero swap spill) and polite
# default build/test/Rayon thread counts across Linux/macOS dev hosts:
#   - In GitHub Actions / CI (`GITHUB_ACTIONS=true` or `CI=true`): zero-overhead
#     `exec "$@"` passthrough (dedicated ephemeral CI VMs manage their own limits).
#   - Shared `<= 64 GiB` hosts (such as `refmon3`, co-hosting team services):
#     `MemoryHigh=28G`, `MemoryMax=32G`, `MemorySwapMax=0`, and `8` default threads.
#   - Dedicated `> 64 GiB` high-memory hosts (such as `hkdev` / `dev-01`, 188 GiB / 64C):
#     `MemoryHigh=112G`, `MemoryMax=128G`, `MemorySwapMax=0`, and `32` default threads.
#   - Optional `EREK_MEMORY_MAX` may tighten an individual invocation's scope at
#     or below the host tier's hard ceiling (never raise above it).
set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "usage: scripts/run-capped.sh <command> [args...]" >&2
    exit 2
fi

# Dedicated ephemeral CI runners pass straight through without systemd user bus.
if [ "${GITHUB_ACTIONS:-}" = "true" ] || [ "${CI:-}" = "true" ]; then
    exec "$@"
fi

# Detect physical RAM in KiB without forking on Linux (`/proc/meminfo` line 1).
HOST_MEM_KIB=0
if [ -r /proc/meminfo ]; then
    while read -r mem_key mem_val _; do
        if [ "${mem_key}" = "MemTotal:" ]; then
            HOST_MEM_KIB="${mem_val}"
            break
        fi
    done < /proc/meminfo
elif [ "$(uname -s)" = "Darwin" ] && command -v sysctl >/dev/null 2>&1; then
    HOST_MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
    HOST_MEM_KIB=$(( HOST_MEM_BYTES / 1024 ))
fi

# 64 GiB = 67,108,864 KiB. Keep `refmon3` (and all <= 64 GiB hosts) pinned to 32G / 8T.
SHARED_TIER_MAX_KIB=67108864
if [ "${HOSTNAME:-}" != "refmon3" ] && [ "${HOST_MEM_KIB}" -gt "${SHARED_TIER_MAX_KIB}" ]; then
    HARD_SLICE_HIGH="112G"
    HARD_SLICE_MAX="128G"
    HARD_HIGH_BYTES=120259084288 # 112 * 1024^3
    HARD_MAX_BYTES=137438953472  # 128 * 1024^3
    DEFAULT_THREADS=32
    SLICE_TIER_LABEL="dedicated high-memory host"
else
    HARD_SLICE_HIGH="28G"
    HARD_SLICE_MAX="32G"
    HARD_HIGH_BYTES=30064771072  # 28 * 1024^3
    HARD_MAX_BYTES=34359738368   # 32 * 1024^3
    DEFAULT_THREADS=8
    SLICE_TIER_LABEL="shared host"
fi

parse_bytes() {
    local raw="$1"
    case "${raw}" in
        *[Gg]) echo $(( ${raw%[Gg]} * 1024 * 1024 * 1024 )) ;;
        *[Mm]) echo $(( ${raw%[Mm]} * 1024 * 1024 )) ;;
        *[Kk]) echo $(( ${raw%[Kk]} * 1024 )) ;;
        *[0-9]) echo "${raw}" ;;
        *) echo "${HARD_MAX_BYTES}" ;;
    esac
}

REQ_MAX="${EREK_MEMORY_MAX:-${HARD_SLICE_MAX}}"
REQ_BYTES="$(parse_bytes "${REQ_MAX}")"
if [ "${REQ_BYTES}" -gt "${HARD_MAX_BYTES}" ] || [ "${REQ_BYTES}" -le 0 ]; then
    echo "WARN: [run-capped.sh] clamping EREK_MEMORY_MAX=${REQ_MAX} to hard ceiling ${HARD_SLICE_MAX}" >&2
    SCOPE_MAX="${HARD_SLICE_MAX}"
    SCOPE_HIGH="${HARD_SLICE_HIGH}"
else
    SCOPE_MAX="${REQ_MAX}"
    if [ "${REQ_BYTES}" -lt "${HARD_HIGH_BYTES}" ]; then
        SCOPE_HIGH="$(( REQ_BYTES * 7 / 8 ))"
    else
        SCOPE_HIGH="${HARD_SLICE_HIGH}"
    fi
fi

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-${DEFAULT_THREADS}}"
export RUST_TEST_THREADS="${RUST_TEST_THREADS:-${DEFAULT_THREADS}}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-${DEFAULT_THREADS}}"

if [ -r /proc/self/cgroup ]; then
    # Already inside `erek.slice` without a custom per-command tighten -> direct exec (zero fork).
    if [ -z "${EREK_MEMORY_MAX:-}" ]; then
        while IFS= read -r cg_line; do
            case "${cg_line}" in
                */erek.slice/*) exec "$@" ;;
            esac
        done < /proc/self/cgroup
    fi

    if command -v systemd-run >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
        SLICE_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
        SLICE_FILE="${SLICE_DIR}/erek.slice"
        DESIRED_SLICE="[Unit]
Description=EREK shared ${HARD_SLICE_MAX} memory-capped slice on ${SLICE_TIER_LABEL}

[Slice]
MemoryAccounting=yes
MemoryHigh=${HARD_SLICE_HIGH}
MemoryMax=${HARD_SLICE_MAX}
MemorySwapMax=0"

        mkdir -p "${SLICE_DIR}"
        if [ ! -f "${SLICE_FILE}" ] || [ "$(<"${SLICE_FILE}")" != "${DESIRED_SLICE}" ]; then
            printf '%s\n' "${DESIRED_SLICE}" > "${SLICE_FILE}"
            rm -rf "${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user.control/erek.slice.d"
            systemctl --user daemon-reload
            systemctl --user set-property --runtime erek.slice \
                "MemoryHigh=${HARD_SLICE_HIGH}" \
                "MemoryMax=${HARD_SLICE_MAX}" \
                "MemorySwapMax=0" >/dev/null 2>&1 || true
        fi

        exec systemd-run --user --scope --quiet --collect \
            --slice=erek.slice \
            -p "MemoryHigh=${SCOPE_HIGH}" \
            -p "MemoryMax=${SCOPE_MAX}" \
            -p "MemorySwapMax=0" \
            -- "$@"
    fi

    echo "WARN: [run-capped.sh] systemd --user bus unavailable; cgroup v2 MemoryMax=${HARD_SLICE_MAX} not active (falling back to job/thread caps)" >&2
fi

exec "$@"
