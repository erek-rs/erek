#!/usr/bin/env bash
# fetch-corpus.sh — Zero-Docker HTTPS fixture hydration for cloud dev & CI.
#
# Reads exact URLs and SHA-256 digests from root `oracles.lock.toml` and populates
# `exports/corpus/`, `exports/corpus/wild/`, `exports/hbc-corpus/`, and/or
# `exports/hermes-cli/` over HTTPS without invoking Docker (compliant with AGENTS.md §4).
#
# Usage:
#   ./scripts/fetch-corpus.sh corpus      # 7,435 compiled ABC + 128 PA fixtures -> exports/corpus/
#   ./scripts/fetch-corpus.sh wild        # 156 Apache-2.0 OHOS rk3568 HAPs -> exports/corpus/wild/
#   ./scripts/fetch-corpus.sh both        # both public ABC datasets (default)
#   ./scripts/fetch-corpus.sh abc-cli     # Linux x64 dynamic ArkCompiler CLI (es2abc, ark_js_vm, ark_disasm) -> exports/abc-cli/
#   ./scripts/fetch-corpus.sh hbc         # compiled HBC (v84..v99) + RN APK/IPA fixtures -> exports/hbc-corpus/
#   ./scripts/fetch-corpus.sh hermes-cli  # Linux x64 Hermes v84/v89/v96/v98/v99 CLI binaries -> exports/hermes-cli/
#   ./scripts/fetch-corpus.sh hbc-all     # hbc + hermes-cli
#   ./scripts/fetch-corpus.sh static      # ArkTS 1.2 static .abc/.pa + etsstdlib + hybrid .hap -> exports/static-corpus/
#   ./scripts/fetch-corpus.sh static-cli  # Linux x64 static_core 0.1.0.7 CLI (ets2panda, ark, ark_disasm) -> exports/static-cli/
#   ./scripts/fetch-corpus.sh static-all  # static + static-cli
#   ./scripts/fetch-corpus.sh private     # private modules.abc from erek-rs/erek-private-bench (requires gh auth)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

MODE="${1:-both}"

if [ "${MODE}" = "private" ]; then
  echo "==> Fetching private commercial fixtures from erek-rs/erek-private-bench..."
  TMP="$(mktemp -d)"
  trap 'rm -rf "${TMP}"' EXIT
  gh release download fixtures-v1 --repo erek-rs/erek-private-bench --dir "${TMP}"
  (
    cd "${TMP}"
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum -c SHA256SUMS
    else
      shasum -a 256 -c SHA256SUMS
    fi
  )
  cp "${TMP}/modules.abc" "${ROOT}/modules.abc"
  echo "==> Hydrated ${ROOT}/modules.abc"
  exit 0
fi

eval "$(python3 - <<'PY'
import re
from pathlib import Path

raw = Path("oracles.lock.toml").read_text(encoding="utf-8")
try:
    import tomllib
    doc = tomllib.loads(raw)
except ModuleNotFoundError:
    doc = {}
    cur = None
    for line in raw.splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        m_sec = re.match(r"^\[([A-Za-z0-9_.-]+)\]$", s)
        if m_sec:
            cur = doc.setdefault(m_sec.group(1), {})
            continue
        m_kv = re.match(r'^([A-Za-z0-9_.-]+)\s*=\s*"([^"]*)"$', s)
        if m_kv and cur is not None:
            cur[m_kv.group(1)] = m_kv.group(2)

abc = doc["abc"]
abc_base = f"https://github.com/{abc['repo']}/releases/download/{abc['corpus_release']}"
print(f"CORPUS_URL='{abc_base}/{abc['corpus_archive']}'")
print(f"CORPUS_SHA='{abc['corpus_sha256']}'")
print(f"WILD_URL='{abc_base}/{abc['wild_archive']}'")
print(f"WILD_SHA='{abc['wild_sha256']}'")
if "toolchain_archive" in abc and "toolchain_sha256" in abc:
    print(f"ABC_CLI_URL='https://github.com/{abc['repo']}/releases/download/{abc['toolchain_release']}/{abc['toolchain_archive']}'")
    print(f"ABC_CLI_SHA='{abc['toolchain_sha256']}'")
else:
    print("ABC_CLI_URL=''")
    print("ABC_CLI_SHA=''")

hbc = doc["hbc"]
hbc_repo = hbc["repo"]
print(f"HBC_CORPUS_URL='https://github.com/{hbc_repo}/releases/download/{hbc['corpus_release']}/{hbc['corpus_archive']}'")
print(f"HBC_CORPUS_SHA='{hbc['corpus_sha256']}'")
print(f"HERMES_CLI_URL='https://github.com/{hbc_repo}/releases/download/{hbc['toolchain_release']}/{hbc['toolchain_archive']}'")
print(f"HERMES_CLI_SHA='{hbc['toolchain_sha256']}'")

st = doc.get("static")
if st is not None:
    st_repo = st["repo"]
    print(f"STATIC_CORPUS_URL='https://github.com/{st_repo}/releases/download/{st['corpus_release']}/{st['corpus_archive']}'")
    print(f"STATIC_CORPUS_SHA='{st['corpus_sha256']}'")
    print(f"STATIC_CLI_URL='https://github.com/{st_repo}/releases/download/{st['toolchain_release']}/{st['toolchain_archive']}'")
    print(f"STATIC_CLI_SHA='{st['toolchain_sha256']}'")
else:
    print("STATIC_CORPUS_URL=''")
    print("STATIC_CORPUS_SHA=''")
    print("STATIC_CLI_URL=''")
    print("STATIC_CLI_SHA=''")
PY
)"

verify_sha256() {
  local file="$1"
  local expected="$2"
  local actual
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "${file}" | awk '{print $1}')"
  else
    actual="$(shasum -a 256 "${file}" | awk '{print $1}')"
  fi
  if [ "${actual}" != "${expected}" ]; then
    echo "FATAL: SHA-256 mismatch for ${file}: expected ${expected}, got ${actual}" >&2
    exit 1
  fi
}

TMP="$(mktemp -d)"
PRESERVED_WILD=""
cleanup() {
  if [ -n "${PRESERVED_WILD}" ] && [ -d "${PRESERVED_WILD}" ]; then
    mkdir -p exports/corpus
    rm -rf exports/corpus/wild
    mv "${PRESERVED_WILD}" exports/corpus/wild || true
  fi
  rm -rf "${TMP}"
}
trap cleanup EXIT

case "${MODE}" in
  corpus|wild|both|abc-cli|hbc|hermes-cli|hbc-all|static|static-cli|static-all)
    ;;
  *)
    echo "unknown mode '${MODE}' (expected: corpus | wild | both | abc-cli | hbc | hermes-cli | hbc-all | static | static-cli | static-all | private)" >&2
    exit 1
    ;;
esac

is_hydrated_with_sha() {
  local marker="$1"
  local sentinel="$2"
  local expected="$3"
  [ -f "${sentinel}" ] && [ -f "${marker}" ] && [ "$(cat "${marker}" 2>/dev/null || true)" = "${expected}" ]
}

if [ "${MODE}" = "corpus" ] || [ "${MODE}" = "both" ]; then
  if ! is_hydrated_with_sha "exports/corpus/.sha256" "exports/corpus/index.jsonl" "${CORPUS_SHA}"; then
    echo "==> Downloading ${CORPUS_URL}..."
    curl -fsSL --retry 3 -o "${TMP}/corpus.tar.zst" "${CORPUS_URL}"
    verify_sha256 "${TMP}/corpus.tar.zst" "${CORPUS_SHA}"
    if [ -d exports/corpus/wild ]; then
      PRESERVED_WILD="exports/.preserved-wild.$$"
      rm -rf "${PRESERVED_WILD}"
      mv exports/corpus/wild "${PRESERVED_WILD}"
    fi
    rm -rf exports/corpus
    mkdir -p exports/corpus
    tar --zstd -xf "${TMP}/corpus.tar.zst" -C exports/corpus
    if [ -n "${PRESERVED_WILD}" ] && [ -d "${PRESERVED_WILD}" ]; then
      mv "${PRESERVED_WILD}" exports/corpus/wild
      PRESERVED_WILD=""
    fi
    printf '%s\n' "${CORPUS_SHA}" > exports/corpus/.sha256
    rm -f "${TMP}/corpus.tar.zst"
  else
    echo "==> exports/corpus/index.jsonl (${CORPUS_SHA}) already present; skipping corpus download."
  fi
fi

if [ "${MODE}" = "wild" ] || [ "${MODE}" = "both" ]; then
  if ! is_hydrated_with_sha "exports/corpus/wild/.sha256" "exports/corpus/wild/wild-haps/manifest.json" "${WILD_SHA}"; then
    echo "==> Downloading ${WILD_URL}..."
    curl -fsSL --retry 3 -o "${TMP}/wild.tar.zst" "${WILD_URL}"
    verify_sha256 "${TMP}/wild.tar.zst" "${WILD_SHA}"
    mkdir -p exports/corpus/wild
    tar --zstd -xf "${TMP}/wild.tar.zst" -C exports/corpus/wild
    printf '%s\n' "${WILD_SHA}" > exports/corpus/wild/.sha256
    rm -f "${TMP}/wild.tar.zst"
  else
    echo "==> exports/corpus/wild/wild-haps/manifest.json (${WILD_SHA}) already present; skipping wild download."
  fi
fi

if [ "${MODE}" = "abc-cli" ]; then
  if [ -z "${ABC_CLI_SHA}" ]; then
    echo "FATAL: [abc] toolchain_sha256 missing in oracles.lock.toml" >&2
    exit 1
  fi
  if ! is_hydrated_with_sha "exports/abc-cli/.sha256" "exports/abc-cli/bin/es2abc" "${ABC_CLI_SHA}"; then
    echo "==> Downloading ${ABC_CLI_URL}..."
    curl -fsSL --retry 3 -o "${TMP}/abc-cli.tar.zst" "${ABC_CLI_URL}"
    verify_sha256 "${TMP}/abc-cli.tar.zst" "${ABC_CLI_SHA}"
    rm -rf exports/abc-cli
    mkdir -p exports/abc-cli
    tar --zstd -xf "${TMP}/abc-cli.tar.zst" -C exports/abc-cli
    printf '%s\n' "${ABC_CLI_SHA}" > exports/abc-cli/.sha256
    rm -f "${TMP}/abc-cli.tar.zst"
  else
    echo "==> exports/abc-cli/bin/es2abc (${ABC_CLI_SHA}) already present; skipping abc-cli download."
  fi
fi

if [ "${MODE}" = "hbc" ] || [ "${MODE}" = "hbc-all" ]; then
  if ! is_hydrated_with_sha "exports/hbc-corpus/.sha256" "exports/hbc-corpus/index.jsonl" "${HBC_CORPUS_SHA}"; then
    echo "==> Downloading ${HBC_CORPUS_URL}..."
    curl -fsSL --retry 3 -o "${TMP}/hbc-corpus.tar.zst" "${HBC_CORPUS_URL}"
    verify_sha256 "${TMP}/hbc-corpus.tar.zst" "${HBC_CORPUS_SHA}"
    rm -rf exports/hbc-corpus
    mkdir -p exports/hbc-corpus
    tar --zstd -xf "${TMP}/hbc-corpus.tar.zst" -C exports/hbc-corpus
    printf '%s\n' "${HBC_CORPUS_SHA}" > exports/hbc-corpus/.sha256
    rm -f "${TMP}/hbc-corpus.tar.zst"
  else
    echo "==> exports/hbc-corpus/index.jsonl (${HBC_CORPUS_SHA}) already present; skipping hbc-corpus download."
  fi
fi

if [ "${MODE}" = "hermes-cli" ] || [ "${MODE}" = "hbc-all" ]; then
  if ! is_hydrated_with_sha "exports/hermes-cli/.sha256" "exports/hermes-cli/manifest.json" "${HERMES_CLI_SHA}"; then
    echo "==> Downloading ${HERMES_CLI_URL}..."
    curl -fsSL --retry 3 -o "${TMP}/hermes-cli.tar.zst" "${HERMES_CLI_URL}"
    verify_sha256 "${TMP}/hermes-cli.tar.zst" "${HERMES_CLI_SHA}"
    rm -rf exports/hermes-cli
    mkdir -p exports/hermes-cli
    tar --zstd -xf "${TMP}/hermes-cli.tar.zst" -C exports/hermes-cli
    printf '%s\n' "${HERMES_CLI_SHA}" > exports/hermes-cli/.sha256
    rm -f "${TMP}/hermes-cli.tar.zst"
  else
    echo "==> exports/hermes-cli/manifest.json (${HERMES_CLI_SHA}) already present; skipping hermes-cli download."
  fi
fi

if [ "${MODE}" = "static" ] || [ "${MODE}" = "static-all" ]; then
  if [ -z "${STATIC_CORPUS_SHA}" ]; then
    echo "FATAL: [static] section missing in oracles.lock.toml" >&2
    exit 1
  fi
  if ! is_hydrated_with_sha "exports/static-corpus/.sha256" "exports/static-corpus/index.jsonl" "${STATIC_CORPUS_SHA}"; then
    echo "==> Downloading ${STATIC_CORPUS_URL}..."
    curl -fsSL --retry 3 -o "${TMP}/static-corpus.tar.zst" "${STATIC_CORPUS_URL}"
    verify_sha256 "${TMP}/static-corpus.tar.zst" "${STATIC_CORPUS_SHA}"
    rm -rf exports/static-corpus
    mkdir -p exports/static-corpus
    tar --zstd -xf "${TMP}/static-corpus.tar.zst" -C exports/static-corpus
    printf '%s\n' "${STATIC_CORPUS_SHA}" > exports/static-corpus/.sha256
    rm -f "${TMP}/static-corpus.tar.zst"
  else
    echo "==> exports/static-corpus/index.jsonl (${STATIC_CORPUS_SHA}) already present; skipping static-corpus download."
  fi
fi

if [ "${MODE}" = "static-cli" ] || [ "${MODE}" = "static-all" ]; then
  if [ -z "${STATIC_CLI_SHA}" ]; then
    echo "FATAL: [static] section missing in oracles.lock.toml" >&2
    exit 1
  fi
  if ! is_hydrated_with_sha "exports/static-cli/.sha256" "exports/static-cli/manifest.json" "${STATIC_CLI_SHA}"; then
    echo "==> Downloading ${STATIC_CLI_URL}..."
    curl -fsSL --retry 3 -o "${TMP}/static-cli.tar.zst" "${STATIC_CLI_URL}"
    verify_sha256 "${TMP}/static-cli.tar.zst" "${STATIC_CLI_SHA}"
    rm -rf exports/static-cli
    mkdir -p exports/static-cli
    tar --zstd -xf "${TMP}/static-cli.tar.zst" -C exports/static-cli
    printf '%s\n' "${STATIC_CLI_SHA}" > exports/static-cli/.sha256
    rm -f "${TMP}/static-cli.tar.zst"
  else
    echo "==> exports/static-cli/manifest.json (${STATIC_CLI_SHA}) already present; skipping static-cli download."
  fi
fi
