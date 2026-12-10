#!/usr/bin/env bash
# Codex at the paper's version, from its GitHub release (no Node needed): the `codex` binary and `codex-code-mode-host`,
# which Codex runs every tool call through and must sit next to it (without it every tool call fails).
#
#   scripts/install_codex.sh DIR [VERSION]
#
# Installs DIR/VERSION/codex and DIR/VERSION/codex-code-mode-host (VERSION default 0.164.0-alpha.11.1, the paper's)
# and prints the path for the machine config's "codex". Then log in: DIR/VERSION/codex login
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
VERSION="${2:-0.164.0-alpha.11.1}"
OUT="$(readlink -m "$1")/$VERSION"
case "$(uname -m)" in x86_64) ARCH=x86_64 ;; aarch64|arm64) ARCH=aarch64 ;; *) echo "unsupported $(uname -m)" >&2; exit 2 ;; esac
URL="https://github.com/openai/codex/releases/download/rust-v$VERSION"
mkdir -p "$OUT"; TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
for name in codex codex-code-mode-host; do
  asset="$name-$ARCH-unknown-linux-musl"
  echo "downloading $asset"
  curl -fsSL --retry 3 -o "$TMP/$asset.tar.gz" "$URL/$asset.tar.gz"
  tar -xzf "$TMP/$asset.tar.gz" -C "$TMP"
  install -m 755 "$TMP/$asset" "$OUT/$name"
done
"$OUT/codex" --version
echo "done. machine config: \"codex\": \"$OUT/codex\"   then log in: $OUT/codex login"
