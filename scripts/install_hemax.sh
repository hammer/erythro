#!/usr/bin/env bash
set -euo pipefail

# Install a SHA-256-verified prebuilt Hemax release binary (linux-x86_64 or linux-arm64).
# Usage:
#   ./scripts/install_hemax.sh [--version vX.Y.Z|latest] [--dir ~/.local/bin] [--repo hammer/hemax]

REPO="hammer/hemax"
VERSION="latest"
INSTALL_DIR="${HOME}/.local/bin"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      VERSION="$2"
      shift 2
      ;;
    --dir)
      INSTALL_DIR="$2"
      shift 2
      ;;
    --repo)
      REPO="$2"
      shift 2
      ;;
    -h|--help)
      echo "usage: install_hemax.sh [--version vX.Y.Z|latest] [--dir DIR] [--repo OWNER/REPO]"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" != "Linux" ]]; then
  echo "prebuilt Hemax releases support Linux only (got $OS)" >&2
  exit 1
fi
case "$ARCH" in
  x86_64|amd64) TARGET="linux-x86_64" ;;
  aarch64|arm64) TARGET="linux-arm64" ;;
  *)
    echo "unsupported Linux architecture: $ARCH" >&2
    exit 1
    ;;
esac

TARBALL="hemax-${TARGET}.tar.gz"
if [[ "$VERSION" == "latest" ]]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT

echo "Downloading ${TARBALL} and SHA256SUMS.txt from ${BASE_URL}..."
curl -fsSL --retry 3 "${BASE_URL}/SHA256SUMS.txt" -o "${TMPD}/SHA256SUMS.txt"
curl -fsSL --retry 3 "${BASE_URL}/${TARBALL}" -o "${TMPD}/${TARBALL}"

EXPECTED="$(awk -v f="$TARBALL" '$2 == f { print $1 }' "${TMPD}/SHA256SUMS.txt")"
if [[ -z "$EXPECTED" ]]; then
  echo "SHA256SUMS.txt does not contain an entry for ${TARBALL}" >&2
  exit 1
fi
(cd "$TMPD" && echo "${EXPECTED}  ${TARBALL}" | sha256sum --check -)

tar -xzf "${TMPD}/${TARBALL}" -C "$TMPD"
mkdir -p "$INSTALL_DIR"
install -m 0755 "${TMPD}/hemax-${TARGET}/hemax" "${INSTALL_DIR}/hemax"

"${INSTALL_DIR}/hemax" --help >/dev/null
echo "Installed verified Hemax binary to ${INSTALL_DIR}/hemax (${TARGET}, sha256=${EXPECTED})"
