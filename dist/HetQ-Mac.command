#!/bin/bash
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
chmod +x "$DIR/HetQ-Mac" 2>/dev/null || true
xattr -d com.apple.quarantine "$DIR/HetQ-Mac" 2>/dev/null || true
exec "$DIR/HetQ-Mac" "$@"
