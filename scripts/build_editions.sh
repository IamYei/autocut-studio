#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SLN="$ROOT_DIR/desktop/AutoCut.sln"
DESKTOP_PROJ="$ROOT_DIR/desktop/AutoCut.Desktop/AutoCut.Desktop.csproj"
DIST="$ROOT_DIR/dist"

echo "==> Running Python backend unit & integration tests..."
python3 -m unittest discover -s "$ROOT_DIR/tests" -v

echo "==> Building & testing External Edition..."
dotnet test "$SLN" -c Release -p:AutoCutEdition=External
dotnet publish "$DESKTOP_PROJ" -c Release -p:AutoCutEdition=External -o "$DIST/External"

echo "==> Building & testing Internal Edition..."
dotnet test "$SLN" -c Release -p:AutoCutEdition=Internal
dotnet publish "$DESKTOP_PROJ" -c Release -p:AutoCutEdition=Internal -o "$DIST/Internal"

echo "==> Copying license & compliance notices into release folders..."
for edition in External Internal; do
  cp "$ROOT_DIR/LICENSE" "$ROOT_DIR/THIRD_PARTY_LICENSES.md" "$DIST/$edition/"
done

echo "==> Done! Artifacts written to $DIST/External and $DIST/Internal"
