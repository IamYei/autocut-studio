#!/usr/bin/env bash
set -euo pipefail

# Build & package AutoCutStudio.app locally on macOS (Apple Silicon / Intel)
# Usage: ./scripts/build_macos_app.sh [External|Internal]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EDITION="${1:-External}"
ARCH="$(uname -m)"
RID="$( [ "$ARCH" = "arm64" ] && echo "osx-arm64" || echo "osx-x64" )"

if [ "$EDITION" = "Internal" ]; then
  APP_NAME="AutoCutStudio-Internal"
  EXEC_NAME="AutoCutStudio.Internal"
  BUNDLE_ID="com.autocut.studio.internal"
  OUT_DIR="$ROOT_DIR/dist/macOS/Internal"
else
  APP_NAME="AutoCutStudio"
  EXEC_NAME="AutoCutStudio"
  BUNDLE_ID="com.autocut.studio"
  OUT_DIR="$ROOT_DIR/dist/macOS/External"
fi

PUBLISH_DIR="$ROOT_DIR/dist/publish-$EDITION-$RID"
APP_DIR="$OUT_DIR/${APP_NAME}.app"

echo "==> [1/4] Running .NET unit tests ($EDITION)..."
dotnet test "$ROOT_DIR/desktop/AutoCut.sln" -c Release -p:AutoCutEdition="$EDITION"

echo "==> [2/4] Publishing NativeAOT binary ($EDITION / $RID)..."
rm -rf "$PUBLISH_DIR"
MACOSX_DEPLOYMENT_TARGET="13.0" dotnet publish "$ROOT_DIR/desktop/AutoCut.Desktop/AutoCut.Desktop.csproj" \
  -c Release \
  -r "$RID" \
  -p:PublishAot=true \
  -p:AutoCutEdition="$EDITION" \
  -o "$PUBLISH_DIR"

echo "==> [3/4] Running --smoke-test..."
chmod +x "$PUBLISH_DIR/$EXEC_NAME"
"$PUBLISH_DIR/$EXEC_NAME" --smoke-test

echo "==> [4/4] Packaging $APP_DIR..."
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"
cp "$PUBLISH_DIR/$EXEC_NAME" "$APP_DIR/Contents/MacOS/"
for dylib in "$PUBLISH_DIR/"*.dylib; do
  if [ -f "$dylib" ]; then
    cp "$dylib" "$APP_DIR/Contents/MacOS/"
  fi
done
chmod +x "$APP_DIR/Contents/MacOS/$EXEC_NAME"
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$ROOT_DIR/autocut" "$APP_DIR/Contents/Resources/"
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$ROOT_DIR/programs" "$APP_DIR/Contents/Resources/"
if [ -d "$ROOT_DIR/.autocut-work/face-models" ]; then
  mkdir -p "$APP_DIR/Contents/Resources/programs/face-models"
  cp -f "$ROOT_DIR/.autocut-work/face-models/"*.onnx "$APP_DIR/Contents/Resources/programs/face-models/" 2>/dev/null || true
fi
cp "$ROOT_DIR/requirements.txt" "$ROOT_DIR/LICENSE" "$ROOT_DIR/THIRD_PARTY_LICENSES.md" "$APP_DIR/Contents/Resources/"

cat > "$APP_DIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>${APP_NAME}</string>
  <key>CFBundleDisplayName</key><string>${APP_NAME}</string>
  <key>CFBundleIdentifier</key><string>${BUNDLE_ID}</string>
  <key>CFBundleVersion</key><string>2.0.0</string>
  <key>CFBundleShortVersionString</key><string>2.0.0</string>
  <key>CFBundleExecutable</key><string>${EXEC_NAME}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

if csrutil status 2>/dev/null | grep -qi "disabled"; then
  echo "==> SIP is disabled: skipping ad-hoc code signing to avoid dotnet/runtime#96247 exit-255 crash."
  rm -rf "$APP_DIR/Contents/_CodeSignature"
  codesign --remove-signature "$APP_DIR/Contents/MacOS/$EXEC_NAME" 2>/dev/null || true
  xattr -cr "$APP_DIR"
else
  for dylib in "$APP_DIR/Contents/MacOS/"*.dylib; do
    if [ -f "$dylib" ]; then
      codesign --force --sign - "$dylib"
    fi
  done
  codesign --force --sign - "$APP_DIR"
fi
rm -rf "$PUBLISH_DIR"
echo "Done! Launch with: open \"$APP_DIR\""
