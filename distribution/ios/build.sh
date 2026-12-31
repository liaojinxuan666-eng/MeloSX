#!/usr/bin/env bash
set -e

if [ -f ".melosx-prebuilt-native" ] && [ -f "src/Ryujinx.Library/bin/Release/net10.0/ios-arm64/native/Ryujinx.Library.dylib" ]; then
  echo "Using prebuilt Ryujinx.Library.dylib (.melosx-prebuilt-native present)."
  exit 0
fi

[ -f "$HOME/.zshrc" ] && source "$HOME/.zshrc" || true
[ -f "$HOME/.zprofile" ] && source "$HOME/.zprofile" || true
[ -f "$HOME/.bash_profile" ] && source "$HOME/.bash_profile" || true
[ -f "$HOME/.bashrc" ] && source "$HOME/.bashrc" || true

export PATH="$HOME/.dotnet:/opt/homebrew/bin:/usr/local/bin:/usr/local/share/dotnet:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

DOTNET=$(command -v dotnet || true)

if [ -z "$DOTNET" ]; then
  for candidate in \
    "${DOTNET_ROOT:-}/dotnet" \
    "$HOME/.dotnet/dotnet" \
    "/Users/runner/.dotnet/dotnet" \
    "/opt/homebrew/bin/dotnet" \
    "/usr/local/bin/dotnet" \
    "/usr/local/share/dotnet/dotnet"
  do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
      DOTNET="$candidate"
      break
    fi
  done
fi

if [ -z "$DOTNET" ]; then
  echo "dotnet not found (PATH=$PATH)"
  exit 1
fi

echo "Using dotnet: $DOTNET ($("$DOTNET" --version))"
"$DOTNET" publish -c Release -r ios-arm64 -p:ExtraDefineConstants=DISABLE_UPDATER src/Ryujinx.Library --self-contained true
