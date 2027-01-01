#!/usr/bin/env bash
set -euo pipefail

pip install -r requirements.txt
npm ci
mkdir -p bin
if [[ ! -x bin/agy ]]; then
    curl -fsSL https://antigravity.google/cli/install.sh | bash -s -- --dir "$PWD/bin"
fi
bin/agy --version

# Render's native Debian runtime may lack a desktop keyring. Extract the
# signed Debian packages locally, without installing system-wide services.
if ! command -v dbus-daemon >/dev/null || ! command -v gnome-keyring-daemon >/dev/null; then
    cache=$(mktemp -d)
    mkdir -p "$cache/lists/partial" "$cache/archives/partial" bin/keyring
    opts=(-o Debug::NoLocking=1 -o "Dir::State::lists=$cache/lists"
          -o "Dir::Cache::archives=$cache/archives" -o "Dir::Cache=$cache")
    apt-get "${opts[@]}" update
    apt-get "${opts[@]}" --download-only --no-install-recommends -y install dbus-daemon gnome-keyring
    for package in "$cache"/archives/*.deb; do
        dpkg-deb -x "$package" bin/keyring
    done
fi
