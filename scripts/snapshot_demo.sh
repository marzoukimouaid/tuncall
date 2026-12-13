#!/usr/bin/env bash
# Save the read-only API's responses as static files so the public site needs no API or
# database: web/vercel.json rewrites the API paths to web/public/demo/.
# Run against the Compose stack (docker compose up db api), then commit web/public/demo.
set -euo pipefail
get() { curl -fsS "$api$1" | jq -c .; }  # jq ends each file with a newline, as the pre-commit hook wants
api="${API_URL:-http://127.0.0.1:8080}"
out="$(dirname "$0")/../web/public/demo"

[ "$(curl -fsS "$api/config" | jq .read_only)" = true ] || { echo "API is not read-only" >&2; exit 1; }
rm -rf "$out" && mkdir -p "$out/calls" "$out/audio"
get /config > "$out/config.json"
get /calls > "$out/calls.json"
get /analytics > "$out/analytics.json"
for id in $(jq -r '.[].id' "$out/calls.json"); do
  get "/calls/$id" > "$out/calls/$id.json"
  # 64 kbps mono keeps each file under the repo's 500 KB limit (D-84e); plenty for speech
  curl -fsS "$api/calls/$id/audio" | ffmpeg -v error -i pipe: -ac 1 -b:a 64k "$out/audio/$id.mp3"
done
echo "saved $(jq length "$out/calls.json") calls to $out"
