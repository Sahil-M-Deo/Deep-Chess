#!/bin/bash
# Play a match between two UCI engines with cutechess-cli (from WSL or Linux).
#
#   ./match.sh ENGINE_A ENGINE_B [GAMES] [TIME] [CONCURRENCY]
#
#   ENGINE_A/B   paths to the engine executables (each is run from its own folder,
#                so an NNUE engine finds the nnue_weights.bin next to it)
#   GAMES        total games, played in pairs with colours swapped (default 40)
#   TIME         "st=5" (5 s per move, default), "tc=120+1" (clock), or "depth=8 tc=inf"
#   CONCURRENCY  games at once (default 4; for timed games keep it below your
#                physical core count, fixed-depth games can use more)
#
# Set CUTECHESS to your cutechess-cli path if it isn't on PATH, e.g.
#   CUTECHESS=~/tools/cutechess-1.5.1-win64/cutechess-cli.exe ./match.sh ...
#
# Example:
#   ./match.sh ../engine/deepchess.exe ../engine/classical.exe 40 st=5 7

set -e
A="$1"; B="$2"; GAMES="${3:-40}"; TIME="${4:-st=5}"; CONC="${5:-4}"
CUTECHESS="${CUTECHESS:-cutechess-cli}"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [ -z "$A" ] || [ -z "$B" ]; then
    sed -n '2,17p' "$0"; exit 1
fi

# cutechess for Windows needs Windows-style paths; native Linux cutechess doesn't.
winpath() { if [[ "$CUTECHESS" == *.exe ]] && command -v wslpath >/dev/null; then wslpath -m "$1"; else echo "$1"; fi; }
abspath() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }

A_ABS=$(abspath "$A"); B_ABS=$(abspath "$B")
NAME_A=$(basename "$(dirname "$A_ABS")")_$(basename "${A_ABS%.*}")
NAME_B=$(basename "$(dirname "$B_ABS")")_$(basename "${B_ABS%.*}")
TIME_OPTS="$TIME"; [[ "$TIME" == st=* ]] && TIME_OPTS="$TIME timemargin=200"

"$CUTECHESS" \
  -engine name="$NAME_A" cmd="$(winpath "$A_ABS")" dir="$(winpath "$(dirname "$A_ABS")")" proto=uci \
  -engine name="$NAME_B" cmd="$(winpath "$B_ABS")" dir="$(winpath "$(dirname "$B_ABS")")" proto=uci \
  -each $TIME_OPTS \
  -openings file="$(winpath "$HERE/openings.epd")" format=epd order=random -repeat \
  -rounds $((GAMES / 2)) -games 2 -concurrency "$CONC" \
  -draw movenumber=40 movecount=8 score=10 -resign movecount=3 score=600 twosided=true \
  -pgnout "match_${NAME_A}_vs_${NAME_B}.pgn"
