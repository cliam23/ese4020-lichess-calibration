"""Stream a Lichess .pgn.zst, keep only the header lines run_all.sh keeps, and
write them to stdout (a Python stand-in for `zstd -dc | grep -E "$KEEP"`).

Usage: python -I src/zst_headers.py file.pgn.zst | python -I src/parse_headers.py out.csv
"""

import io
import re
import sys

import zstandard

KEEP = re.compile(r'^\[(Event|White|Black|UTCDate|Result|WhiteElo|BlackElo|WhiteRatingDiff|BlackRatingDiff|TimeControl|Termination) "')

with open(sys.argv[1], "rb") as fh:
    reader = zstandard.ZstdDecompressor().stream_reader(fh)
    out = sys.stdout
    for line in io.TextIOWrapper(reader, encoding="utf-8", errors="replace"):
        if KEEP.match(line):
            out.write(line)
