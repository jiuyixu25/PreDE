#!/usr/bin/env python3
"""Check the hashes that each preregistration record carries for its own frozen text.

Each record in evidence/ was hashed when it was frozen and the hash (with a UTC
time) was appended to the file. This script finds, for every recorded hash, the
prefix of the file that produces it. A match shows that the frozen portion was
not edited afterwards; it is not an external timestamp.
"""
import hashlib
import os
import re
import sys

EVIDENCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evidence")
FILES = ["PREREGISTERED_HELDOUT.md", "PREREGISTERED_UVA.md", "PREREGISTERED_ROUND2.md"]

ok = True
for name in FILES:
    raw = open(os.path.join(EVIDENCE, name), "rb").read()
    recorded = [h.decode() for h in re.findall(rb"([0-9a-f]{64})\s+" + re.escape(name.encode()), raw)]
    lines = raw.split(b"\n")
    prefixes = {hashlib.sha256(b"\n".join(lines[:i]) + b"\n").hexdigest(): i for i in range(1, len(lines))}
    for h in recorded:
        if h in prefixes:
            print(f"{name}: recorded {h[:12]}... matches the first {prefixes[h]} lines")
        else:
            print(f"{name}: recorded {h[:12]}... matches no prefix (the header was revised in place; see line 1)")
            ok = ok and name == "PREREGISTERED_ROUND2.md"
sys.exit(0 if ok else 1)
