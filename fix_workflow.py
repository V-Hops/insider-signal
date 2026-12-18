"""One-off: update the 'git add' line in .github/workflows/daily.yml so the daily job also commits
vendor_candidates.csv and digest.md. Safe to run twice."""
import pathlib
import re

p = pathlib.Path(".github/workflows/daily.yml")
s = p.read_text(encoding="utf-8")
new = ("for f in form4_recent.csv.gz form4_seen.csv.gz forward_log.csv vendor_candidates.csv congress_recent.csv digest.md; "
       "do if [ -f data/$f ]; then git add data/$f; fi; done")
if new in s:
    print("already updated")
else:
    s2, n = re.subn(r"git add data/form4_recent[^\n]*", lambda m: new, s)
    if n != 1:
        raise SystemExit("could not find the line to replace; nothing changed")
    p.write_bytes(s2.replace("\r\n", "\n").encode("utf-8"))
    print("workflow updated")
