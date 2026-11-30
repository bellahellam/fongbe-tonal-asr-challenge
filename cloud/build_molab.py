"""Build the single-file molab notebook that carries the `asr` package.

    python cloud/build_molab.py      -> cloud/molab_phase3.py   (E01–E03 runner)
                                     -> cloud/molab_e04.py      (E04 runner; upload this one file to molab)

molab cannot see this folder, so the notebook embeds the package source verbatim, writes it to disk on the
machine, downloads the hub copies of the CSVs and checks them against the local fingerprints (asr/__init__.py).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {f"asr/{p.name}": p.read_text() for p in sorted((ROOT / "asr").glob("*.py"))}
for template, name in (("molab_template.py", "molab_phase3.py"), ("molab_e04_template.py", "molab_e04.py")):
    out = ROOT / "cloud" / name
    out.write_text((ROOT / "cloud" / template).read_text().replace("__ASR_FILES__", repr(FILES)))
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB, {len(FILES)} embedded files)")
