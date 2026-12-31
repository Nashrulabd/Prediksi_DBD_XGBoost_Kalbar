"""Uji otomatis halaman Streamlit (tanpa browser). Jalankan: python scripts/test_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest

root = Path(__file__).resolve().parents[1]
ok = True
for f in sorted((root / "app_pages").glob("*.py")):
    at = AppTest.from_file(str(f), default_timeout=120).run()
    status = "OK" if not at.exception else "GAGAL"
    ok &= not at.exception
    print(f"{status:6} {f.name}", [str(e.value)[:150] for e in at.exception])
sys.exit(0 if ok else 1)
