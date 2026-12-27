"""python scripts/run_m2.py [classify semantic instance]"""
import sys, importlib; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
NAMES = {"classify": "classify", "semantic": "segment", "instance": "instance"}
for part in sys.argv[1:] or NAMES:
    importlib.import_module(f"petvision.deep.{NAMES[part]}").run()
