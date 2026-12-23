"""Chạy: python main.py [prepare|rain|temp|all]"""
import sys
from io import TextIOWrapper

from common import prepare
from rain import train as rain
from temperature import train as temperature

# Console Windows mặc định có thể không in được tiếng Việt.
if isinstance(sys.stdout, TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

TASKS = {"prepare": prepare.run, "rain": rain.run, "temp": temperature.run}

task = sys.argv[1] if len(sys.argv) > 1 else "all"
if task != "all" and task not in TASKS:
    sys.exit(__doc__)

for name, run in TASKS.items():
    if task in (name, "all"):
        run()
