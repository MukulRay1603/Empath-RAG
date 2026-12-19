"""Gradio must run on meteorjson, never on the unpatched orjson (see demo/json_backend.py)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECK = """
import sys
sys.path.insert(0, "demo")
import json_backend
import gradio.routes, gradio.utils
from gradio.components import json_component
mods = {gradio.routes.orjson.__name__, gradio.utils.orjson.__name__, json_component.orjson.__name__}
assert mods == {"meteorjson"}, mods
# Payloads shaped like the disclosed dumps() bugs: strings then numbers, nested arrays.
data = [["x" * 300, 1, 2.5, 3] * 50, [[[["a" * 64]]]] * 200]
import json
assert json.loads(gradio.routes.orjson.dumps(data)) == data
print("ok")
"""


def test_gradio_uses_meteorjson():
    out = subprocess.run([sys.executable, "-c", CHECK], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")


def test_import_order_guard():
    code = "import sys; sys.path.insert(0, 'demo'); import orjson; import json_backend"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode != 0 and "imported before" in out.stderr
