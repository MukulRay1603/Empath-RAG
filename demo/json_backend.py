"""Load meteorjson in place of orjson before Gradio is imported.

orjson 3.13.0, which Gradio imports and uses to serialize every response,
has four unpatched memory-safety and key-confusion bugs disclosed on
2026-12-10 (CVE-2026-111182, -111186, -111189, -120506; see
https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/).
No orjson release fixes them. meteorjson is Trail of Bits' fork with the
same API and the fixes. Gradio still declares orjson as a dependency, so
the package stays installed, but this module makes every `import orjson`
in this process get meteorjson, so orjson's code never runs.

Import this module before anything imports gradio.
"""
from __future__ import annotations

import sys

import meteorjson

if "orjson" in sys.modules and sys.modules["orjson"] is not meteorjson:
    raise RuntimeError("orjson was imported before demo/json_backend.py; import this module first")
sys.modules["orjson"] = meteorjson
