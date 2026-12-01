"""Run the tests for both graph networks and the donor model without pytest (the cluster env has no dev deps)."""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import test_donor  # noqa: E402
import test_graph  # noqa: E402
import test_split  # noqa: E402

failed = 0
cases = [(f"{net:5s}", getattr(test_graph, n), {"net": net}) for net in ("attn", "gat")
         for n in sorted(dir(test_graph)) if n.startswith("test_")]
cases += [("donor", getattr(test_donor, n), {}) for n in sorted(dir(test_donor)) if n.startswith("test_")]
cases += [("split", getattr(test_split, n), {}) for n in sorted(dir(test_split)) if n.startswith("test_")]
for tag, fn, kw in cases:
    try:
        fn(**kw)
        print(f"ok    {tag} {fn.__name__}")
    except Exception:
        failed += 1
        print(f"FAIL  {tag} {fn.__name__}\n{traceback.format_exc()}")
print(f"{failed} failed" if failed else "all passed")
sys.exit(1 if failed else 0)
