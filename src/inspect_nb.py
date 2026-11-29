"""Inspect executed cells and outputs of a Jupyter notebook."""
import json
import sys

for path in sys.argv[1:]:
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    print(f"=== {path} ({len(nb['cells'])} cells) ===")
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ec = c.get("execution_count")
            print(f"--- Cell {i} (exec={ec}) ---")
            for o in c.get("outputs", []):
                ot = o.get("output_type")
                if ot == "stream":
                    print("".join(o.get("text", [])))
                elif ot in ("execute_result", "display_data"):
                    d = o.get("data", {})
                    if "text/plain" in d:
                        txt = "".join(d["text/plain"]) if isinstance(d["text/plain"], list) else str(d["text/plain"])
                        print(txt[:1500])
                    for k in d:
                        if k.startswith("image/"):
                            print(f"[{k}: {len(str(d[k]))} chars]")
                elif ot == "error":
                    print("ERROR:", o.get("ename"), o.get("evalue"))
