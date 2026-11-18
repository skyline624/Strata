"""Writes spiderfoot/static/modules-meta.json: what the brain needs to know about each module (use cases, flags, categories).

SpiderFoot's own /modules endpoint only returns names and descriptions, and its use-case matching is case-sensitive (a "passive"
request matches nothing), so the brain chooses the modules itself. SpiderFoot serves the file at /static/modules-meta.json.
Run from the SpiderFoot source folder at build time; it fails the build if a module no longer imports.
"""
import importlib
import json
import os
import sys

sys.path.insert(0, os.getcwd())
out = []
for filename in sorted(os.listdir("modules")):
    if not (filename.startswith("sfp_") and filename.endswith(".py")) or filename == "sfp_template.py":
        continue
    name = filename[:-3]
    info = getattr(importlib.import_module("modules." + name), name)().asdict()
    out.append(
        {
            "name": name,
            "descr": info["descr"],
            "groups": [g.lower() for g in info["group"]],
            "flags": [f.lower() for f in info["labels"]],
            "cats": info["cats"],
        }
    )

with open("spiderfoot/static/modules-meta.json", "w", encoding="utf-8") as f:
    json.dump(out, f)
print(f"{len(out)} modules")
