"""Says whether the installed dinkster-aimdo has trim_pool: where it was installed from, the wheel's
hash, the Python names that contain "trim", and the package files that contain the bytes trim_pool."""
import hashlib
import importlib
import importlib.metadata as metadata
import json
import pathlib
import sys
import urllib.parse
import urllib.request

import dinkster_aimdo

root = pathlib.Path(list(dinkster_aimdo.__path__)[0])
distribution = metadata.distribution("dinkster-aimdo")
origin = json.loads(distribution.read_text("direct_url.json") or "{}").get("url", "")
wheel = pathlib.Path(urllib.request.url2pathname(urllib.parse.urlparse(origin).path)) if origin.startswith("file:") else None
names = {}
for path in sorted(root.glob("*.py")):
    module = importlib.import_module(f"dinkster_aimdo.{path.stem}")
    found = sorted(name for name in dir(module) if "trim" in name.lower())
    if found:
        names[path.stem] = found
report = {
    "python": sys.version.split()[0],
    "version": distribution.version,
    "installed_from": origin,
    "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest() if wheel and wheel.is_file() else None,
    "names_with_trim": names,
    "files_with_the_bytes_trim_pool": sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and b"trim_pool" in path.read_bytes()),
}
print(json.dumps(report, indent=1))
