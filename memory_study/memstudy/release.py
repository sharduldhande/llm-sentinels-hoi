"""Give the GPU back when a run ends, so a closed laptop does not leave a paid GPU idle.

* Colab: ``google.colab.runtime.unassign()`` releases the VM (verified Nov 28, 2026).
* Runpod: stop the pod named by ``RUNPOD_POD_ID`` with ``runpodctl`` (installed in Runpod pods).
* Anywhere else: nothing to release.
"""

from __future__ import annotations

import os
import shutil
import subprocess


def where() -> str:
    try:
        import google.colab  # noqa: F401

        return "colab"
    except Exception:
        pass
    if os.environ.get("RUNPOD_POD_ID"):
        return "runpod"
    return "other"


def release_gpu(log=print) -> str:
    """Release the runtime. Returns what was done (for the status file)."""
    place = where()
    if place == "colab":
        log("releasing Colab runtime")
        from google.colab import runtime

        runtime.unassign()
        return "colab: unassigned"
    if place == "runpod":
        pod = os.environ["RUNPOD_POD_ID"]
        tool = shutil.which("runpodctl")
        if tool:
            log("stopping Runpod pod")
            r = subprocess.run([tool, "stop", "pod", pod], capture_output=True, text=True)
            if r.returncode == 0:
                return "runpod: runpodctl stop ok"
        key = os.environ.get("RUNPOD_API_KEY")
        if key:  # REST fallback (images without runpodctl)
            import urllib.request

            log("stopping Runpod pod via API")
            req = urllib.request.Request(f"https://rest.runpod.io/v1/pods/{pod}/stop", method="POST",
                                         headers={"Authorization": f"Bearer {key}"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return f"runpod: API stop HTTP {resp.status}"
            except Exception as e:
                return f"runpod: API stop failed ({type(e).__name__})"
        return "runpod: no runpodctl or RUNPOD_API_KEY, pod left running"
    return "other: nothing to release"
