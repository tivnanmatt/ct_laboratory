# Single source of the ct_laboratory version (semantic versioning: MAJOR.MINOR.PATCH).
# Bump it in the same commit as the change, and add a line to CHANGELOG.md:
#   PATCH  bug fix, no change to results or to the public interface
#   MINOR  new feature or option; defaults and existing results unchanged
#   MAJOR  a change that alters existing results or breaks an existing call
# setup.py reads this file; Docker images are tagged tivnanmatt/ct-laboratory:<version>.
__version__ = "0.2.0"


def version_info() -> dict:
    """Version plus, when running from a git checkout, the commit and whether the tree has local edits."""
    import os, subprocess
    info = {"version": __version__, "commit": None, "dirty": None}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.isdir(os.path.join(root, ".git")) or os.path.isfile(os.path.join(root, ".git")):
        try:
            run = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True, text=True, timeout=5).stdout.strip()
            info["commit"] = run("rev-parse", "--short", "HEAD") or None
            info["dirty"] = bool(run("status", "--porcelain", "--untracked-files=no"))
        except Exception:
            pass
    return info
