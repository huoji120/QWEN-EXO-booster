"""Load an explicitly staged training tree without importing the old /workspace package."""
from pathlib import Path
import runpy
import sys


def main():
    source = Path(__file__).resolve().parents[2]
    if any(name == "qwen_exo_booster" or name.startswith("qwen_exo_booster.") for name in sys.modules):
        raise RuntimeError("Training package imported before isolated source selection")
    sys.path.insert(0, str(source / "python"))
    import qwen_exo_booster
    if not Path(qwen_exo_booster.__file__).resolve().is_relative_to(source / "python"):
        raise RuntimeError("Training import escaped admitted source")
    runpy.run_path(str(source / "scripts/qwen_exo/run_native_pipeline.py"), run_name="__main__")


if __name__ == "__main__":
    main()
