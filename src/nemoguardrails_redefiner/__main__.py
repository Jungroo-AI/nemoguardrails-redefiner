"""`python -m nemoguardrails_redefiner init CONFIG_DIR`: add the ReDefiNER flows and actions to a config folder."""

from __future__ import annotations

import argparse
import sys
from importlib.resources import files
from pathlib import Path

CONFIG_PY = '''from nemoguardrails_redefiner import register


def init(app):
    register(app)
'''

CONFIG_PY_LINES = "from nemoguardrails_redefiner import register\n\n# inside init(app):\n    register(app)\n"


def flows(colang: str) -> str:
    """The flow file for Colang "1.0" or "2.x"."""
    return files("nemoguardrails_redefiner").joinpath("flows.co" if colang == "1.0" else "flows_v2.co").read_text()


def init_config(config_dir: Path, colang: str = "1.0") -> list[str]:
    """Write redefiner.co and, when the folder has none, config.py. Never overwrites; returns what it did."""
    if config_dir.exists() and not config_dir.is_dir():
        raise SystemExit(f"{config_dir} is not a folder")
    config_dir.mkdir(parents=True, exist_ok=True)
    done = []
    flow_file = config_dir / "redefiner.co"
    if flow_file.exists():
        done.append(f"kept {flow_file} (it already exists)")
    else:
        flow_file.write_text(flows(colang), encoding="utf-8")
        done.append(f"wrote {flow_file} (Colang {colang})")
    config_py = config_dir / "config.py"
    if not config_py.exists():
        config_py.write_text(CONFIG_PY, encoding="utf-8")
        done.append(f"wrote {config_py}")
    elif "nemoguardrails_redefiner" in config_py.read_text(encoding="utf-8"):
        done.append(f"kept {config_py} (it already registers the actions)")
    else:
        done.append(f"{config_py} exists: add these lines to it yourself\n{CONFIG_PY_LINES}")
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nemoguardrails_redefiner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="add the ReDefiNER flows and actions to a NeMo Guardrails config folder")
    p.add_argument("config_dir", type=Path)
    p.add_argument("--colang", choices=["1.0", "2.x"], default="1.0", help="Colang version of the config (1.0)")
    f = sub.add_parser("flows", help="print the flow file")
    f.add_argument("--colang", choices=["1.0", "2.x"], default="1.0")
    args = ap.parse_args(argv)
    if args.cmd == "flows":
        sys.stdout.write(flows(args.colang))
    else:
        print("\n".join(init_config(args.config_dir, args.colang)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
