"""Register a non-deployable prompt bundle from validated prompt/model parents."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from evaluators import judge_version
    from prompt_stack.eval_model import (
        installed_model_digest,
        installed_sampling_defaults,
    )
    from prompt_stack.prompt_bundle import (
        prompt_bundle_build_evaluation,
        prompt_bundle_load,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent", required=True, help="frozen prompt/params bundle ID"
    )
    parser.add_argument(
        "--model-from", required=True, help="bundle with the target model tag"
    )
    parser.add_argument("--experiment", required=True)
    parser.add_argument(
        "--source-commit", required=True, help="commit of the source checkout"
    )
    parser.add_argument("--seeds", required=True, nargs=3, type=int)
    parser.add_argument(
        "--persona-file",
        type=Path,
        help="private UTF-8 persona override; all other frozen prompt layers are retained",
    )
    args = parser.parse_args()
    if (
        args.seeds != sorted(args.seeds)
        or any(a + 100 > b for a, b in zip(args.seeds, args.seeds[1:]))
        or not (0 <= args.seeds[0] <= args.seeds[-1] <= 2**31 - 100)
    ):
        parser.error("seeds must define three ordered, disjoint 100-request batches")

    def rev(ref):
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    try:
        commit = rev(args.source_commit)
        if commit != rev("HEAD"):
            parser.error("source commit must match HEAD")
        model = prompt_bundle_load(args.model_from)["params"]["model"]
        ver, parts = judge_version(with_parts=True)
        bundle = prompt_bundle_build_evaluation(
            args.parent,
            args.model_from,
            {
                "experiment": args.experiment,
                "source_commit": commit,
                "judge": {"version": ver, "parts": parts},
                "model_digest": installed_model_digest(model),
                "model_sampling_defaults": installed_sampling_defaults(model),
                "quality_seeds": args.seeds,
            },
            persona_text=(
                args.persona_file.read_text(encoding="utf-8-sig")
                if args.persona_file is not None
                else None
            ),
        )
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(
            f"Evaluation bundle not registered ({type(exc).__name__}).", file=sys.stderr
        )
        return 2
    print(
        json.dumps(
            {
                k: bundle[k]
                for k in (
                    "bundle_id",
                    "fingerprint",
                    "created_at",
                    "params",
                    "evaluation",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
