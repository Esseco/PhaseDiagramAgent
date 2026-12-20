"""Remote run/dry-run and local read-only result inspection."""

import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--root", required=True)
    run.add_argument("--submit", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--phase", type=int)
    run.add_argument(
        "--recollect-final",
        action="store_true",
        help="recheck completed final-phase results and republish; no GPU submission",
    )
    resume = sub.add_parser(
        "resume", help="preview or submit an approved missing-only startup failure retry"
    )
    resume.add_argument("--root", required=True)
    resume.add_argument("--submit", action="store_true")
    resume.add_argument("--expected-plan")
    resume.add_argument("--exclude-node", action="append", default=[])
    from phase_agent.tools.relax_mc_batch.resume_relax import add_arguments, run_recovery

    add_arguments(
        sub.add_parser("resume-relax", help="Verify recovered Relax results and continue MC")
    )
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--archive", required=True)
    recover = sub.add_parser("recover", help="collect existing verified results only; never submit")
    recover.add_argument("--original-archive", required=True)
    recover.add_argument("--evidence-directory", required=True)
    recover.add_argument("--destination", required=True)
    recover.add_argument("--job-evidence", required=True)
    recover.add_argument("--remote-root", required=True)
    register = sub.add_parser(
        "register-recovery", help="verify and select a collect-only archive; never submit"
    )
    register.add_argument("--state", required=True)
    register.add_argument("--bundle-id", required=True)
    register.add_argument("--archive", required=True)
    args = parser.parse_args(argv)
    if args.command == "resume-relax":
        result = run_recovery(args)
    elif args.command == "resume":
        from phase_agent.tools.relax_mc_batch.resume import resume_batch

        result = resume_batch(
            args.root,
            submit=args.submit,
            expected_plan=args.expected_plan,
            exclude_nodes=args.exclude_node,
        )
    elif args.command == "register-recovery":
        from phase_agent.tools.relax_mc_batch.files import read
        from phase_agent.tools.relax_mc_batch.recovery_receipt import register_recovery

        state = read(args.state)
        record = state["relax_mc_batches"][args.bundle_id]
        result = register_recovery(record, state, args.archive)
    elif args.command == "run":
        from phase_agent.tools.relax_mc_batch.run import run_batch

        result = run_batch(
            args.root,
            submit=args.submit,
            dry_run=args.dry_run,
            phase=args.phase,
            recollect_final=args.recollect_final,
        )
    elif args.command == "recover":
        from pathlib import Path
        from phase_agent.tools.relax_mc_batch.recovery import build_recovery_return

        result = build_recovery_return(
            args.original_archive,
            args.evidence_directory,
            args.destination,
            job_evidence=json.loads(Path(args.job_evidence).read_text(encoding="utf-8")),
            remote_root=args.remote_root,
        )
    else:
        from phase_agent.tools.relax_mc_batch.results import inspect_archive

        result = inspect_archive(args.archive)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 1 if result.get("status") == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
