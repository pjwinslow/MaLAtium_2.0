#!/usr/bin/env python3
"""RedAA finder -- minimal amino-acid alphabet search (ESMFold2-Fast + LigandMPNN).

Finds the smallest amino-acid alphabet from which LigandMPNN can design
sequences that ESMFold2-Fast folds back onto the reference crystal structure.

Acceptance is on TM-score alone (>= MIN_TM_SCORE, default 0.51 -- the
Zhang & Skolnick same-fold-family threshold), because TM is length-normalised
and so means the same thing across a panel spanning 50 to 250 residues. RMSD is
computed for every sequence and used to rank candidates that all clear the TM
gate, but a fixed Angstrom cutoff over that length range is systematically
biased against longer domains, so it is not a gate. pLDDT is always logged and
gated only if USE_PLDDT_GATE is set, as a disorder filter rather than a
quality threshold.

Usage
-----
    python run_redaa.py --test            # single-domain smoke test
    python run_redaa.py                   # run the configured chunk
    python run_redaa.py --print-config    # show resolved settings and exit
    python run_redaa.py --self-test       # full unit-test suite, no GPU needed

Everything is configured by environment variable; see README.md, or run
--print-config for the resolved values.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from redaa.config import RedAAConfig  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="smoke test: first domain, 1 replicate, reduced budgets (~5 min)",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the resolved configuration and exit",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the full unit-test suite (no GPU or model weights needed)",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="override INPUT_PDB_DIR",
    )
    parser.add_argument(
        "--fetch",
        metavar="SPECS",
        default=None,
        help="fetch and prepare inputs before running, e.g. "
        "--fetch '1ubq_A, 2gb1, cath:1cukA01, af:P0DTC2'. Accepts PDB IDs "
        "(optionally _CHAIN and :FIRST-LAST), cath:/af:/pdbe: prefixes, URLs "
        "and local paths. Written to --input-dir.",
    )
    parser.add_argument(
        "--decompose",
        metavar="STRUCTURE",
        default=None,
        help="take a many-chain structure apart and write one prepared input "
        "per protein chain, each with its neighbours (rRNA, touching "
        "proteins, nearby ions) kept as cropped context. A PDB id, a URL or "
        "a local .cif/.pdb path. Use for an assembly a folding model cannot "
        "take whole, such as a ribosome; the ordinary search then runs over "
        "the chains unchanged. Written to --input-dir.",
    )
    parser.add_argument(
        "--decompose-only",
        action="store_true",
        help="with --decompose, write the inputs and exit without searching",
    )
    parser.add_argument(
        "--min-chain-residues",
        type=int,
        default=30,
        help="with --decompose, skip protein chains shorter than this "
        "(default 30)",
    )
    parser.add_argument(
        "--partner-radius",
        type=float,
        default=None,
        help="with --decompose, keep partner-chain residues within this many "
        "Angstroms of the designed chain (default 10). A whole rRNA chain is "
        "thousands of residues; the shell that matters is a hundred.",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="with --fetch, prepare the inputs and exit without searching",
    )
    parser.add_argument(
        "--chain",
        default=None,
        help="with --fetch, chain to use for any spec that does not name one",
    )
    parser.add_argument(
        "--inverse-fold",
        nargs="?",
        const="",
        default=None,
        metavar="ALPHABET",
        help="design many sequences from a finished alphabet and fold them, "
        "instead of searching. With no argument, uses the alphabet the "
        "resumed run settled on (pruned if there is one); give letters such "
        "as GLV to override. Writes INVERSE_FOLD.csv and .fasta.",
    )
    parser.add_argument(
        "--inverse-seqs", type=int, default=None,
        help="with --inverse-fold, how many sequences to design (default: at "
        "least 50)",
    )
    parser.add_argument(
        "--inverse-folds", type=int, default=None,
        help="with --inverse-fold, how many of them to fold "
        "(default: NUM_SEQS_TO_FOLD)",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="run one of everything -- load both models, featurise, design, "
        "fold, measure, and hold the site fixed once -- then stop. About a "
        "minute, and it is where an integration problem shows up instead of "
        "forty minutes into a real run.",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="describe the verified functional-site test cases and exit",
    )
    parser.add_argument(
        "--preset",
        default=None,
        metavar="KEY",
        help="configure a site test case by key (see --list-presets). Sets the "
        "site spec, the ligands to keep and the MPNN model type, and supplies "
        "the structure to --fetch when none is given.",
    )
    parser.add_argument(
        "--preview-site",
        action="store_true",
        help="resolve the configured site against every prepared input, print "
        "it and exit. Worth doing before any long run: a site spec is the one "
        "setting that can be wrong without the run noticing.",
    )
    parser.add_argument(
        "--chunk-index",
        type=int,
        default=None,
        help="override CHUNK_INDEX (defaults to SLURM_ARRAY_TASK_ID if set)",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=None, help="override CHUNK_SIZE"
    )
    parser.add_argument(
        "--replicates", type=int, default=None, help="override NUM_REPLICATES"
    )
    args = parser.parse_args(argv)

    if args.list_presets:
        from redaa.sites import describe_presets

        print("Verified functional-site test cases:\n")
        print(describe_presets())
        print(
            "\nUse one with, for example:\n"
            "  python run_redaa.py --preset tev --fetch-only\n"
            "  SEARCH_MODE=site_aware python run_redaa.py --preset tev\n"
        )
        return 0

    if args.self_test:
        from tests import (
            test_assembly,
            test_colab,
            test_fetch,
            test_mpnn,
            test_notebook,
            test_pipeline,
            test_search,
            test_sites,
            test_slurm,
            test_structure,
        )

        failed = 0
        for label, module in (
            ("structural metrics", test_structure),
            ("search and chemistry", test_search),
            ("fetching and input prep", test_fetch),
            ("functional sites", test_sites),
            ("assembly decomposition", test_assembly),
            ("mpnn integration", test_mpnn),
            ("batch scripts", test_slurm),
            ("colab helpers", test_colab),
            ("colab notebook", test_notebook),
            ("pipeline orchestration", test_pipeline),
        ):
            print(f"\n=== {label} ===")
            # Every suite runs in this one process, and most settings here
            # are read from the environment, so a suite that sets one can
            # change what a later suite is testing. That is not a
            # hypothetical: a colab helper that configures a site left
            # SEARCH_MODE and SITE_SPEC behind, and the pipeline suite then
            # failed only in the combined run and passed on its own, which is
            # the worst way for a test to break. Each suite gets the
            # environment it would have had on its own.
            before = dict(os.environ)
            try:
                failed |= module.main()
            finally:
                leaked = sorted(
                    k for k in set(os.environ) | set(before)
                    if os.environ.get(k) != before.get(k)
                )
                if leaked:
                    print(
                        f"  note: {label} changed {', '.join(leaked)}; "
                        "restored for the next suite"
                    )
                os.environ.clear()
                os.environ.update(before)
        print("\nALL SUITES PASSED" if not failed else "\nSOME SUITES FAILED")
        return failed

    cfg = RedAAConfig()

    # A SLURM array task id is the natural chunk index; honour it unless the
    # environment or the command line says otherwise.
    array_id = os.environ.get("SLURM_ARRAY_TASK_ID")
    if args.chunk_index is not None:
        cfg.chunk_index = args.chunk_index
    elif array_id and "CHUNK_INDEX" not in os.environ:
        cfg.chunk_index = int(array_id)

    if args.input_dir:
        cfg.input_pdb_dir = args.input_dir
    if args.chunk_size is not None:
        cfg.chunk_size = args.chunk_size
    if args.replicates is not None:
        cfg.num_replicates = args.replicates
    if args.test:
        cfg.apply_test_mode()
        print("\n*** TEST MODE: first domain, 1 replicate, reduced budgets ***\n")

    # A preset supplies the site, its ligands and the MPNN model type, and
    # the structure to fetch when none was named. Anything set explicitly on
    # the command line or in the environment still wins.
    keep_ligands = cfg.keep_ligand_tuple
    keep_partners = cfg.keep_partner_tuple
    if args.preset:
        from redaa.sites import preset as _load_preset

        chosen = _load_preset(args.preset)
        print(chosen.describe())
        print()
        cfg.site_preset = chosen.key
        if not cfg.site_spec:
            cfg.site_spec = chosen.site_spec
        if not keep_ligands:
            keep_ligands = chosen.keep_ligands
            cfg.site_keep_ligands = ",".join(chosen.keep_ligands)
        if not keep_partners:
            keep_partners = chosen.keep_partners
            cfg.site_keep_partners = ",".join(chosen.keep_partners)
        # A case whose two halves need different policies says so, and the
        # blanket default would quietly make its search meaningless.
        # Settings this case needs that the blanket defaults get wrong.
        # Anything already set in the environment wins, so a preset is a
        # starting point rather than an override.
        applied = []
        for key, value in chosen.settings:
            if key in os.environ:
                continue
            cfg.apply_env_setting(key, value)
            applied.append(f"{key}={value}")
        if applied:
            print(
                "NOTE: this preset also sets " + ", ".join(applied)
                + ".\n      See --list-presets for why.\n"
            )
        if "MPNN_MODEL_TYPE" not in os.environ:
            cfg.mpnn_model_type = chosen.mpnn_model_type
        if args.fetch is None:
            args.fetch = chosen.fetch_spec
        if cfg.search_mode == "alphabet_only":
            print(
                "NOTE: SEARCH_MODE is alphabet_only, so the site would be "
                "ignored.\n      Set SEARCH_MODE=site_aware or "
                "SEARCH_MODE=scaffold_then_site to use it.\n"
            )

    if args.decompose:
        from redaa import assembly as asmmod
        from redaa import fetch as fetchmod

        print(f"Decomposing {args.decompose} into {cfg.input_pdb_dir}\n")
        try:
            parsed = fetchmod.parse_spec(args.decompose)
            raw = fetchmod.download(
                parsed, os.path.join(cfg.input_pdb_dir, "_raw")
            )
            text = fetchmod.read_structure_text(raw)
        except (fetchmod.FetchError, ValueError) as exc:
            print(f"could not read {args.decompose}: {exc}")
            return 1
        inv = asmmod.chain_inventory(text)
        kinds: dict[str, int] = {}
        for _c, kind, _n in inv:
            kinds[kind] = kinds.get(kind, 0) + 1
        print(
            "chains: "
            + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))
        )
        plans = asmmod.decompose(
            text, cfg.input_pdb_dir,
            name_prefix=parsed.name,
            min_residues=args.min_chain_residues,
            partner_radius=(
                asmmod.DEFAULT_PARTNER_RADIUS if args.partner_radius is None
                else args.partner_radius
            ),
        )
        written = [p for p in plans if p.path]
        if not written:
            print("\nNo chains could be prepared.")
            return 1
        print("\n" + asmmod.describe_plans(written))
        print("\n" + asmmod.describe_limits(plans))
        if args.decompose_only:
            return 0
        print()
    elif args.decompose_only:
        parser.error("--decompose-only requires --decompose")

    if args.fetch:
        from redaa.colab import describe_inputs, gather_inputs

        print(f"Preparing inputs in {cfg.input_pdb_dir}\n")
        reports = gather_inputs(
            specs=args.fetch, input_dir=cfg.input_pdb_dir, chain=args.chain,
            keep_ligands=keep_ligands or None,
            keep_partners=keep_partners or None,
        )
        if not reports:
            print("\nNo inputs could be prepared.")
            return 1
        print("\n" + describe_inputs(reports))
        if args.fetch_only:
            return 0
        print()
    elif args.fetch_only:
        parser.error("--fetch-only requires --fetch")

    if args.preview_site:
        from redaa.colab import preview_sites

        if not cfg.site_spec:
            parser.error("--preview-site needs SITE_SPEC or --preset")
        print(f"Resolving {cfg.site_spec!r} against {cfg.input_pdb_dir}\n")
        print(
            preview_sites(
                cfg.input_pdb_dir, cfg.site_spec,
                chain=cfg.site_chain or None,
                contact_max=cfg.site_contact_max,
            )
        )
        return 0

    problems = cfg.validate()
    if problems:
        print("Configuration problems:")
        for line in problems:
            print(f"  - {line}")
        return 1

    if args.print_config:
        print("Resolved configuration:")
        print(cfg.describe())
        return 0

    from redaa.pipeline import Pipeline

    if args.preflight:
        return Pipeline(cfg).preflight()

    if args.inverse_fold is not None:
        Pipeline(cfg).inverse_fold(
            alphabet=args.inverse_fold or None,
            num_seq=args.inverse_seqs,
            n_folds=args.inverse_folds,
        )
        return 0

    return Pipeline(cfg).run()


if __name__ == "__main__":
    raise SystemExit(main())
