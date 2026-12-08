"""Take a many-chain structure apart so each chain can be minimised on its own.

A ribosome is the case this exists for: 7K00 is 49 protein chains of 38-271
residues, 7 nucleic chains of up to 2961, 309 magnesium ions and two
structural zincs, 149,338 atoms in all.  Two things follow from those numbers
and shape everything here.

The first is that the whole thing cannot be folded.  10,661 protein residues
plus 4,400 nucleotides is far past any single-sequence predictor, and past a
complex predictor too.  So "work on the assembly" cannot mean "fold the
assembly"; it means minimise each chain in the context of its real
neighbours, and judge the result per chain plus at the interfaces.  What that
buys and what it does not is written out in ``describe_limits``.

The second is that a neighbour has to be cropped.  Each protein chain sees a
median of 39 nucleotides of rRNA within 5 A; keeping the 23S whole instead
gives 59,338 atoms of context around a 38-residue design target, in which the
target is 0.06% of the atoms.  Cropping to a 10 A shell keeps 77 residues and
1,636 atoms and resolves exactly the same interface, position for position.

The assembly is never held in PDB format: at 149,338 atoms it cannot be, the
format's serial field stops at 99,999, and RCSB serves no PDB file for these
entries at all.  Each chain's prepared input is small, and that is the only
thing written out.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import fetch as F
from .sites import ION_COMPONENTS, NUCLEIC_COMPONENTS


# A partner is cropped to this shell by default. 10 A rather than the 4.5 A a
# site is usually defined at: the shell has to be wider than the contact
# definition, or a residue just outside it would change which contacts are
# found. Measured on 7K00, 10 A gives the same resolved interface as keeping
# the chain whole.
DEFAULT_PARTNER_RADIUS = 10.0
# Ions worth keeping when they sit against the designed chain. Magnesium
# bridges protein-rRNA contacts throughout a ribosome, and zinc is structural
# in several ribosomal proteins -- designing one of those without its zinc
# site produces a sequence for a protein that does not exist.
DEFAULT_IONS = ("MG", "ZN", "K")


@dataclass
class ChainPlan:
    """One designable chain and the context it needs."""

    chain: str
    n_residues: int
    partners: tuple[str, ...] = ()
    partner_kinds: dict[str, str] = field(default_factory=dict)
    partner_contacts: dict[str, int] = field(default_factory=dict)
    ions: tuple[str, ...] = ()
    path: str = ""
    name: str = ""
    report: dict = field(default_factory=dict)
    error: str = ""

    @property
    def nucleic_partners(self) -> tuple[str, ...]:
        return tuple(
            c for c in self.partners if self.partner_kinds.get(c) == "nucleic"
        )

    def site_spec(self, cutoff: float = 4.5, ion_cutoff: float = 3.5) -> str:
        """A site spec for this chain, derived from what is actually near it."""
        bits = [f"partner:{c}@{cutoff:g}" for c in self.partners]
        bits += [f"ligand:{i}@{ion_cutoff:g}" for i in self.ions]
        return " ".join(bits)

    def describe(self) -> str:
        parts = [f"chain {self.chain}: {self.n_residues} residues"]
        if self.partners:
            parts.append(
                "partners " + ", ".join(
                    f"{c}({self.partner_kinds.get(c, '?')[:4]},"
                    f"{self.partner_contacts.get(c, 0)}c)"
                    for c in self.partners
                )
            )
        if self.ions:
            parts.append("ions " + ",".join(self.ions))
        if self.error:
            parts.append(f"ERROR {self.error}")
        return "; ".join(parts)


def chain_inventory(text: str) -> list[tuple[str, str, int]]:
    """``(chain, kind, n_residues)`` for every chain, protein and otherwise."""
    grouped = F._group_chain_atoms(text)
    out = []
    for chain, (_lines, residues) in grouped.items():
        if not residues:
            continue
        out.append((chain, F._classify_chain(list(residues.values())),
                    len(residues)))
    return out


def plan_chains(
    text: str,
    min_residues: int = 30,
    min_contacts: int = 1,
    contact_cutoff: float = 6.0,
    ions: tuple[str, ...] = DEFAULT_IONS,
    ion_radius: float = 4.0,
    include_protein_partners: bool = True,
) -> list[ChainPlan]:
    """Work out, for every designable protein chain, what context it needs.

    Nothing is written; this is the survey step, and it is worth looking at
    before committing a GPU to forty-nine searches.
    """
    import numpy as np

    grouped = F._group_chain_atoms(text)
    kinds = {
        c: F._classify_chain(list(res.values()))
        for c, (_l, res) in grouped.items() if res
    }
    plans: list[ChainPlan] = []
    want_ions = {i.upper() for i in ions}

    # Every ion in the assembly, once. A ribosome has a few hundred, against
    # 142,090 atom lines: rescanning the file per designed chain turned a
    # survey into minutes of work for no new information.
    ion_names: list[str] = []
    ion_xyz: list[tuple[float, float, float]] = []
    if want_ions:
        for _c, (olines, _res) in grouped.items():
            for line in olines:
                name = line[17:20].strip().upper()
                if name not in want_ions:
                    continue
                xyz = F._atom_xyz(line)
                if xyz is not None:
                    ion_names.append(name)
                    ion_xyz.append(xyz)
    ion_arr = np.asarray(ion_xyz, dtype=np.float64) if ion_xyz else None

    for chain, kind in kinds.items():
        if kind != "protein":
            continue
        lines, residues = grouped[chain]
        n_res = sum(1 for n in residues.values() if n in F.AA3_TO_1)
        if n_res < min_residues:
            continue
        prot_lines = [
            l for l in lines
            if l.startswith("ATOM") and l[17:20].strip() in F.AA3_TO_1
        ]
        found = F._partner_candidates(
            text, chain, prot_lines, contact_cutoff, grouped=grouped
        )
        partners = []
        p_kinds, p_contacts = {}, {}
        for c, k, _n, n_con in found:
            if n_con < min_contacts:
                continue
            if k == "protein" and not include_protein_partners:
                continue
            if k == "other":
                continue  # a bag of heteroatoms is not an interface
            partners.append(c)
            p_kinds[c] = k
            p_contacts[c] = n_con

        # Ions sitting against this chain, found rather than assumed: the
        # discovery path leaves ions out on purpose (a stray sulfate is not a
        # pocket), so they have to be looked for here.
        near_ions: set[str] = set()
        prot = np.asarray(
            [xyz for xyz in (F._atom_xyz(l) for l in prot_lines)
             if xyz is not None], dtype=np.float64
        )
        if len(prot) and ion_arr is not None:
            d2 = ((ion_arr[:, None, :] - prot[None, :, :]) ** 2).sum(axis=2)
            hit = d2.min(axis=1) <= ion_radius * ion_radius
            near_ions = {n for n, h in zip(ion_names, hit) if h}
        plans.append(ChainPlan(
            chain=chain, n_residues=n_res,
            partners=tuple(partners), partner_kinds=p_kinds,
            partner_contacts=p_contacts,
            ions=tuple(sorted(near_ions)),
        ))
    plans.sort(key=lambda p: (-p.n_residues, p.chain))
    return plans


def decompose(
    text: str,
    out_dir: str,
    name_prefix: str = "",
    partner_radius: float = DEFAULT_PARTNER_RADIUS,
    verbose: bool = True,
    **plan_kwargs,
) -> list[ChainPlan]:
    """Write one prepared input per designable protein chain.

    Each carries its own chain as the design target and its neighbours --
    rRNA, touching proteins, nearby ions -- as cropped context, so the
    ordinary per-domain search can then run over all of them unchanged.
    """
    plans = plan_chains(text, **plan_kwargs)
    os.makedirs(out_dir, exist_ok=True)
    if verbose:
        print(f"{len(plans)} designable protein chain(s)")

    for plan in plans:
        stem = f"{name_prefix}{'_' if name_prefix else ''}{plan.chain}"
        plan.name = stem
        path = os.path.join(out_dir, f"{stem}.pdb")
        try:
            report = F.prepare(
                text, path, chain=plan.chain,
                keep_ligands=plan.ions or None,
                keep_partners=plan.partners or None,
                partner_radius=partner_radius,
                spec=f"{name_prefix or 'assembly'}_{plan.chain}",
            )
        except F.FetchError as exc:
            plan.error = str(exc)
            if verbose:
                print(f"  SKIP  {stem}: {exc}")
            continue
        plan.path = path
        plan.report = report
        # What was kept may be less than what was asked for.
        plan.partners = tuple(c for c, *_ in report.get("partners_kept") or [])
        plan.ions = tuple(c for c, _n in report.get("ligands_kept") or [])
        if verbose:
            kept = report.get("partners_kept") or []
            ctx = ", ".join(
                f"{c} {n_res}res/{n_at}at" for c, _k, n_res, n_at, _n in kept
            ) or "none"
            print(
                f"  ok    {stem}: {report['n_residues']} residues, "
                f"context {ctx}"
                + (f", ions {','.join(plan.ions)}" if plan.ions else "")
            )
    return plans


def describe_plans(plans: list[ChainPlan]) -> str:
    """A table of what decomposition found, for a notebook cell."""
    rows = [("chain", "residues", "nucleic", "protein", "ions", "site spec")]
    for p in plans:
        nuc = ",".join(p.nucleic_partners) or "-"
        pro = ",".join(
            c for c in p.partners if p.partner_kinds.get(c) == "protein"
        ) or "-"
        rows.append((
            p.chain, str(p.n_residues), nuc, pro,
            ",".join(p.ions) or "-", p.site_spec() or "-",
        ))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    out = []
    for i, row in enumerate(rows):
        out.append("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if i == 0:
            out.append("  ".join("-" * w for w in widths))
    return "\n".join(out)


def describe_limits(plans: list[ChainPlan]) -> str:
    """What a per-chain decomposition can and cannot establish.

    Worth printing next to the results, because the gap between "every chain
    folds and keeps its interface" and "the assembly works" is not small, and
    nothing in the output makes it visible on its own.
    """
    n = len([p for p in plans if p.path])
    total = sum(p.n_residues for p in plans if p.path)
    nucleic = sorted({c for p in plans for c in p.nucleic_partners})
    lines = [
        f"Decomposed into {n} chains, {total} residues in all.",
        "",
        "What a per-chain run establishes:",
        "  - each chain, on its own, folds to its reference from the reduced",
        "    alphabet, and holds the residues its interfaces need;",
        "  - each chain was designed against its REAL neighbours, since the",
        f"    cropped rRNA and ions are in MPNN's atom context"
        + (f" ({', '.join(nucleic)})" if nucleic else ""),
        "    -- so the interfaces are not designed blind.",
        "",
        "What it does not establish:",
        "  - that the chains are mutually compatible. Each is folded alone,",
        "    and the backbone is fixed, so the assembly's geometry is the",
        "    reference's by construction rather than by prediction.",
        "  - that the rRNA still folds around them. The rRNA is rigid",
        "    context here; it is never redesigned or re-predicted.",
        f"  - anything requiring the whole complex to be folded. {total}",
        "    residues of protein plus the rRNA is past every predictor,",
        "    which is why this is per chain in the first place.",
        "",
        "The honest claim is per-chain: 'each of these chains can be written",
        "in N letters and still present its interface', not 'here is a",
        "reduced-alphabet ribosome'.",
    ]
    return "\n".join(lines)
