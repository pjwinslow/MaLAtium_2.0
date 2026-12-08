"""Taking a many-chain structure apart, chain by chain.

The case this exists for is a ribosome: 49 protein chains, 7 nucleic ones of
up to 2961 residues, a few hundred ions, 149,338 atoms.  The fixtures here
are tiny, but each test pins a property that only showed up at that scale --
a partner too large to keep whole, a file scanned once per chain instead of
once, an ion that discovery deliberately hides.

No GPU, no torch, no network.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from redaa import assembly as A  # noqa: E402
from redaa import fetch as F  # noqa: E402
from redaa import sites as S  # noqa: E402
from redaa import structure as st  # noqa: E402


def _atom(serial, name, resname, chain, resseq, xyz, record="ATOM  "):
    x, y, z = xyz
    return (
        f"{record}{serial:>5d} {name:^4s} {resname:>3s} {chain}"
        f"{resseq:>4d}    {x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00"
    )


def _assembly_pdb(n_rna=40):
    """Two protein chains, one long nucleic chain, a magnesium and a zinc.

    Chain A runs along x at y=0. Chain B runs alongside at y=5, so the two
    touch. The nucleic chain D runs at y=3.2 but spans FAR further in x than
    either protein, which is the ribosome's situation in miniature: most of
    it is nowhere near the chain being designed.
    """
    lines = []
    serial = 0

    def put(record, name, resname, chain, resseq, xyz):
        nonlocal serial
        serial += 1
        lines.append(_atom(serial, name, resname, chain, resseq, xyz, record))

    for i in range(1, 9):   # chain A, 8 residues
        for nm, dx in ((" N  ", -0.6), (" CA ", 0.0), (" C  ", 0.7)):
            put("ATOM  ", nm, "ALA", "A", i, (3.8 * i + dx, 0.0, 0.0))
    for i in range(1, 6):   # chain B, 5 residues, beside A
        for nm, dx in ((" N  ", -0.6), (" CA ", 0.0), (" C  ", 0.7)):
            put("ATOM  ", nm, "LEU", "B", i, (3.8 * i + dx, 5.0, 0.0))
    # chain D: a long nucleic chain, only its first few residues near A
    for i in range(1, n_rna + 1):
        for k, nm in enumerate((" P  ", " C1'", " N9 ")):
            put("ATOM  ", nm, "  G", "D", i, (3.8 * i, 3.2, 0.3 * k))
    # y=-2.0: 2 A from chain A (y=0) and 7 A from chain B (y=5), so this
    # really does test near-versus-far rather than near-versus-also-near.
    put("HETATM", "MG  ", " MG", "E", 1, (3.8 * 2, -2.0, 0.0))    # near A only
    put("HETATM", "ZN  ", " ZN", "E", 2, (3.8 * 300, 2.0, 0.0))   # far away
    put("HETATM", " O  ", "HOH", "A", 900, (500.0, 500.0, 500.0))
    lines.append("END")
    return "\n".join(lines) + "\n"


def test_inventory_classifies_every_chain():
    inv = {c: (k, n) for c, k, n in A.chain_inventory(_assembly_pdb())}
    assert inv["A"] == ("protein", 8)
    assert inv["B"] == ("protein", 5)
    assert inv["D"] == ("nucleic", 40)
    # The ion chain is neither, and must not be offered as a design target.
    assert inv["E"][0] == "other"
    # Water never appears.
    assert all(k != "water" for k, _n in inv.values())


def test_group_chain_atoms_matches_per_chain_scanning():
    """One pass has to give what fifty-six scans gave.

    _partner_candidates called _chain_atoms once per chain, so a 56-chain
    ribosome was read from end to end 56 times -- and that happened once per
    designed chain, so the decomposition paid it fifty times over. The
    grouping replaced it and must agree with it exactly.
    """
    text = _assembly_pdb()
    grouped = F._group_chain_atoms(text)
    for chain in ("A", "B", "D", "E"):
        lines, residues = F._chain_atoms(text, chain)
        assert grouped[chain][0] == lines, chain
        assert grouped[chain][1] == residues, chain
    assert "HOH" not in {
        n for _l, res in grouped.values() for n in res.values()
    }


def test_crop_keeps_whole_residues_and_drops_the_rest():
    text = _assembly_pdb(n_rna=40)
    prot = [
        l for l in text.splitlines()
        if l.startswith("ATOM") and l[21] == "A"
    ]
    rna = F._chain_atoms(text, "D")[0]
    kept, n_kept, n_dropped = F._crop_to_shell(rna, prot, radius=6.0)
    assert n_kept + n_dropped == 40
    assert 0 < n_kept < 40, (n_kept, n_dropped)
    # Whole residues only: every kept residue keeps all three of its atoms.
    per_res = {}
    for l in kept:
        per_res.setdefault(int(l[22:26]), 0)
        per_res[int(l[22:26])] += 1
    assert set(per_res.values()) == {3}, per_res
    # A radius of 0 is "keep it whole", not "keep nothing".
    assert F._crop_to_shell(rna, prot, radius=0.0)[0] == rna


def test_cropping_does_not_change_the_resolved_interface():
    """The property that makes cropping safe, and the reason for the margin.

    On 7K00 the whole 23S is 2961 residues and 59,338 atoms around a
    38-residue protein; a 10 A crop keeps 77 residues and 1,636 atoms and
    resolves the same interface, position for position. The shell has to be
    wider than the contact cutoff, or a residue just outside it would change
    which contacts are found -- so this checks a 4 A site against a 10 A crop.
    """
    tmp = tempfile.mkdtemp()
    try:
        text = _assembly_pdb(n_rna=60)
        whole = os.path.join(tmp, "whole.pdb")
        cropped = os.path.join(tmp, "cropped.pdb")
        F.prepare(text, whole, chain="A", keep_partners=("D",),
                  partner_radius=0.0)
        rep = F.prepare(text, cropped, chain="A", keep_partners=("D",),
                        partner_radius=10.0)
        assert any("cropped to" in n for n in rep["partner_notes"]), \
            rep["partner_notes"]

        def iface(path):
            recs = st.parse_residues_from_file(
                path, atom_names=None, include_hetatm=True
            )
            site = S.resolve_site(S.parse_site_spec("partner:D@4.0"), recs)
            return site.indices

        assert iface(whole) == iface(cropped)
        assert iface(cropped), "the interface vanished"
        assert os.path.getsize(cropped) < os.path.getsize(whole)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_plan_finds_the_near_ion_and_not_the_far_one():
    """Ions are hidden from ligand discovery on purpose, so planning looks.

    A stray sulfate is not a pocket, which is why ION_COMPONENTS is excluded
    from the candidate list. But magnesium bridges protein-rRNA contacts all
    through a ribosome, and zinc is structural in several of its proteins --
    designing one of those without its zinc site describes a protein that
    does not exist. So planning hunts for ions near the chain specifically.
    """
    plans = {p.chain: p for p in A.plan_chains(_assembly_pdb(), min_residues=4)}
    assert set(plans) == {"A", "B"}, sorted(plans)
    assert plans["A"].ions == ("MG",), plans["A"].ions
    # The zinc is 1,100 A away; proximity is the whole test.
    assert "ZN" not in plans["A"].ions
    assert plans["B"].ions == ()


def test_plan_pairs_each_chain_with_what_touches_it():
    plans = {p.chain: p for p in A.plan_chains(_assembly_pdb(), min_residues=4)}
    a = plans["A"]
    assert "D" in a.nucleic_partners
    assert "B" in a.partners and a.partner_kinds["B"] == "protein"
    # The ion chain is not an interface, however close it sits.
    assert "E" not in a.partners
    spec = a.site_spec()
    assert "partner:D@4.5" in spec
    assert "ligand:MG@3.5" in spec
    # Protein partners can be left out when only the nucleic interface matters.
    only_rna = A.plan_chains(
        _assembly_pdb(), min_residues=4, include_protein_partners=False
    )
    assert all("B" not in p.partners for p in only_rna)


def test_plan_skips_chains_too_short_to_be_worth_designing():
    plans = A.plan_chains(_assembly_pdb(), min_residues=6)
    assert [p.chain for p in plans] == ["A"]   # B has 5 residues


def test_decompose_writes_one_usable_input_per_chain():
    tmp = tempfile.mkdtemp()
    try:
        plans = A.decompose(
            _assembly_pdb(), tmp, name_prefix="asm",
            min_residues=4, verbose=False,
        )
        assert len(plans) == 2
        for p in plans:
            assert p.path and os.path.isfile(p.path), p.describe()
            assert p.name.startswith("asm_")
            assert not p.error, p.error
        a = next(p for p in plans if p.chain == "A")
        assert a.report["n_residues"] == 8
        # The partner came through cropped, and the ion with it.
        kept = {c: (k, n_res) for c, k, n_res, _na, _nc
                in a.report["partners_kept"]}
        assert kept["D"][0] == "nucleic"
        assert kept["D"][1] < 40, kept
        assert a.ions == ("MG",), a.ions
        # And the written file resolves the site its own spec describes.
        recs = st.parse_residues_from_file(
            a.path, atom_names=None, include_hetatm=True
        )
        site = S.resolve_site(S.parse_site_spec(a.site_spec()), recs)
        assert len(site) > 0, a.site_spec()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_limits_are_stated_rather_than_left_to_be_assumed():
    """The gap between "every chain folds" and "the assembly works".

    Nothing in a per-chain result shows that gap, and it is not small, so it
    is written down beside the results.
    """
    tmp = tempfile.mkdtemp()
    try:
        plans = A.decompose(_assembly_pdb(), tmp, min_residues=4, verbose=False)
        # Wrapped for a console, so compare on normalised whitespace.
        text = " ".join(A.describe_limits(plans).split())
        assert "does not establish" in text
        assert "mutually compatible" in text
        assert "rigid context" in text
        # It must not let the reader claim the assembly.
        assert "honest claim is per-chain" in text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    failures = []
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            import traceback

            failures.append((name, exc))
            print(f"  FAIL  {name}: {exc!r}")
            traceback.print_exc()
    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
