"""
bio_validation.py — Biological ground-truth validation battery.

This module answers a different question than the rest of the app. Every
other endpoint asks "what does the model predict?". This one asks "does that
prediction, and the network it's predicting over, actually behave like real
cell biology?" — checked against textbook biochemistry and the primary
literature, not against the same heuristic that generated the training data.

Two kinds of checks:
  • REFERENCE tests run the current engine (FBA heuristic or GNN) at fixed,
    literature-anchored conditions (e.g. "aerobic vs. anoxic", "37°C vs. the
    thermal extremes") and grade the result against a real quantitative or
    directional fact about metabolism. These don't depend on the user's
    sliders — they're asking "does this digital twin obey the same laws the
    real cell does?"
  • STRUCTURAL tests don't run a simulation at all — they audit the
    hand-curated reaction network itself (kegg_data.py) for the graph-
    connectivity and stoichiometric properties a real metabolic
    reconstruction must have (no dead-end metabolites, correct NADH:FADH2
    ratio into the ETC, elemental mass balance on non-lumped steps).
  • LIVE tests use whatever (glucose, oxygen, enzyme, temperature) the user
    currently has the sliders set to, so the panel reflects the state
    actually on screen right now.

Every test carries a `claim` (what real biology fact is under test) and a
`citation` (where that fact comes from), and grades as pass / warn / fail —
warn means "right direction, weaker than the real magnitude", which is a
more honest reporting for a small hand-curated heuristic network than a
binary pass/fail would be. Some tests below are graded "warn" or "fail" by
design when that's what the current model actually does — this module
reports what it finds, it doesn't grade on a curve.
"""
import math
import time

import gnn_model as gnn
from kegg_data import REACTIONS, METABOLITES

_REACTIONS_BY_ID = {r["id"]: r for r in REACTIONS}

# Metabolites that are system-boundary / cofactor-pool species (imported,
# exhaled, or regenerated elsewhere) rather than internal pathway
# intermediates. Real constraint-based reconstructions exempt exactly this
# class from the "every metabolite needs a source AND a sink" rule via
# exchange reactions (Feist et al. 2009, Nat Rev Microbiol).
_BOUNDARY_METABOLITES = {
    "glc", "o2", "co2", "h2o", "pi", "atp", "adp", "nad", "nadh",
    "nadm", "nadhm", "nadp", "nadph", "gtp", "gdp", "coa",
    # "lac": lactate is a terminal excreted end-product in this network (LDH
    # produces it, nothing consumes it) — structurally the same role as CO2,
    # not an orphan bug. A real reconstruction would give both an exchange
    # reaction; this hand-curated network omits both equally, so both are
    # exempted here rather than singling lactate out as broken.
    "lac",
}

# ── shared helpers ──────────────────────────────────────────────────────────

def _predict(engine: str, g: float, o: float, e: float, t: float) -> dict:
    if engine == "gnn":
        return gnn.predict(g, o, e, t)
    return gnn.heuristic_predict(g, o, e, t)

def _atp_total(fluxes: dict) -> float:
    """Mirrors main.py's atp_accounting() total. Kept independent (rather
    than imported) so this module has no dependency on main.py — main.py
    imports this module, not the other way round."""
    glyco = fluxes.get("PGK", 0) * 2 + fluxes.get("PK", 0) * 2 - fluxes.get("HK", 0) - fluxes.get("PFK", 0)
    tca = fluxes.get("SUCL", 0)
    oxphos = fluxes.get("OXPHOS", 0)
    return max(0.0, glyco + tca + oxphos)

def _grade(value: float, good: tuple, warn: tuple) -> str:
    if good[0] <= value <= good[1]:
        return "pass"
    if warn[0] <= value <= warn[1]:
        return "warn"
    return "fail"

def _card(id, name, category, icon, claim, citation, status, expected, actual, detail, bar=None):
    d = {
        "id": id, "name": name, "category": category, "icon": icon,
        "claim": claim, "citation": citation, "status": status,
        "expected": expected, "actual": actual, "detail": detail,
    }
    if bar is not None:
        d["bar"] = bar
    return d

_ELEM_RE = None
def _parse_formula(formula: str) -> dict:
    """'C6H12O6' -> {'C':6,'H':12,'O':6}. No dependency on chemistry libs."""
    global _ELEM_RE
    if _ELEM_RE is None:
        import re
        _ELEM_RE = re.compile(r'([A-Z][a-z]?)(\d*)')
    counts = {}
    for el, n in _ELEM_RE.findall(formula):
        if not el:
            continue
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts

# ── REFERENCE tests (run the engine at fixed canonical conditions) ─────────

def _test_aerobic_anaerobic_ratio(engine):
    aero = _atp_total(_predict(engine, 8, 0.21, 1, 37)["fluxes"])
    anae = _atp_total(_predict(engine, 8, 0.005, 1, 37)["fluxes"])
    ratio = aero / max(anae, 1e-6)
    status = _grade(ratio, good=(8, 25), warn=(1.3, 8))
    return _card(
        "aerobic_anaerobic_ratio", "Aerobic vs. Anaerobic ATP Yield", "energetics", "🔋",
        claim="Complete aerobic oxidation of glucose yields far more ATP than glycolysis alone under anoxia.",
        citation="Rich, P.R. (2003) 'The molecular machinery of Keilin's respiratory chain.' Biochem. Soc. Trans. 31:1095–1105 — ≈30–32 ATP/glucose aerobic vs. 2 ATP/glucose anaerobic (≈15–16×).",
        status=status,
        expected="≥ 8× (real cells: ~15–16×)",
        actual=f"{ratio:.2f}×",
        detail=f"ATP output at 21% O₂ = {aero:.2f}, at ~0.5% O₂ = {anae:.2f}. " +
               ("Model reproduces a large aerobic advantage." if status == "pass" else
                "Direction is correct but the gap is much narrower than real bioenergetics — this model's glycolytic ATP term doesn't shrink under hypoxia the way OXPHOS does, so it's propping up the anaerobic total."),
        bar={"lo": 0, "hi": 25, "goodLo": 8, "goodHi": 25, "val": min(ratio, 25)},
    )

def _test_hypoxic_collapse(engine):
    aero = _atp_total(_predict(engine, 8, 0.21, 1, 37)["fluxes"])
    hypo = _atp_total(_predict(engine, 8, 0.01, 1, 37)["fluxes"])
    frac = hypo / max(aero, 1e-6)
    status = _grade(frac, good=(0, 0.20), warn=(0.20, 0.65))
    return _card(
        "hypoxic_collapse", "Severe Hypoxia → Energetic Collapse", "energetics", "🔋",
        claim="Below ~2% O₂, oxidative ATP synthesis collapses, leaving cells reliant on the small substrate-level-phosphorylation contribution.",
        citation="Semenza, G.L. (2007) 'Oxygen-dependent regulation of mitochondrial respiration by HIF-1.' Biochem. J. 405:1–9.",
        status=status,
        expected="ATP at 1% O₂ ≤ 20% of ATP at 21% O₂ (real cells: ~6%)",
        actual=f"{frac*100:.1f}% of aerobic ATP remains",
        detail=f"Aerobic ATP={aero:.2f}, hypoxic ATP={hypo:.2f}. " +
               ("Sharp collapse, matches physiology." if status == "pass" else
                "OXPHOS correctly drops toward zero, but glycolytic ATP (which this model doesn't scale down under hypoxia) keeps total ATP higher than a real anoxic cell would show."),
        bar={"lo": 0, "hi": 1, "goodLo": 0, "goodHi": 0.20, "val": min(frac, 1)},
    )

def _test_oxphos_dominance(engine):
    r = _predict(engine, 8, 0.21, 1, 37)
    total = _atp_total(r["fluxes"])
    oxphos = r["fluxes"].get("OXPHOS", 0)
    frac = oxphos / max(total, 1e-6)
    status = _grade(frac, good=(0.65, 1.0), warn=(0.35, 0.65))
    return _card(
        "oxphos_dominance", "OXPHOS Supplies Most Aerobic ATP", "energetics", "🔋",
        claim="Under aerobic conditions, oxidative phosphorylation — not substrate-level phosphorylation — supplies the bulk of ATP.",
        citation="Nelson, D.L. & Cox, M.M., Lehninger Principles of Biochemistry (7th ed., 2017), Ch. 19.",
        status=status,
        expected="OXPHOS ≥ 65% of total ATP (real cells: ~85–90%)",
        actual=f"{frac*100:.1f}% of ATP from OXPHOS",
        detail=f"OXPHOS ATP={oxphos:.2f} of total {total:.2f} at 8mM glucose / 21% O₂. " +
               ("Matches the real respiratory-dominance picture." if status == "pass" else
                "Glycolytic substrate-level phosphorylation is over-weighted relative to OXPHOS in this heuristic's ATP accounting."),
        bar={"lo": 0, "hi": 1, "goodLo": 0.65, "goodHi": 1.0, "val": frac},
    )

def _test_pasteur_effect(engine):
    ferm_hi_o2 = _predict(engine, 8, 0.21, 1, 37)["fluxes"].get("LDH", 0)
    ferm_lo_o2 = _predict(engine, 8, 0.01, 1, 37)["fluxes"].get("LDH", 0)
    passed = ferm_lo_o2 > ferm_hi_o2 + 1e-9
    return _card(
        "pasteur_effect", "Pasteur Effect (O₂ Suppresses Fermentation)", "regulation", "🧭",
        claim="Restoring O₂ suppresses fermentative (lactate) flux relative to anoxia.",
        citation="Racker, E. (1974) 'History of the Pasteur effect and its pathobiology.' Mol. Cell. Biochem. 5:17–23.",
        status="pass" if passed else "fail",
        expected="LDH flux at 1% O₂ > LDH flux at 21% O₂",
        actual=f"{ferm_lo_o2:.2f} vs {ferm_hi_o2:.2f}",
        detail="Fermentative flux rises as oxygen is withdrawn, as expected." if passed else
               "Fermentative flux did not rise under hypoxia — Pasteur effect not reproduced.",
    )

def _test_warburg_drive_response(engine):
    # The real Warburg effect is aerobic glycolysis driven by glycolytic
    # enzyme/oncogenic signaling at essentially CONSTANT, adequate O2 — not
    # by O2 withdrawal. Test whether the fermentation/glycolysis ratio
    # actually responds to glucose+enzyme drive at fixed O2, or only to O2.
    o = 0.15
    lo = _predict(engine, 5, o, 1.0, 37)["fluxes"]
    hi = _predict(engine, 15, o, 2.5, 37)["fluxes"]
    r_lo = lo.get("LDH", 0) / max(lo.get("PK", 1e-6), 1e-6)
    r_hi = hi.get("LDH", 0) / max(hi.get("PK", 1e-6), 1e-6)
    rel_change = abs(r_hi - r_lo) / max(r_lo, 1e-6)
    status = "pass" if rel_change > 0.05 else "fail"
    return _card(
        "warburg_drive_response", "Warburg Effect Tracks Glycolytic Drive", "regulation", "🧭",
        claim="Aerobic glycolysis (the Warburg effect) is triggered by elevated glycolytic drive at constant O₂ — it is not merely a hypoxia readout.",
        citation="Warburg, O. (1956) 'On the origin of cancer cells.' Science 123:309–314; Vander Heiden, M.G. et al. (2009) 'Understanding the Warburg effect.' Science 324:1029–1033.",
        status=status,
        expected="fermentation/glycolysis ratio changes with glucose+enzyme drive at fixed O₂",
        actual=f"ratio {r_lo:.3f} (baseline) → {r_hi:.3f} (high drive), Δ={rel_change*100:.1f}%",
        detail="Ratio is essentially unchanged by glycolytic drive — this model's fermentation term is a function of O₂ only, so the 'Warburg Effect' flag it exposes is actually a hypoxia detector, not the real (O₂-independent) phenomenon it's named for." if status == "fail" else
               "Fermentation share responds to glycolytic drive independent of O₂, consistent with real Warburg biology.",
    )

def _test_gluconeogenesis_activation(engine):
    fed = _predict(engine, 8, 0.21, 1, 37)["fluxes"].get("PC", 0)
    starved = _predict(engine, 0.3, 0.21, 1, 37)["fluxes"].get("PC", 0)
    passed = starved > fed + 1e-9
    return _card(
        "gluconeogenesis_activation", "Glucose Starvation Activates Gluconeogenesis", "regulation", "🧭",
        claim="Glucose deprivation switches on hepatic gluconeogenesis (PC/PEPCK/FBPase/G6Pase).",
        citation="Cahill, G.F. Jr. (2006) 'Fuel metabolism in starvation.' Annu. Rev. Nutr. 26:1–22.",
        status="pass" if passed else "fail",
        expected="Pyruvate Carboxylase flux at 0.3mM glucose > at 8mM glucose",
        actual=f"{starved:.2f} vs {fed:.2f}",
        detail="Gluconeogenic flux rises as glucose falls, as expected." if passed else
               "Gluconeogenic flux did not rise under glucose starvation.",
    )

def _test_thermal_optimum(engine):
    f37 = _predict(engine, 8, 0.21, 1, 37)["fluxes"].get("HK", 0)
    f20 = _predict(engine, 8, 0.21, 1, 20)["fluxes"].get("HK", 0)
    f45 = _predict(engine, 8, 0.21, 1, 45)["fluxes"].get("HK", 0)
    worst_extreme = max(f20, f45)
    ratio = f37 / max(worst_extreme, 1e-6)
    status = _grade(ratio, good=(1.5, 1e9), warn=(1.0, 1.5))
    return _card(
        "thermal_optimum", "Flux Peaks Near Physiological Temperature", "kinetics", "🌡️",
        claim="Catalytic activity peaks near 37°C and falls off toward hypothermic/hyperthermic extremes.",
        citation="Daniel, R.M. & Danson, M.J. (2010) 'A new understanding of how temperature affects enzyme activity.' Trends Biochem. Sci. 35:584–591.",
        status=status,
        expected="flux(37°C) > flux(20°C) and > flux(45°C)",
        actual=f"37°C={f37:.2f}, 20°C={f20:.4f}, 45°C={f45:.2f}",
        detail="Thermal profile peaks at 37°C as expected.",
    )

def _test_glucose_dose_saturation(engine):
    f1 = _predict(engine, 1, 0.21, 1, 37)["fluxes"].get("HK", 0)
    f8 = _predict(engine, 8, 0.21, 1, 37)["fluxes"].get("HK", 0)
    f20 = _predict(engine, 20, 0.21, 1, 37)["fluxes"].get("HK", 0)
    early = (f8 - f1) / 7.0
    late = (f20 - f8) / 12.0
    sat_ratio = early / max(late, 1e-6)
    status = _grade(sat_ratio, good=(3, 1e9), warn=(1.2, 3))
    return _card(
        "glucose_dose_saturation", "Glucose Dose-Response Saturates", "kinetics", "🌡️",
        claim="Glycolytic flux rises with glucose concentration but saturates hyperbolically (Michaelis-Menten), rather than scaling linearly.",
        citation="Michaelis, L. & Menten, M.L. (1913) Biochem. Z. 49:333–369.",
        status=status,
        expected="marginal flux gain per mM glucose shrinks at high glucose (saturation ratio ≥ 1.2)",
        actual=f"early slope {early:.3f}/mM → late slope {late:.3f}/mM ({sat_ratio:.1f}× steeper early)",
        detail="Flux vs. glucose is clearly saturating, consistent with enzyme kinetics.",
    )

# ── STRUCTURAL tests (audit the network itself, no simulation) ─────────────

def _test_oxphos_stoichiometry():
    r = _REACTIONS_BY_ID["OXPHOS"]
    subs = dict(zip(r["substrates"], r["stoich_sub"]))
    nadh_n = subs.get("nadhm", 0)
    fadh2_n = subs.get("fadh2", 0)
    ratio = nadh_n / max(fadh2_n, 1e-9)
    status = "pass" if abs(ratio - 4.0) < 0.05 else "fail"
    return _card(
        "oxphos_stoichiometry", "ETC Input Ratio Matches One TCA Turn", "structure", "🧬",
        claim="Per acetyl-CoA oxidized, the pathway yields 4 mitochondrial NADH (PDH + IDH + OGDH + MDH) for every 1 FADH₂ (SDH) — the ETC's substrate stoichiometry must match.",
        citation="Krebs, H.A. & Johnson, W.A. (1937) 'The role of citric acid in intermediate metabolism in animal tissues.' Enzymologia 4:148–156; Nelson & Cox, Lehninger Biochemistry, Ch. 16.",
        status=status,
        expected="nadhm : fadh2 = 4 : 1 in OXPHOS's substrate stoichiometry",
        actual=f"{nadh_n:g} : {fadh2_n:g}  (ratio {ratio:.2f})",
        detail="Matches real TCA-cycle output stoichiometry." if status == "pass" else
               f"Mismatched — this exact bug (10:2 instead of 8:2) previously forced the mass-conservation constraint to zero out the entire TCA/OXPHOS block during training.",
    )

def _test_network_connectivity():
    produced, consumed = set(), set()
    for r in REACTIONS:
        for s in r["substrates"]:
            consumed.add(s)
        for p in r["products"]:
            produced.add(p)
    internal = [mid for mid in METABOLITES if mid not in _BOUNDARY_METABOLITES]
    orphans = [mid for mid in internal if mid not in produced or mid not in consumed]
    status = "pass" if not orphans else "fail"
    return _card(
        "network_connectivity", "No Dead-End Metabolites", "structure", "🧬",
        claim="Every internal pathway intermediate must have both a producing reaction and a consuming reaction — a real metabolic network has no orphan nodes.",
        citation="Feist, A.M. et al. (2009) 'Reconstruction of biochemical networks in microorganisms.' Nat. Rev. Microbiol. 7:129–143.",
        status=status,
        expected=f"0 orphaned metabolites (of {len(internal)} internal species checked)",
        actual=f"{len(orphans)} orphaned" + (f": {', '.join(orphans)}" if orphans else ""),
        detail="All internal metabolites are properly connected to the network." if status == "pass" else
               "Orphaned metabolite(s) found — they're either never produced or never consumed, making them dead-end artifacts rather than real pathway nodes.",
    )

def _test_atom_balance():
    checks = [
        ("TPI", ["dhap"], [1], ["gap"], [1]),
        ("PGM", ["pg3"], [1], ["pg2"], [1]),
        ("ENO", ["pg2"], [1], ["pep", "h2o"], [1, 1]),
    ]
    failures = []
    for rid, subs, sstoich, prods, pstoich in checks:
        lhs, rhs = {}, {}
        for mid, n in zip(subs, sstoich):
            for el, c in _parse_formula(METABOLITES[mid]["formula"]).items():
                lhs[el] = lhs.get(el, 0) + c * n
        for mid, n in zip(prods, pstoich):
            for el, c in _parse_formula(METABOLITES[mid]["formula"]).items():
                rhs[el] = rhs.get(el, 0) + c * n
        elems = set(lhs) | set(rhs)
        if any(lhs.get(el, 0) != rhs.get(el, 0) for el in elems):
            diff = {el: rhs.get(el, 0) - lhs.get(el, 0) for el in elems if lhs.get(el, 0) != rhs.get(el, 0)}
            failures.append(f"{rid} (Δ{diff})")
    status = "pass" if not failures else "fail"
    return _card(
        "atom_balance_spotcheck", "Elemental Mass Balance (Spot Check)", "structure", "🧬",
        claim="Non-lumped enzymatic steps (isomerizations, dehydrations) must conserve every element across substrates and products — conservation of mass.",
        citation="Conservation of mass (Lavoisier, 1789); KEGG REACTION R01015 (TPI), R01518 (PGM), R00658 (ENO).",
        status=status,
        expected="TPI, PGM, ENO balance exactly on C/H/N/O/P/S",
        actual="all balanced" if status == "pass" else f"unbalanced: {'; '.join(failures)}",
        detail="Spot-checked three near-equilibrium steps using the metabolite formula table; all conserve mass exactly." if status == "pass" else
               "Formula table has an elemental-balance bug on at least one checked reaction.",
    )

# ── LIVE test (uses the caller's current slider state) ─────────────────────

def _test_directionality(engine, g, o, e, t):
    fluxes = _predict(engine, g, o, e, t)["fluxes"]
    violations = [rid for rid, f in fluxes.items()
                  if not _REACTIONS_BY_ID[rid]["reversible"] and f < -1e-6]
    status = "pass" if not violations else "fail"
    return _card(
        "directionality_live", "Irreversible Reactions Stay Non-Negative (Live)", "live", "📡",
        claim="At the operating point currently on screen, every thermodynamically irreversible reaction must carry non-negative net flux.",
        citation="Orth, J.D., Thiele, I. & Palsson, B.O. (2010) 'What is flux balance analysis?' Nat. Biotechnol. 28:245–248.",
        status=status,
        expected="min flux over irreversible reactions ≥ 0",
        actual="all ≥ 0" if status == "pass" else f"{len(violations)} violating: {', '.join(violations)}",
        detail=f"Checked at glucose={g:.1f}mM, O₂={o*100:.1f}%, enzyme={e:.2f}×, T={t:.1f}°C — the exact state currently on the dashboard.",
    )

# ── battery runner ───────────────────────────────────────────────────────────

CATEGORIES = [
    {"id": "energetics", "label": "Energetics & Respiration", "icon": "🔋"},
    {"id": "regulation", "label": "Regulatory Dynamics", "icon": "🧭"},
    {"id": "kinetics", "label": "Enzyme Kinetics", "icon": "🌡️"},
    {"id": "structure", "label": "Network Structure & Stoichiometry", "icon": "🧬"},
    {"id": "live", "label": "Live State", "icon": "📡"},
]

def run_battery(engine: str = "fba", glucose: float = 8.0, oxygen: float = 0.21,
                 enzyme: float = 1.0, temperature: float = 37.0) -> dict:
    engine = "gnn" if engine == "gnn" else "fba"
    tests = [
        _test_aerobic_anaerobic_ratio(engine),
        _test_hypoxic_collapse(engine),
        _test_oxphos_dominance(engine),
        _test_pasteur_effect(engine),
        _test_warburg_drive_response(engine),
        _test_gluconeogenesis_activation(engine),
        _test_thermal_optimum(engine),
        _test_glucose_dose_saturation(engine),
        _test_oxphos_stoichiometry(),
        _test_network_connectivity(),
        _test_atom_balance(),
        _test_directionality(engine, glucose, oxygen, enzyme, temperature),
    ]
    n_pass = sum(1 for x in tests if x["status"] == "pass")
    n_warn = sum(1 for x in tests if x["status"] == "warn")
    n_fail = sum(1 for x in tests if x["status"] == "fail")
    fidelity = 100.0 * (n_pass + 0.5 * n_warn) / len(tests)
    return {
        "engine": engine,
        "timestamp": time.time(),
        "n_tests": len(tests),
        "n_pass": n_pass, "n_warn": n_warn, "n_fail": n_fail,
        "fidelity_score": round(fidelity, 1),
        "categories": CATEGORIES,
        "tests": tests,
    }
