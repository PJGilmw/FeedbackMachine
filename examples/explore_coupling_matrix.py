# -*- coding: utf-8 -*-
"""Step-by-step figures for the within-year coupling matrix of ``propagate()``.

Mirrors the "Build R" part of :meth:`FeedbackMachine.machine.FeedbackMachine.propagate`
and shows, for one year, every stage up to ``g_instant`` and ``g_tot``:

  A  per-feedback instantaneous LCI columns          (``g_instant_solo``)
  B  columns aggregated per feedback flow            (feedbacks sharing a flow add up)
  C  padded to a square matrix                       (zero columns for non-feedback flows)
  D  columns permuted onto their flow's row          (``_swap_feedback_columns``)
  E  associated-flow coupling                        (``_apply_associated_flow_coupling``)
  =  Rnew, the matrix actually solved:  (I - R) g = f,  g_instant = g - f
  g_tot = g_accumulated + g_instant

Two ways to use it:

* ``python examples/explore_coupling_matrix.py``  -> runs on a small synthetic
  example (no Brightway needed) and writes the PNGs to ``coupling_matrix_figures/``.
* ``explore_year(machine, year)`` on a machine after ``machine.propagate()`` ->
  rebuilds the stages from the machine's own stored data, **checks them against what
  propagate() really used** (``R_track``, ``dict_gtot_time_step*``) and plots them.

The stage-building code below is a dense re-implementation of the inline code in
``propagate()``; the helpers it relies on (row padding, column permutation,
associated-flow coupling) are imported from the package itself. The checks printed by
``explore_year`` tell you whether the two still agree.
"""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm
from scipy.sparse import csr_matrix

from FeedbackMachine.machine import (
    _apply_associated_flow_coupling,
    _ensure_feedback_flow_rows,
    _swap_feedback_columns,
)


# ----------------------------------------------------------------------------
# 1) Rebuild every stage of R for one year
# ----------------------------------------------------------------------------

def rebuild_R_stages(machine, year):
    """Rebuild the stages A..E of the coupling matrix from ``g_instant_solo`` snapshots.

    A feedback counts as active this year if its ``g_instant_solo`` frame is non-empty.
    """
    active = []  # (feedback_key, frame with columns year/flow/amount)
    for key, fb in machine.feedbacks.items():
        frame = fb["g_instant_solo"].get(year)
        if frame is not None and len(frame):
            active.append((key, frame))
    if not active:
        raise ValueError(f"No active feedback with an instantaneous LCI in {year}.")

    # Rows: every (year, flow) emitted by an instantaneous LCI, plus each active
    # feedback's own flow (a zero row if no LCI emitted it).
    pairs = pd.concat([f[["flow"]].assign(year=year) for _, f in active])[["year", "flow"]]
    pairs = pairs.astype(int).drop_duplicates().sort_values(["year", "flow"]).reset_index(drop=True)
    own_flows = [int(machine.feedbacks[k]["flow"][1]) for k, _ in active]
    all_pairs = _ensure_feedback_flow_rows(pairs, year, own_flows)
    flows = [int(f) for f in all_pairs["flow"]]
    row_ids = [f"{year}_{f}" for f in flows]
    row_of = {f: i for i, f in enumerate(flows)}
    n = len(flows)

    # A: one column per active feedback (instantaneous LCI per unit of its flow)
    A = np.zeros((n, len(active)))
    for c, (_, frame) in enumerate(active):
        for flow, amount in zip(frame["flow"], frame["amount"]):
            A[row_of[int(flow)], c] += amount

    # B: feedbacks that share a flow are summed into one column
    col_ids = [f"{year}_{own}" for own in own_flows]
    unique_ids = list(dict.fromkeys(col_ids))
    B = np.column_stack([A[:, [c for c, cid in enumerate(col_ids) if cid == uid]].sum(axis=1)
                         for uid in unique_ids])

    # C: pad with zero columns for the flows that have no feedback -> square
    pad = [rid for rid in row_ids if rid not in col_ids]
    C = np.hstack([B, np.zeros((n, len(pad)))])
    if C.shape != (n, n):
        raise ValueError(f"R is not square before the permutation: {C.shape}")

    # D: put each feedback column on its flow's row index
    unique_flows = list(dict.fromkeys(int(machine.feedbacks[k]["flow"][1]) for k, _ in active))
    D = _swap_feedback_columns(csr_matrix(C), unique_flows, all_pairs).toarray()

    # E: associated flows react like their owning feedback's own flow, scaled by weight
    E = _apply_associated_flow_coupling(csr_matrix(D), row_ids, all_pairs,
                                        machine.flow_to_feedback, year).toarray()
    return {
        "year": year, "flows": flows, "row_ids": row_ids,
        "feedback_keys": [k for k, _ in active], "unique_ids": unique_ids,
        "A": A, "B": B, "C": C, "D": D, "E": E,
    }


def solve_stage(E, f):
    """The within-year solve of propagate(): g = (I - R)^-1 f, g_instant = g - f."""
    g = np.linalg.solve(np.eye(len(f)) - E, f)
    return g, g - f


def neumann_terms(E, f, n_terms=12):
    """R^k f for k = 0..n_terms: the k-th round of within-year feedback reflections."""
    terms = [f]
    for _ in range(n_terms):
        terms.append(E @ terms[-1])
    return np.array(terms)


# ----------------------------------------------------------------------------
# 2) Checks against what propagate() actually stored
# ----------------------------------------------------------------------------

def check_against_machine(machine, year, stages):
    """Compare the rebuilt quantities with ``R_track`` / ``dict_gtot_time_step*``."""
    results = {}
    track = machine.R_track.get(year)
    if track is not None:
        same_rows = list(track["row_ids"]) == stages["row_ids"]
        results["row order identical to propagate()"] = same_rows
        if same_rows:
            results["rebuilt R == R used by propagate()"] = bool(
                np.allclose(stages["E"], track["R"], rtol=1e-8, atol=1e-14))
            results["rebuilt I-R == I-R used by propagate()"] = bool(
                np.allclose(np.eye(len(stages["flows"])) - stages["E"], track["I_minus_R"],
                            rtol=1e-8, atol=1e-14))

    accu = machine.dict_gtot_time_step_accu[year]
    f = np.array([accu.get(str(fl), 0.0) for fl in stages["flows"]], dtype=float)
    g, g_instant = solve_stage(stages["E"], f)
    stored_instant = np.asarray(machine.dict_gtot_time_step_instant[year], dtype=float)
    if stored_instant.shape == g_instant.shape:
        results["g_instant == solve(I-R, f) - f"] = bool(
            np.allclose(g_instant, stored_instant, rtol=1e-6, atol=1e-12))
    total = machine.dict_gtot_time_step[year]
    results["g_tot == g_accumulated + g_instant"] = all(
        np.isclose(total[str(fl)], f[i] + g_instant[i], rtol=1e-6, atol=1e-12)
        for i, fl in enumerate(stages["flows"]) if str(fl) in total)
    return results, f, g_instant


# ----------------------------------------------------------------------------
# 3) Plots
# ----------------------------------------------------------------------------

def _label(flow, label_fn):
    return label_fn(flow) if label_fn else str(flow)


def _heatmap(ax, M, row_labels, col_labels, title, annotate=True, norm_ref=None):
    M = np.asarray(M, dtype=float)
    ref = np.abs(norm_ref if norm_ref is not None else M)
    nonzero = ref[ref > 0]
    vmax = nonzero.max() if nonzero.size else 1.0
    linthresh = max(nonzero.min() if nonzero.size else 1e-12, vmax * 1e-6)
    im = ax.imshow(M, cmap="RdBu_r", norm=SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax),
                   aspect="auto")
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7)
    if annotate and M.size <= 150:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] != 0:
                    ax.text(j, i, f"{M[i, j]:.2g}", ha="center", va="center", fontsize=6)
    return im


def _select_rows(stages, vectors, max_rows):
    """Rows worth showing: non-zero somewhere, plus every feedback's own flow."""
    n = len(stages["flows"])
    keep = np.zeros(n, bool)
    for M in (stages["A"], stages["B"], stages["E"]):
        keep |= np.abs(M).sum(axis=1) > 0
    for v in vectors:
        keep |= np.abs(v) > 0
    must = {i for i, fl in enumerate(stages["flows"]) if f"{stages['year']}_{fl}" in stages["unique_ids"]}
    idx = [i for i in np.where(keep)[0]]
    if len(idx) > max_rows:
        score = sum(np.abs(M).max(axis=1) for M in (stages["E"],)) + sum(np.abs(v) for v in vectors)
        idx = sorted(set(sorted(idx, key=lambda i: -score[i])[:max_rows]) | must)
    return sorted(set(idx) | must)


def plot_build_R(stages, label_fn=None, max_rows=14, path=None):
    """Figure 1: stages A..E (and what the associated-flow coupling changed)."""
    rows = _select_rows(stages, [], max_rows)
    rl = [_label(stages["flows"][i], label_fn) for i in rows]
    fb_labels = [str(k) for k in stages["feedback_keys"]]
    uni_labels = [u.split("_", 1)[1] for u in stages["unique_ids"]]
    n_pad = stages["C"].shape[1] - len(uni_labels)

    fig, axes = plt.subplots(2, 3, figsize=(19, 12))
    ref = stages["E"][rows]
    _heatmap(axes[0, 0], stages["A"][rows], rl, fb_labels,
             "A  LCI of each feedback's instantaneous effects\n(per unit of its own flow)")
    _heatmap(axes[0, 1], stages["B"][rows], rl, uni_labels,
             "B  aggregated per feedback flow\n(feedbacks sharing a flow are summed)")
    _heatmap(axes[0, 2], stages["C"][rows][:, :len(uni_labels)], rl, uni_labels,
             f"C  padded to square: + {n_pad} zero columns\n(only the feedback columns shown)")
    cols_all = [_label(f, label_fn) for f in stages["flows"]]
    sel = rows
    _heatmap(axes[1, 0], stages["D"][np.ix_(rows, sel)], rl, [cols_all[i] for i in sel],
             "D  each feedback column moved to its flow's row index\n(column j = response to 1 unit of flow j)",
             norm_ref=ref)
    _heatmap(axes[1, 1], stages["E"][np.ix_(rows, sel)], rl, [cols_all[i] for i in sel],
             "E  Rnew: associated flows copy their owner's column x weight", norm_ref=ref)
    im = _heatmap(axes[1, 2], (stages["E"] - stages["D"])[np.ix_(rows, sel)], rl, [cols_all[i] for i in sel],
                  "E - D  : columns added by the associated-flow coupling", norm_ref=ref)
    fig.suptitle(f"Building R, year {stages['year']}  (rows = emitted flow, columns = flow that triggers it)",
                 fontsize=12)
    fig.subplots_adjust(left=0.12, right=0.9, top=0.88, bottom=0.14, hspace=0.6, wspace=0.75)
    cax = fig.add_axes([0.93, 0.25, 0.012, 0.5])
    fig.colorbar(im, cax=cax, label="amount emitted per unit of triggering flow (symlog)")
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def plot_solve(stages, f, label_fn=None, max_rows=14, n_terms=8, path=None):
    """Figure 2: f, (I - R), the series f + Rf + R^2 f + ... and its limit g."""
    E = stages["E"]
    g, g_instant = solve_stage(E, f)
    terms = neumann_terms(E, f, n_terms)
    rows = _select_rows(stages, [f, g_instant], max_rows)
    rl = [_label(stages["flows"][i], label_fn) for i in rows]
    y = np.arange(len(rows))

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    ax = axes[0, 0]
    ax.barh(y, f[rows], color="tab:blue")
    ax.set_yticks(y)
    ax.set_yticklabels(rl, fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=max(np.abs(f[f != 0]).min(), 1e-12) if f.any() else 1e-12)
    ax.set_title("f = g_accumulated (perturbation already emitted this year)")

    I_minus_R = np.eye(len(f)) - E
    _heatmap(axes[0, 1], I_minus_R[np.ix_(rows, rows)], rl, rl, "I - R  (solved against f)")

    ax = axes[1, 0]
    width = 0.8 / 4
    for k in range(4):
        ax.barh(y + (k - 1.5) * width, terms[k][rows], height=width, label=f"R^{k} f")
    ax.set_yticks(y)
    ax.set_yticklabels(rl, fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=max(np.abs(terms[:4]).max() * 1e-4, 1e-300))
    ax.legend(fontsize=7)
    ax.set_title("round k of reflections: R^k f  (k=0 is f itself)")

    ax = axes[1, 1]
    partial = np.cumsum(terms, axis=0)
    err = np.linalg.norm(partial - g, axis=1) / max(np.linalg.norm(g), 1e-300)
    ax.semilogy(range(len(err)), np.maximum(err, 1e-18), "o-")
    spectral = float(np.max(np.abs(np.linalg.eigvals(E)))) if len(E) else 0.0
    ax.set_xlabel("number of reflections summed")
    ax.set_ylabel("relative distance to (I-R)^-1 f")
    ax.set_title(f"f + Rf + R^2 f + ... converges to g (spectral radius of R = {spectral:.3g})")
    ax.grid(alpha=0.3)
    fig.suptitle(f"Solving (I - R) g = f, year {stages['year']}:  g_instant = g - f = Rf + R^2 f + ...", fontsize=12)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def plot_totals(stages, f, machine=None, label_fn=None, max_rows=14, path=None):
    """Figure 3: g_tot = g_accumulated + g_instant per flow (and over the years, if available)."""
    _, g_instant = solve_stage(stages["E"], f)
    rows = _select_rows(stages, [f, g_instant], max_rows)
    rl = [_label(stages["flows"][i], label_fn) for i in rows]
    y = np.arange(len(rows))

    years = sorted(machine.dict_gtot_time_step) if machine is not None else []
    fig, axes = plt.subplots(1, 2 if len(years) > 1 else 1, figsize=(16 if len(years) > 1 else 9, 6),
                             squeeze=False)
    ax = axes[0, 0]
    ax.barh(y, f[rows], color="tab:blue", label="g_accumulated")
    ax.barh(y, g_instant[rows], left=f[rows], color="tab:orange", label="g_instant")
    ax.scatter((f + g_instant)[rows], y, color="k", zorder=3, s=14, label="g_tot")
    ax.set_yticks(y)
    ax.set_yticklabels(rl, fontsize=7)
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    ax.set_title(f"g_tot = g_accumulated + g_instant, year {stages['year']}")

    if len(years) > 1:
        ax = axes[0, 1]
        main_flows = [str(stages["flows"][i]) for i in rows
                      if f"{stages['year']}_{stages['flows'][i]}" in stages["unique_ids"]]
        for fl in main_flows:
            acc = [machine.dict_gtot_time_step_accu[yr].get(fl, 0.0) for yr in years]
            tot = [machine.dict_gtot_time_step[yr].get(fl, 0.0) for yr in years]
            ax.plot(years, tot, label=f"{_label(int(fl), label_fn)}: g_tot")
            ax.plot(years, acc, "--", label=f"{_label(int(fl), label_fn)}: g_accumulated")
        ax.set_title("feedback flows over the years")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------
# 4) Entry points
# ----------------------------------------------------------------------------

def explore_year(machine, year, outdir=None, label_fn=None, max_rows=14, show=True):
    """Rebuild, check and plot the coupling matrix of ``year`` for a propagated machine."""
    import os
    stages = rebuild_R_stages(machine, year)
    results, f, _ = check_against_machine(machine, year, stages)
    print(f"--- checks against propagate(), year {year} ---")
    for name, ok in results.items():
        print(f"  [{'OK' if ok else 'MISMATCH'}] {name}")
    track = machine.R_track.get(year)
    if track is not None:
        print(f"  spectral radius of R: {track['spectral_radius']}, condition estimate: {track['condition_estimate']}")

    paths = {}
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        paths = {k: os.path.join(outdir, f"{k}_{year}.png") for k in ("1_build_R", "2_solve", "3_totals")}
    plot_build_R(stages, label_fn, max_rows, paths.get("1_build_R"))
    plot_solve(stages, f, label_fn, max_rows, path=paths.get("2_solve"))
    plot_totals(stages, f, machine, label_fn, max_rows, paths.get("3_totals"))
    if show:
        plt.show()
    return stages, results


def brightway_label_fn():
    """Label biosphere flow ids as 'name (compartment)' when bw2data is available."""
    import bw2data as bd

    def label(flow):
        try:
            node = bd.get_node(id=int(flow))
            return f"{node['name']} {node.get('categories', '')}"[:48]
        except Exception:
            return str(flow)
    return label


def toy_machine(year=2026):
    """A synthetic stand-in for a propagated machine -- no Brightway needed.

    Two CO2-driven feedbacks (FB1, FB2) share the main CO2 flow 100; none of the LCIs
    emits flow 100 itself, only the associated CO2 compartments 101 (weight +1) and
    102 (weight -1, a sink). FB3 is driven by arsenic (200). Row 100 therefore only
    exists thanks to ``_ensure_feedback_flow_rows``.
    """
    names = {100: "CO2 (main)", 101: "CO2 air/urban (assoc +1)", 102: "CO2 uptake (assoc -1)",
             200: "Arsenic (main)", 300: "CH4", 400: "NOx"}
    lci = {
        "FB1_cooling": {101: 0.30, 102: 0.05, 300: 0.010},
        "FB2_PV": {101: 0.20},
        "FB3_arsenic": {200: 0.001, 101: 0.05, 400: 0.020},
    }
    own = {"FB1_cooling": 100, "FB2_PV": 100, "FB3_arsenic": 200}
    assoc = {"FB1_cooling": {"101": 1, "102": -1}, "FB2_PV": {"101": 1, "102": -1}, "FB3_arsenic": {}}

    feedbacks = {}
    for k, emis in lci.items():
        frame = pd.DataFrame({"date": [pd.Timestamp(year, 1, 1)] * len(emis),
                              "flow": list(emis), "amount": list(emis.values())})
        feedbacks[k] = {"flow": ("bio", str(own[k]), assoc[k]), "g_instant_solo": {year: frame}}

    flow_to_feedback = {}
    for fb in feedbacks.values():
        main = str(fb["flow"][1])
        flow_to_feedback.setdefault(main, set()).add((main, 1))
        for fid, w in fb["flow"][2].items():
            flow_to_feedback.setdefault(str(fid), set()).add((main, w))

    machine = SimpleNamespace(feedbacks=feedbacks, flow_to_feedback=flow_to_feedback, R_track={},
                              dict_gtot_time_step={}, dict_gtot_time_step_accu={},
                              dict_gtot_time_step_instant={})
    g_accumulated = {"100": 1.0, "101": 0.10, "200": 0.20}  # as in propagate(): str flow -> amount
    machine.dict_gtot_time_step_accu[year] = g_accumulated

    stages = rebuild_R_stages(machine, year)
    f = np.array([g_accumulated.get(str(fl), 0.0) for fl in stages["flows"]])
    g, g_instant = solve_stage(stages["E"], f)
    machine.dict_gtot_time_step_instant[year] = g_instant
    machine.dict_gtot_time_step[year] = {str(fl): f[i] + g_instant[i] for i, fl in enumerate(stages["flows"])}
    machine.R_track[year] = {"row_ids": stages["row_ids"], "R": stages["E"],
                             "I_minus_R": np.eye(len(f)) - stages["E"],
                             "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(stages["E"])))),
                             "condition_estimate": float(np.linalg.cond(np.eye(len(f)) - stages["E"]))}
    return machine, (lambda flow: names.get(int(flow), str(flow)))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    toy, toy_label = toy_machine()
    explore_year(toy, 2026, outdir="coupling_matrix_figures", label_fn=toy_label, show=False)
    print("Figures written to coupling_matrix_figures/")
