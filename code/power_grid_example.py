"""
Power Grid Resilience Example
===============================

Analyses the resilience of a synthetic power grid modelled on the
IEEE 14-bus test system topology.  Demonstrates:

1. Compression spectrum under normal operation
2. Sequential line-failure simulation with compression tracking
3. Identification of critical lines from compression sensitivity

Dependencies: numpy, networkx, matplotlib, resilience_analyzer (local)
"""

from __future__ import annotations

import sys
import os
from typing import Dict, List, Tuple

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resilience_analyzer import (
    compute_compression_spectrum,
    compute_binder_cumulant,
    detect_phase_transition,
    simulate_cascade,
    identify_critical_edges,
    generate_report,
    plot_report,
)


# ---------------------------------------------------------------------------
# IEEE 14-bus test system (topology only)
# ---------------------------------------------------------------------------

def build_ieee14() -> nx.Graph:
    """Build a graph representing the IEEE 14-bus test system topology.

    The IEEE 14-bus system has 14 buses and 20 branches (lines and
    transformers).  We model it as an undirected weighted graph where
    edge weights represent line reactance (approximate values).

    Returns
    -------
    nx.Graph
    """
    G = nx.Graph()
    G.add_nodes_from(range(1, 15))

    # (from_bus, to_bus, reactance)
    lines = [
        (1, 2, 0.05917),
        (1, 5, 0.22304),
        (2, 3, 0.19797),
        (2, 4, 0.17632),
        (2, 5, 0.17388),
        (3, 4, 0.17103),
        (4, 5, 0.04211),
        (4, 7, 0.20912),
        (4, 9, 0.55618),
        (5, 6, 0.25202),
        (6, 11, 0.19890),
        (6, 12, 0.25581),
        (6, 13, 0.13027),
        (7, 8, 0.17615),
        (7, 9, 0.11001),
        (9, 10, 0.08450),
        (9, 14, 0.27038),
        (10, 11, 0.19207),
        (12, 13, 0.19988),
        (13, 14, 0.34802),
    ]

    for u, v, x in lines:
        G.add_edge(u, v, weight=x, reactance=x)

    return G


def build_ieee30() -> nx.Graph:
    """Build a graph representing the IEEE 30-bus test system topology.

    Simplified version with 30 buses and 41 branches.

    Returns
    -------
    nx.Graph
    """
    G = nx.Graph()
    G.add_nodes_from(range(1, 31))

    lines = [
        (1, 2, 0.0575), (1, 3, 0.1852), (2, 4, 0.1737),
        (3, 4, 0.0379), (2, 5, 0.1983), (2, 6, 0.1763),
        (4, 6, 0.0414), (5, 7, 0.1160), (6, 7, 0.0820),
        (6, 8, 0.0420), (6, 9, 0.2080), (6, 10, 0.5560),
        (9, 11, 0.2080), (9, 10, 0.1100), (4, 12, 0.2560),
        (12, 13, 0.1400), (12, 14, 0.2559), (12, 15, 0.1304),
        (12, 16, 0.1987), (14, 15, 0.1997), (16, 17, 0.1923),
        (15, 18, 0.2185), (18, 19, 0.1292), (19, 20, 0.0680),
        (10, 20, 0.2090), (10, 17, 0.0845), (10, 21, 0.0749),
        (10, 22, 0.1499), (21, 22, 0.0236), (15, 23, 0.2020),
        (22, 24, 0.1790), (23, 24, 0.2700), (24, 25, 0.3292),
        (25, 26, 0.3800), (25, 27, 0.2087), (28, 27, 0.3960),
        (27, 29, 0.4153), (27, 30, 0.6027), (29, 30, 0.4533),
        (8, 28, 0.2000), (6, 28, 0.0599),
    ]

    for u, v, x in lines:
        G.add_edge(u, v, weight=x, reactance=x)

    return G


# ---------------------------------------------------------------------------
# Targeted failure analysis
# ---------------------------------------------------------------------------

def line_failure_sweep(G: nx.Graph, num_scales: int = 20
                       ) -> List[Tuple[Tuple[int, int], float, float]]:
    """Remove each line individually and measure the impact.

    Returns a list of (edge, delta_beta, lcc_fraction) sorted by impact.
    """
    baseline = compute_compression_spectrum(G, num_scales=num_scales)
    n = G.number_of_nodes()
    results = []

    for u, v in G.edges():
        G_tmp = G.copy()
        G_tmp.remove_edge(u, v)

        if nx.is_connected(G_tmp):
            lcc_frac = 1.0
        else:
            lcc = max(nx.connected_components(G_tmp), key=len)
            lcc_frac = len(lcc) / n

        try:
            spec = compute_compression_spectrum(G_tmp, num_scales=num_scales)
            delta_beta = abs(spec.beta - baseline.beta)
        except Exception:
            delta_beta = float("inf")

        results.append(((u, v), delta_beta, lcc_frac))

    results.sort(key=lambda x: -x[1])
    return results


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Power Grid Resilience Analysis")
    print("=" * 60)

    # === IEEE 14-Bus System =================================================
    print("\n--- IEEE 14-Bus System ---")
    G14 = build_ieee14()
    print(f"  Buses (nodes): {G14.number_of_nodes()}")
    print(f"  Lines (edges): {G14.number_of_edges()}")
    print(f"  Diameter: {nx.diameter(G14)}")
    print(f"  Avg clustering: {nx.average_clustering(G14):.4f}")

    # Compression spectrum
    spec14 = compute_compression_spectrum(G14, num_scales=20)
    print(f"\n  Compression exponent beta: {spec14.beta:.4f}")
    print(f"  Scale consistency var:     {spec14.scale_consistency:.6f}")

    # Binder cumulant
    scales14, binder14 = compute_binder_cumulant(G14, num_scales=20)
    pt14 = detect_phase_transition(scales14, binder14)
    if pt14:
        print(f"  Phase transition at scale: {pt14:.1f}")
    else:
        print(f"  No clear phase transition detected")

    # Critical lines
    print("\n  Top-5 critical lines (by compression sensitivity):")
    crits14 = identify_critical_edges(G14, top_k=5, num_scales=20)
    for (u, v), db in crits14:
        print(f"    Line ({u:2d}, {v:2d})  |delta beta| = {db:.4f}")

    # Line failure sweep
    print("\n  Full line-failure sweep:")
    sweep14 = line_failure_sweep(G14)
    print(f"    Most critical : Line {sweep14[0][0]}  "
          f"|db|={sweep14[0][1]:.4f}  LCC={sweep14[0][2]:.2f}")
    print(f"    Least critical: Line {sweep14[-1][0]}  "
          f"|db|={sweep14[-1][1]:.4f}  LCC={sweep14[-1][2]:.2f}")

    # Cascade simulation
    print("\n  Cascade simulation (betweenness, 8 removals):")
    cascade14 = simulate_cascade(G14, n_removals=8, strategy="betweenness",
                                  num_scales=15, seed=42)
    for i, (edge, lcc, beta) in enumerate(zip(
            cascade14.removed_edges, cascade14.lcc_sizes, cascade14.betas)):
        print(f"    Step {i+1}: remove {str(edge):10s} "
              f"LCC={lcc:2d}/{G14.number_of_nodes()}  beta={beta:.4f}")

    # === IEEE 30-Bus System =================================================
    print("\n--- IEEE 30-Bus System ---")
    G30 = build_ieee30()
    print(f"  Buses (nodes): {G30.number_of_nodes()}")
    print(f"  Lines (edges): {G30.number_of_edges()}")

    spec30 = compute_compression_spectrum(G30, num_scales=25)
    print(f"\n  Compression exponent beta: {spec30.beta:.4f}")
    print(f"  Scale consistency var:     {spec30.scale_consistency:.6f}")

    crits30 = identify_critical_edges(G30, top_k=5, num_scales=20)
    print("\n  Top-5 critical lines:")
    for (u, v), db in crits30:
        print(f"    Line ({u:2d}, {v:2d})  |delta beta| = {db:.4f}")

    # === Plotting ===========================================================
    fig = plt.figure(figsize=(18, 14))

    # --- Row 1: IEEE 14-bus -------------------------------------------------
    # Network layout
    ax1 = fig.add_subplot(2, 3, 1)
    pos14 = nx.spring_layout(G14, seed=42)
    # Colour critical edges
    crit_set = set(e for (e, _) in crits14)
    edge_colors = ["red" if (u, v) in crit_set or (v, u) in crit_set
                   else "gray" for u, v in G14.edges()]
    nx.draw_networkx(G14, pos=pos14, ax=ax1, node_size=200, font_size=7,
                     node_color="skyblue", edge_color=edge_colors,
                     width=[2 if c == "red" else 1 for c in edge_colors])
    ax1.set_title("IEEE 14-Bus (red = critical lines)")

    # Compression spectrum
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(spec14.scales, spec14.values, "b-o", markersize=4, linewidth=1.5)
    ax2.set_xlabel("Scale $\\ell$ (hops)")
    ax2.set_ylabel("$C(\\ell)$")
    ax2.set_title(f"Compression Spectrum ($\\beta$={spec14.beta:.3f})")

    # Cascade
    ax3 = fig.add_subplot(2, 3, 3)
    steps = np.arange(1, len(cascade14.lcc_sizes) + 1)
    ax3_twin = ax3.twinx()
    ln1 = ax3.plot(steps, cascade14.lcc_sizes, "r-o", markersize=4,
                   label="LCC size")
    ln2 = ax3_twin.plot(steps, cascade14.betas, "b-s", markersize=4,
                        label="$\\beta$")
    ax3.set_xlabel("Edges removed")
    ax3.set_ylabel("LCC size", color="red")
    ax3_twin.set_ylabel("$\\beta$", color="blue")
    lns = ln1 + ln2
    labs = [l.get_label() for l in lns]
    ax3.legend(lns, labs, fontsize=8)
    ax3.set_title("Cascade Failure (14-bus)")

    # --- Row 2: IEEE 30-bus and comparisons ---------------------------------
    # Network layout
    ax4 = fig.add_subplot(2, 3, 4)
    pos30 = nx.spring_layout(G30, seed=42)
    crit_set30 = set(e for (e, _) in crits30)
    edge_colors30 = ["red" if (u, v) in crit_set30 or (v, u) in crit_set30
                     else "gray" for u, v in G30.edges()]
    nx.draw_networkx(G30, pos=pos30, ax=ax4, node_size=120, font_size=5,
                     node_color="lightgreen", edge_color=edge_colors30,
                     width=[2 if c == "red" else 0.8 for c in edge_colors30])
    ax4.set_title("IEEE 30-Bus (red = critical lines)")

    # Compression comparison
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(spec14.scales, spec14.values, "b-o", markersize=3,
             label=f"14-bus ($\\beta$={spec14.beta:.3f})")
    ax5.plot(spec30.scales, spec30.values, "g-s", markersize=3,
             label=f"30-bus ($\\beta$={spec30.beta:.3f})")
    ax5.set_xlabel("Scale $\\ell$ (hops)")
    ax5.set_ylabel("$C(\\ell)$")
    ax5.set_title("Compression Spectra Comparison")
    ax5.legend(fontsize=8)

    # Sensitivity bar chart for 14-bus
    ax6 = fig.add_subplot(2, 3, 6)
    sweep_top = sweep14[:10]
    labels = [f"({u},{v})" for (u, v), _, _ in sweep_top]
    deltas = [db for _, db, _ in sweep_top]
    lccs = [lf for _, _, lf in sweep_top]
    x_pos = np.arange(len(labels))
    bars = ax6.bar(x_pos, deltas, color="tomato", alpha=0.8, label="$|\\Delta\\beta|$")
    ax6_twin = ax6.twinx()
    ax6_twin.plot(x_pos, lccs, "ko-", markersize=5, label="LCC fraction")
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(labels, rotation=45, fontsize=7)
    ax6.set_ylabel("$|\\Delta\\beta|$", color="tomato")
    ax6_twin.set_ylabel("LCC fraction", color="black")
    ax6.set_title("14-Bus: Line Vulnerability Ranking")
    # Combined legend
    lines_leg = [bars] + ax6_twin.get_lines()
    labs_leg = ["$|\\Delta\\beta|$", "LCC fraction"]
    ax6.legend(lines_leg, labs_leg, fontsize=7, loc="lower left")

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "power_grid_results.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nFigure saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
