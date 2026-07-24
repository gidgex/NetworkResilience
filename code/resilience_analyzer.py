"""
Network Resilience Diagnostics
===============================

A Python tool for analysing network resilience using multiscale
compression spectra inspired by the Causal Topology Compression (CTC)
framework.

Features
--------
* Load networks from edge lists, adjacency matrices, or GraphML files
* Compute the multiscale compression spectrum C(l)
* Compute the compression exponent beta and scale-consistency variance
* Detect topological phase transitions via Binder-cumulant analysis
* Simulate cascade failures and measure compression response
* Generate resilience reports with matplotlib visualisations

Dependencies: numpy, scipy, networkx, matplotlib

Author: Research II Project
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
import networkx as nx
from scipy.sparse.csgraph import shortest_path
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CompressionSpectrum:
    """Multiscale compression spectrum C(l) for a network.

    Attributes
    ----------
    scales : ndarray
        Length scales l at which the compression was evaluated.
    values : ndarray
        Compression values C(l).
    beta : float
        Fitted compression exponent (power-law slope).
    scale_consistency : float
        Variance of residuals from the power-law fit
        (lower = more self-similar).
    """
    scales: NDArray
    values: NDArray
    beta: float = 0.0
    scale_consistency: float = 0.0


@dataclass
class CascadeResult:
    """Result of a cascade-failure simulation.

    Attributes
    ----------
    removed_edges : list of tuples
        Edges removed in order.
    lcc_sizes : list of int
        Size of the largest connected component after each removal.
    spectra : list of CompressionSpectrum
        Compression spectrum after each removal.
    betas : list of float
        Compression exponent after each removal.
    """
    removed_edges: List[Tuple[int, int]] = field(default_factory=list)
    lcc_sizes: List[int] = field(default_factory=list)
    spectra: List[CompressionSpectrum] = field(default_factory=list)
    betas: List[float] = field(default_factory=list)


@dataclass
class ResilienceReport:
    """Complete resilience analysis report.

    Attributes
    ----------
    network_name : str
    n_nodes : int
    n_edges : int
    spectrum : CompressionSpectrum
    binder_cumulant : ndarray
    phase_transition_scale : float or None
    cascade : CascadeResult or None
    critical_edges : list of tuples
    """
    network_name: str = ""
    n_nodes: int = 0
    n_edges: int = 0
    spectrum: CompressionSpectrum = field(default_factory=lambda:
        CompressionSpectrum(np.array([]), np.array([])))
    binder_cumulant: NDArray = field(default_factory=lambda: np.array([]))
    phase_transition_scale: Optional[float] = None
    cascade: Optional[CascadeResult] = None
    critical_edges: List[Tuple[int, int]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Network loading
# ---------------------------------------------------------------------------

def load_edge_list(path: str, directed: bool = False) -> nx.Graph:
    """Load a network from a whitespace-delimited edge list.

    Each line should contain: source target [weight].

    Parameters
    ----------
    path : str
        Path to the edge-list file.
    directed : bool
        If True, return a DiGraph.

    Returns
    -------
    nx.Graph or nx.DiGraph
    """
    if directed:
        return nx.read_edgelist(path, create_using=nx.DiGraph(),
                                nodetype=int, data=[("weight", float)])
    return nx.read_edgelist(path, nodetype=int, data=[("weight", float)])


def load_adjacency_matrix(matrix: NDArray, directed: bool = False) -> nx.Graph:
    """Create a network from a NumPy adjacency matrix.

    Parameters
    ----------
    matrix : ndarray, shape (n, n)
        Adjacency (or weight) matrix.
    directed : bool
        If True, return a DiGraph.

    Returns
    -------
    nx.Graph or nx.DiGraph
    """
    if directed:
        return nx.from_numpy_array(matrix, create_using=nx.DiGraph())
    return nx.from_numpy_array(matrix)


def load_graphml(path: str) -> nx.Graph:
    """Load a network from a GraphML file.

    Parameters
    ----------
    path : str

    Returns
    -------
    nx.Graph
    """
    return nx.read_graphml(path)


# ---------------------------------------------------------------------------
# Multiscale compression spectrum C(l)
# ---------------------------------------------------------------------------

def _ball_count(distance_matrix: NDArray, radius: float) -> NDArray:
    """For each node, count the number of nodes within *radius* hops.

    Parameters
    ----------
    distance_matrix : ndarray, shape (n, n)
        All-pairs shortest-path distances.
    radius : float

    Returns
    -------
    ndarray, shape (n,)
    """
    return (distance_matrix <= radius).sum(axis=1).astype(float)


def _compression_at_scale(distance_matrix: NDArray, radius: float) -> float:
    """Compute the compression ratio C(l) at a given scale l = radius.

    C(l) = 1 - H(B_l) / log2(n)

    where H(B_l) is the Shannon entropy of the normalised ball-size
    distribution and n is the number of nodes.  Intuitively, if all
    nodes see the same neighbourhood size at scale l, the distribution
    has low entropy and high compression.

    Parameters
    ----------
    distance_matrix : ndarray
    radius : float

    Returns
    -------
    float
        Compression value in [0, 1].
    """
    n = len(distance_matrix)
    if n <= 1:
        return 1.0

    counts = _ball_count(distance_matrix, radius)
    # Normalise to a probability distribution
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log2(probs))
    max_entropy = np.log2(n)
    if max_entropy == 0:
        return 1.0
    return 1.0 - entropy / max_entropy


def compute_compression_spectrum(G: nx.Graph,
                                 num_scales: int = 30,
                                 max_scale: Optional[float] = None
                                 ) -> CompressionSpectrum:
    """Compute the multiscale compression spectrum C(l) for a network.

    Parameters
    ----------
    G : nx.Graph
        Input network (must be connected or the largest connected
        component will be used).
    num_scales : int
        Number of scale samples.
    max_scale : float, optional
        Maximum scale (hop distance).  Defaults to the diameter.

    Returns
    -------
    CompressionSpectrum
    """
    # Work on largest connected component
    if not nx.is_connected(G):
        lcc_nodes = max(nx.connected_components(G), key=len)
        G = G.subgraph(lcc_nodes).copy()
        # Relabel nodes to 0..n-1
        G = nx.convert_node_labels_to_integers(G)

    n = G.number_of_nodes()
    A = nx.to_numpy_array(G)
    # Treat zero-weight edges as unit weight for distance
    A_binary = (A > 0).astype(float)
    dist_mat = shortest_path(A_binary, directed=False, unweighted=True)

    diameter = dist_mat[dist_mat < np.inf].max()
    if max_scale is None:
        max_scale = diameter

    scales = np.linspace(1.0, max_scale, num_scales)
    values = np.array([_compression_at_scale(dist_mat, r) for r in scales])

    # Fit power law: C(l) ~ l^beta
    beta, sc_var = _fit_compression_exponent(scales, values)

    return CompressionSpectrum(
        scales=scales, values=values, beta=beta,
        scale_consistency=sc_var)


def _fit_compression_exponent(scales: NDArray, values: NDArray
                              ) -> Tuple[float, float]:
    """Fit a power-law C(l) = a * l^beta to the spectrum.

    Returns (beta, residual_variance).
    """
    # Use log-log linear regression
    mask = (values > 0) & (scales > 0)
    if mask.sum() < 3:
        return 0.0, 0.0

    log_s = np.log(scales[mask])
    log_v = np.log(values[mask])

    coeffs = np.polyfit(log_s, log_v, 1)
    beta = coeffs[0]
    predicted = np.polyval(coeffs, log_s)
    residuals = log_v - predicted
    sc_var = float(np.var(residuals))

    return float(beta), sc_var


# ---------------------------------------------------------------------------
# Binder cumulant for phase-transition detection
# ---------------------------------------------------------------------------

def compute_binder_cumulant(G: nx.Graph,
                            num_scales: int = 30,
                            max_scale: Optional[float] = None
                            ) -> Tuple[NDArray, NDArray]:
    """Compute the Binder cumulant U(l) across scales.

    U(l) = 1 - <m^4> / (3 <m^2>^2)

    where m is the ball-size distribution at scale l.  A sharp dip in
    U(l) signals a topological phase transition.

    Parameters
    ----------
    G : nx.Graph
    num_scales : int
    max_scale : float, optional

    Returns
    -------
    scales : ndarray
    binder : ndarray
    """
    if not nx.is_connected(G):
        lcc_nodes = max(nx.connected_components(G), key=len)
        G = G.subgraph(lcc_nodes).copy()
        G = nx.convert_node_labels_to_integers(G)

    A_binary = (nx.to_numpy_array(G) > 0).astype(float)
    dist_mat = shortest_path(A_binary, directed=False, unweighted=True)
    diameter = dist_mat[dist_mat < np.inf].max()
    if max_scale is None:
        max_scale = diameter

    scales = np.linspace(1.0, max_scale, num_scales)
    binder = np.zeros(num_scales)

    for i, r in enumerate(scales):
        counts = _ball_count(dist_mat, r)
        m2 = np.mean(counts ** 2)
        m4 = np.mean(counts ** 4)
        if m2 > 0:
            binder[i] = 1.0 - m4 / (3.0 * m2 ** 2)
        else:
            binder[i] = 0.0

    return scales, binder


def detect_phase_transition(scales: NDArray, binder: NDArray
                            ) -> Optional[float]:
    """Detect the scale at which a topological phase transition occurs.

    Looks for the location of the minimum Binder cumulant.

    Parameters
    ----------
    scales : ndarray
    binder : ndarray

    Returns
    -------
    float or None
        Scale of the phase transition, or None if none detected.
    """
    if len(binder) < 3:
        return None

    # Look for the most prominent dip
    min_idx = int(np.argmin(binder))
    # Check that it is actually a local minimum (not at boundaries)
    if 0 < min_idx < len(binder) - 1:
        if (binder[min_idx] < binder[min_idx - 1] and
                binder[min_idx] < binder[min_idx + 1]):
            return float(scales[min_idx])

    return None


# ---------------------------------------------------------------------------
# Cascade failure simulation
# ---------------------------------------------------------------------------

def simulate_cascade(G: nx.Graph,
                     n_removals: int = 10,
                     strategy: str = "betweenness",
                     num_scales: int = 20,
                     seed: int = 0) -> CascadeResult:
    """Simulate sequential edge removals and track compression response.

    Parameters
    ----------
    G : nx.Graph
        Input network.
    n_removals : int
        Number of edges to remove.
    strategy : str
        "betweenness" (remove highest-betweenness edge first),
        "random" (remove edges at random),
        "weight" (remove highest-weight edge first).
    num_scales : int
        Number of scales for compression spectrum.
    seed : int

    Returns
    -------
    CascadeResult
    """
    rng = np.random.default_rng(seed)
    G_work = G.copy()
    result = CascadeResult()

    for step in range(n_removals):
        if G_work.number_of_edges() == 0:
            break

        # Select edge to remove
        if strategy == "betweenness":
            eb = nx.edge_betweenness_centrality(G_work)
            edge = max(eb, key=eb.get)
        elif strategy == "weight":
            edges_w = [(u, v, d.get("weight", 1.0))
                       for u, v, d in G_work.edges(data=True)]
            edge = max(edges_w, key=lambda x: x[2])[:2]
        else:  # random
            edges_list = list(G_work.edges())
            edge = edges_list[rng.integers(len(edges_list))]

        G_work.remove_edge(*edge)
        result.removed_edges.append(edge)

        # Largest connected component size
        if G_work.number_of_nodes() > 0:
            lcc = max(nx.connected_components(G_work), key=len)
            result.lcc_sizes.append(len(lcc))
        else:
            result.lcc_sizes.append(0)

        # Compression spectrum (on LCC)
        if G_work.number_of_edges() > 0 and G_work.number_of_nodes() > 2:
            try:
                spec = compute_compression_spectrum(G_work,
                                                    num_scales=num_scales)
                result.spectra.append(spec)
                result.betas.append(spec.beta)
            except Exception:
                result.spectra.append(CompressionSpectrum(
                    np.array([]), np.array([])))
                result.betas.append(0.0)
        else:
            result.spectra.append(CompressionSpectrum(
                np.array([]), np.array([])))
            result.betas.append(0.0)

    return result


def identify_critical_edges(G: nx.Graph, top_k: int = 5,
                            num_scales: int = 20) -> List[Tuple]:
    """Identify the most critical edges by compression sensitivity.

    For each edge, temporarily remove it, recompute the compression
    exponent beta, and measure the change.  Return the top-k edges
    whose removal causes the largest |delta beta|.

    Parameters
    ----------
    G : nx.Graph
    top_k : int
    num_scales : int

    Returns
    -------
    list of (edge, delta_beta)
    """
    baseline = compute_compression_spectrum(G, num_scales=num_scales)
    base_beta = baseline.beta

    sensitivities = []
    for u, v in G.edges():
        G_tmp = G.copy()
        G_tmp.remove_edge(u, v)
        if G_tmp.number_of_edges() == 0:
            continue
        try:
            spec = compute_compression_spectrum(G_tmp, num_scales=num_scales)
            delta = abs(spec.beta - base_beta)
            sensitivities.append(((u, v), delta))
        except Exception:
            continue

    sensitivities.sort(key=lambda x: -x[1])
    return sensitivities[:top_k]


# ---------------------------------------------------------------------------
# Report generation and plotting
# ---------------------------------------------------------------------------

def generate_report(G: nx.Graph,
                    name: str = "Network",
                    cascade_steps: int = 10,
                    cascade_strategy: str = "betweenness",
                    num_scales: int = 25,
                    seed: int = 0) -> ResilienceReport:
    """Generate a complete resilience analysis report.

    Parameters
    ----------
    G : nx.Graph
    name : str
    cascade_steps : int
    cascade_strategy : str
    num_scales : int
    seed : int

    Returns
    -------
    ResilienceReport
    """
    report = ResilienceReport(
        network_name=name,
        n_nodes=G.number_of_nodes(),
        n_edges=G.number_of_edges(),
    )

    # Compression spectrum
    report.spectrum = compute_compression_spectrum(G, num_scales=num_scales)

    # Binder cumulant
    scales, binder = compute_binder_cumulant(G, num_scales=num_scales)
    report.binder_cumulant = binder
    report.phase_transition_scale = detect_phase_transition(scales, binder)

    # Cascade simulation
    report.cascade = simulate_cascade(
        G, n_removals=cascade_steps, strategy=cascade_strategy,
        num_scales=num_scales, seed=seed)

    # Critical edges
    report.critical_edges = identify_critical_edges(G, top_k=5,
                                                    num_scales=num_scales)

    return report


def plot_report(report: ResilienceReport,
                save_path: Optional[str] = None,
                show: bool = True) -> None:
    """Generate matplotlib visualisations of a resilience report.

    Creates a 2x3 figure with:
    1. Network graph (spring layout)
    2. Compression spectrum C(l)
    3. Binder cumulant U(l)
    4. Cascade: LCC size vs removals
    5. Cascade: beta vs removals
    6. Critical edges table

    Parameters
    ----------
    report : ResilienceReport
    save_path : str, optional
    show : bool
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"Resilience Report: {report.network_name}", fontsize=14)

    # --- 1. Compression spectrum --------------------------------------------
    ax = axes[0, 0]
    if len(report.spectrum.scales) > 0:
        ax.plot(report.spectrum.scales, report.spectrum.values,
                "b-o", markersize=3, linewidth=1.5)
        ax.set_xlabel("Scale $\\ell$ (hops)")
        ax.set_ylabel("$C(\\ell)$")
        ax.set_title(f"Compression Spectrum ($\\beta$={report.spectrum.beta:.3f})")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_title("Compression Spectrum")

    # --- 2. Log-log compression spectrum ------------------------------------
    ax = axes[0, 1]
    if len(report.spectrum.scales) > 0:
        mask = report.spectrum.values > 0
        if mask.any():
            ax.loglog(report.spectrum.scales[mask],
                      report.spectrum.values[mask],
                      "b-o", markersize=3, linewidth=1.5)
        ax.set_xlabel("Scale $\\ell$ (log)")
        ax.set_ylabel("$C(\\ell)$ (log)")
        ax.set_title(f"Log-Log Spectrum (var={report.spectrum.scale_consistency:.4f})")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_title("Log-Log Spectrum")

    # --- 3. Binder cumulant -------------------------------------------------
    ax = axes[0, 2]
    if len(report.binder_cumulant) > 0:
        scales_b = np.linspace(1, len(report.binder_cumulant),
                               len(report.binder_cumulant))
        ax.plot(scales_b, report.binder_cumulant,
                "g-s", markersize=3, linewidth=1.5)
        if report.phase_transition_scale is not None:
            ax.axvline(x=report.phase_transition_scale, color="red",
                       linestyle="--", label=f"Transition at {report.phase_transition_scale:.1f}")
            ax.legend(fontsize=8)
        ax.set_xlabel("Scale $\\ell$")
        ax.set_ylabel("$U(\\ell)$")
        ax.set_title("Binder Cumulant")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_title("Binder Cumulant")

    # --- 4. Cascade: LCC size -----------------------------------------------
    ax = axes[1, 0]
    cascade = report.cascade
    if cascade and cascade.lcc_sizes:
        steps = np.arange(1, len(cascade.lcc_sizes) + 1)
        ax.plot(steps, cascade.lcc_sizes, "r-o", markersize=4, linewidth=1.5)
        ax.set_xlabel("Edges removed")
        ax.set_ylabel("LCC size")
        ax.set_title("Cascade: Largest Component")
        ax.axhline(y=report.n_nodes * 0.5, color="orange", linestyle=":",
                   alpha=0.7, label="50% threshold")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No cascade data", ha="center", va="center")
        ax.set_title("Cascade: Largest Component")

    # --- 5. Cascade: beta ---------------------------------------------------
    ax = axes[1, 1]
    if cascade and cascade.betas:
        steps = np.arange(1, len(cascade.betas) + 1)
        ax.plot(steps, cascade.betas, "m-s", markersize=4, linewidth=1.5)
        ax.set_xlabel("Edges removed")
        ax.set_ylabel("$\\beta$")
        ax.set_title("Cascade: Compression Exponent")
    else:
        ax.text(0.5, 0.5, "No cascade data", ha="center", va="center")
        ax.set_title("Cascade: Compression Exponent")

    # --- 6. Critical edges table --------------------------------------------
    ax = axes[1, 2]
    ax.axis("off")
    if report.critical_edges:
        col_labels = ["Edge", "$|\\Delta\\beta|$"]
        table_data = [
            [f"({e[0]}, {e[1]})" if isinstance(e, tuple) else str(e),
             f"{db:.4f}"]
            for (e, db) in report.critical_edges
        ]
        table = ax.table(cellText=table_data, colLabels=col_labels,
                         loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.4)
        ax.set_title("Top-5 Critical Edges")
    else:
        ax.text(0.5, 0.5, "No critical edge data",
                ha="center", va="center")
        ax.set_title("Critical Edges")

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Report figure saved to {save_path}")

    if show:
        plt.show()


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _demo():
    """Quick demonstration on a random graph."""
    print("=" * 60)
    print("Network Resilience Analyzer - Demo")
    print("=" * 60)

    np.random.seed(42)
    G = nx.barabasi_albert_graph(50, 3, seed=42)

    print(f"Network: Barabasi-Albert (n=50, m=3)")
    print(f"  Nodes: {G.number_of_nodes()}")
    print(f"  Edges: {G.number_of_edges()}")

    report = generate_report(G, name="BA(50,3)", cascade_steps=10, seed=42)

    print(f"\nCompression spectrum:")
    print(f"  Beta (exponent)      : {report.spectrum.beta:.4f}")
    print(f"  Scale consistency    : {report.spectrum.scale_consistency:.6f}")
    print(f"  Phase transition     : {report.phase_transition_scale}")

    print(f"\nCritical edges (by compression sensitivity):")
    for (u, v), db in report.critical_edges:
        print(f"  ({u:2d}, {v:2d})  |delta beta| = {db:.4f}")

    if report.cascade:
        print(f"\nCascade simulation (betweenness strategy, 10 removals):")
        for i, (edge, lcc, beta) in enumerate(zip(
                report.cascade.removed_edges,
                report.cascade.lcc_sizes,
                report.cascade.betas)):
            print(f"  Step {i+1:2d}: remove {str(edge):12s} "
                  f"LCC={lcc:3d}  beta={beta:.4f}")

    plot_report(report, save_path="resilience_demo_report.png", show=True)


if __name__ == "__main__":
    _demo()
