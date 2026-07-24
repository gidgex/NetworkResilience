# Network Resilience Diagnostics

A Python toolkit for analysing network resilience using multiscale
compression spectra inspired by the Causal Topology Compression (CTC)
framework.

## Features

- **Load networks** from edge lists, adjacency matrices, or GraphML files
- **Multiscale compression spectrum** C(l): measures how compressible
  the neighbourhood structure is at each hop-distance scale
- **Compression exponent** beta: power-law slope of C(l), characterising
  the network's self-similarity
- **Scale-consistency variance**: residuals from the power-law fit
  (lower = more regular structure)
- **Binder cumulant analysis**: detects topological phase transitions
  as sharp dips in U(l)
- **Cascade failure simulation**: sequential edge removal with
  betweenness, random, or weight-based targeting
- **Critical edge identification**: ranks edges by their impact on the
  compression exponent
- **Automated report generation** with matplotlib visualisations

## Installation

### Requirements

- Python 3.9+
- NumPy
- SciPy
- NetworkX
- Matplotlib

### Setup

```bash
pip install numpy scipy networkx matplotlib
```

No additional installation is needed.

## Quick Start

```python
import networkx as nx
from code.resilience_analyzer import (
    compute_compression_spectrum,
    identify_critical_edges,
    generate_report,
    plot_report,
)

# Load or create a network
G = nx.karate_club_graph()

# Compute the compression spectrum
spec = compute_compression_spectrum(G)
print(f"Compression exponent: {spec.beta:.4f}")

# Identify critical edges
crits = identify_critical_edges(G, top_k=5)
for edge, delta in crits:
    print(f"  Edge {edge}: |delta beta| = {delta:.4f}")

# Full resilience report
report = generate_report(G, name="Karate Club")
plot_report(report, save_path="karate_report.png")
```

## API Reference

### Network Loading

- `load_edge_list(path, directed=False)` -- load from whitespace-delimited edge list
- `load_adjacency_matrix(matrix, directed=False)` -- create from NumPy array
- `load_graphml(path)` -- load from GraphML file

### Core Analysis

#### `compute_compression_spectrum(G, num_scales=30, max_scale=None)`
Compute the multiscale compression spectrum C(l).

**Returns:** `CompressionSpectrum` with attributes:
- `scales` (ndarray): scale values
- `values` (ndarray): compression values
- `beta` (float): compression exponent
- `scale_consistency` (float): residual variance

#### `compute_binder_cumulant(G, num_scales=30, max_scale=None)`
Compute the Binder cumulant U(l) for phase-transition detection.

**Returns:** `(scales, binder)` ndarrays

#### `detect_phase_transition(scales, binder)`
Find the scale at which U(l) has its sharpest dip.

**Returns:** float or None

### Failure Analysis

#### `simulate_cascade(G, n_removals=10, strategy="betweenness", ...)`
Simulate sequential edge failures and track network response.

Strategies:
- `"betweenness"`: remove highest-betweenness edge first
- `"random"`: random removal
- `"weight"`: remove heaviest edge first

**Returns:** `CascadeResult` with `removed_edges`, `lcc_sizes`, `spectra`, `betas`

#### `identify_critical_edges(G, top_k=5, num_scales=20)`
Rank edges by compression sensitivity (|delta beta| when removed).

**Returns:** list of `((u, v), delta_beta)` tuples

### Report Generation

#### `generate_report(G, name, cascade_steps, cascade_strategy, ...)`
Run the complete analysis pipeline.

**Returns:** `ResilienceReport`

#### `plot_report(report, save_path=None, show=True)`
Generate a 2x3 matplotlib figure with all diagnostics.

## Example: Power Grid Analysis

```bash
python code/power_grid_example.py
```

Analyses synthetic IEEE 14-bus and 30-bus test systems:

1. **Normal operation**: Computes C(l), beta, and Binder cumulant
2. **Line failures**: Sweeps all lines and ranks by vulnerability
3. **Cascade simulation**: Removes 8 lines by betweenness centrality
   and tracks LCC fragmentation and compression changes
4. **Critical lines**: Identifies the 5 most structurally important
   transmission lines

### Sample Output (IEEE 14-bus)

| Metric                   | Value  |
|--------------------------|--------|
| Nodes                    | 14     |
| Edges                    | 20     |
| Compression exponent     | ~0.3   |
| Scale consistency        | ~0.001 |
| Most critical line       | (4,5)  |

## Background: The Compression Spectrum

The compression spectrum C(l) measures how uniform the neighbourhood
structure of a network is at each hop-distance scale l:

    C(l) = 1 - H(B_l) / log2(n)

where B_l is the distribution of ball sizes (number of nodes within l
hops of each node) and H is Shannon entropy. When all nodes see
similar-sized neighbourhoods, H is low and C is high.

The compression exponent beta (from fitting C(l) ~ l^beta) captures
how quickly the network becomes "compressible" at larger scales.
Networks with regular, self-similar structure have consistent beta
across scales (low scale-consistency variance).

Cascade failures that fragment the network cause sharp drops in beta,
providing an early-warning signal for structural collapse.

## File Structure

```
NetworkResilience/
  README.md
  code/
    resilience_analyzer.py   # Core analysis library
    power_grid_example.py    # IEEE test system example
```

## Performance Notes

The compression spectrum requires all-pairs shortest paths (O(n^3) for
dense graphs via Floyd-Warshall, or O(n * m * log n) via repeated
Dijkstra).  For networks with more than ~1000 nodes, consider sampling
a subset of nodes for the ball-count computation.

Critical-edge identification recomputes the spectrum once per edge,
so it scales as O(|E| * n^3) in the worst case.  For large networks,
reduce `num_scales` or use the cascade simulation instead.

## License

MIT License
