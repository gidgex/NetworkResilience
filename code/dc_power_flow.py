#!/usr/bin/env python3
"""
dc_power_flow.py -- DC Power Flow Model with Cascading Failure Simulation
==========================================================================

Implements the linearized DC power flow approximation for AC power systems,
along with load redistribution and cascading failure detection.

Theory:
    The DC power flow approximation linearizes the AC power flow equations
    under the assumptions that:
      - Voltage magnitudes are approximately 1.0 p.u.
      - Voltage angle differences across lines are small
      - Line resistances are negligible compared to reactances

    This yields the linear system:
        P = B * theta
    where:
      P     = vector of net real power injections at each bus (MW)
      B     = bus susceptance matrix (B_ij = -1/x_ij for connected buses)
      theta = vector of voltage angles (radians)

    Line flows are computed as:
        f_ij = (theta_i - theta_j) / x_ij

Cascading failure model:
    1. An initial line is tripped (removed).
    2. Power is redistributed to remaining lines using the DC power flow.
    3. Any line whose |flow| > rated_capacity is overloaded and trips.
    4. Repeat from step 2 until no more overloads or the system islands.

Includes full IEEE 14-bus test system data with all 20 lines.

Dependencies: numpy

Author: Daniel R. Greer
Date: March 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ======================================================================
# Data structures
# ======================================================================

@dataclass
class Bus:
    """A bus (node) in the power system."""
    bus_id: int
    name: str = ""
    p_gen: float = 0.0    # Generation (MW)
    p_load: float = 0.0   # Load (MW)
    is_slack: bool = False # Slack (reference) bus

    @property
    def p_net(self) -> float:
        """Net injection = generation - load."""
        return self.p_gen - self.p_load


@dataclass
class Line:
    """A transmission line (branch) in the power system."""
    line_id: int
    from_bus: int
    to_bus: int
    reactance: float      # p.u. reactance
    capacity: float       # MW thermal limit
    in_service: bool = True

    @property
    def susceptance(self) -> float:
        """Susceptance b = 1/x."""
        return 1.0 / self.reactance if self.reactance != 0 else 0.0


@dataclass
class PowerFlowResult:
    """Result of a DC power flow solution."""
    theta: np.ndarray            # Bus voltage angles (radians)
    line_flows: Dict[int, float] # line_id -> flow (MW)
    converged: bool = True
    island_detected: bool = False


@dataclass
class CascadeStep:
    """One step in a cascading failure sequence."""
    step: int
    tripped_lines: List[int]     # Lines that tripped this step
    overloaded_lines: List[int]  # Lines that are overloaded after redistribution
    line_flows: Dict[int, float]
    total_load_served: float     # MW of load still being served
    n_islands: int               # Number of disconnected islands


@dataclass
class CascadeResult:
    """Full result of a cascading failure simulation."""
    initial_trigger: List[int]   # Lines initially removed
    steps: List[CascadeStep] = field(default_factory=list)
    total_lines_lost: int = 0
    final_load_served: float = 0.0
    blackout: bool = False


# ======================================================================
# DC Power Flow Solver
# ======================================================================

class DCPowerFlow:
    """DC power flow model for a power system.

    Parameters
    ----------
    buses : list of Bus
        System buses. Exactly one must have is_slack=True.
    lines : list of Line
        Transmission lines connecting the buses.
    """

    def __init__(self, buses: List[Bus], lines: List[Line]):
        self.buses = {b.bus_id: b for b in buses}
        self.lines = {l.line_id: l for l in lines}
        self.bus_ids = sorted(self.buses.keys())
        self.n_bus = len(self.bus_ids)
        self._bus_idx = {bid: i for i, bid in enumerate(self.bus_ids)}

        # Identify slack bus
        slack_buses = [b for b in buses if b.is_slack]
        if not slack_buses:
            raise ValueError("No slack bus defined.")
        self.slack_id = slack_buses[0].bus_id

    def _build_B_matrix(self) -> np.ndarray:
        """Build the bus susceptance matrix B.

        B_ii = sum of susceptances of all lines connected to bus i
        B_ij = -susceptance of line connecting bus i and bus j

        Returns
        -------
        ndarray, shape (n_bus, n_bus)
        """
        B = np.zeros((self.n_bus, self.n_bus))
        for line in self.lines.values():
            if not line.in_service:
                continue
            i = self._bus_idx[line.from_bus]
            j = self._bus_idx[line.to_bus]
            b = line.susceptance
            B[i, i] += b
            B[j, j] += b
            B[i, j] -= b
            B[j, i] -= b
        return B

    def solve(self) -> PowerFlowResult:
        """Solve the DC power flow: P = B * theta.

        The slack bus angle is fixed at 0. We remove the slack bus row/column
        from B, solve for the remaining angles, then compute line flows.

        Returns
        -------
        PowerFlowResult
        """
        B = self._build_B_matrix()
        slack_idx = self._bus_idx[self.slack_id]

        # Net power injection vector
        P = np.array([self.buses[bid].p_net for bid in self.bus_ids])

        # Remove slack bus row and column
        mask = np.ones(self.n_bus, dtype=bool)
        mask[slack_idx] = False
        B_red = B[np.ix_(mask, mask)]
        P_red = P[mask]

        # Check for singularity (islanding)
        theta = np.zeros(self.n_bus)
        try:
            if B_red.shape[0] == 0:
                return PowerFlowResult(
                    theta=theta, line_flows={}, converged=False,
                    island_detected=True
                )
            # Check condition number
            if np.linalg.matrix_rank(B_red) < B_red.shape[0]:
                return PowerFlowResult(
                    theta=theta, line_flows={},
                    converged=False, island_detected=True
                )
            theta_red = np.linalg.solve(B_red, P_red)
        except np.linalg.LinAlgError:
            return PowerFlowResult(
                theta=theta, line_flows={},
                converged=False, island_detected=True
            )

        # Insert solved angles (slack stays at 0)
        idx = 0
        for i in range(self.n_bus):
            if i != slack_idx:
                theta[i] = theta_red[idx]
                idx += 1

        # Compute line flows: f_ij = (theta_i - theta_j) / x_ij
        line_flows = {}
        for line in self.lines.values():
            if not line.in_service:
                line_flows[line.line_id] = 0.0
                continue
            i = self._bus_idx[line.from_bus]
            j = self._bus_idx[line.to_bus]
            flow = (theta[i] - theta[j]) / line.reactance
            line_flows[line.line_id] = flow

        return PowerFlowResult(
            theta=theta, line_flows=line_flows, converged=True
        )

    def detect_overloads(
        self, line_flows: Dict[int, float]
    ) -> List[int]:
        """Detect lines where |flow| exceeds rated capacity.

        Parameters
        ----------
        line_flows : dict
            Mapping from line_id to flow in MW.

        Returns
        -------
        list of int
            Line IDs that are overloaded.
        """
        overloaded = []
        for lid, flow in line_flows.items():
            line = self.lines[lid]
            if line.in_service and abs(flow) > line.capacity:
                overloaded.append(lid)
        return overloaded

    def trip_lines(self, line_ids: List[int]) -> None:
        """Remove lines from service (trip them).

        Parameters
        ----------
        line_ids : list of int
            Line IDs to trip.
        """
        for lid in line_ids:
            if lid in self.lines:
                self.lines[lid].in_service = False

    def total_load_served(self) -> float:
        """Estimate total load being served (simple: sum of all loads
        on buses that are connected to at least one generator via
        in-service lines)."""
        # Build connectivity graph from in-service lines
        import networkx as nx
        G = nx.Graph()
        for line in self.lines.values():
            if line.in_service:
                G.add_edge(line.from_bus, line.to_bus)

        # Find which buses have generators
        gen_buses = {b.bus_id for b in self.buses.values() if b.p_gen > 0}

        served = 0.0
        for comp in nx.connected_components(G):
            # If this island has at least one generator, loads are served
            if comp & gen_buses:
                for bid in comp:
                    if bid in self.buses:
                        served += self.buses[bid].p_load
        return served

    def simulate_cascade(
        self,
        initial_trips: List[int],
        max_steps: int = 20,
        verbose: bool = True,
    ) -> CascadeResult:
        """Simulate cascading failure starting from initial line trips.

        Parameters
        ----------
        initial_trips : list of int
            Line IDs to trip initially.
        max_steps : int
            Maximum cascade iterations.
        verbose : bool
            Print progress.

        Returns
        -------
        CascadeResult
        """
        import networkx as nx

        result = CascadeResult(initial_trigger=list(initial_trips))

        # Trip initial lines
        self.trip_lines(initial_trips)
        all_tripped = set(initial_trips)

        if verbose:
            print(f"  Initial trip: lines {initial_trips}")

        for step in range(max_steps):
            # Solve power flow
            pf = self.solve()

            if not pf.converged or pf.island_detected:
                # System has islanded -- try to solve per-island
                if verbose:
                    print(f"  Step {step + 1}: System islanded or singular.")

            # Detect overloads
            overloaded = self.detect_overloads(pf.line_flows)
            new_trips = [lid for lid in overloaded if lid not in all_tripped]

            # Count islands
            G = nx.Graph()
            for line in self.lines.values():
                if line.in_service:
                    G.add_edge(line.from_bus, line.to_bus)
            # Add isolated buses
            for bid in self.buses:
                if bid not in G:
                    G.add_node(bid)
            n_islands = nx.number_connected_components(G)

            load_served = self.total_load_served()

            cascade_step = CascadeStep(
                step=step + 1,
                tripped_lines=new_trips,
                overloaded_lines=overloaded,
                line_flows=dict(pf.line_flows),
                total_load_served=load_served,
                n_islands=n_islands,
            )
            result.steps.append(cascade_step)

            if verbose:
                print(f"  Step {step + 1}: overloaded={overloaded}, "
                      f"tripping={new_trips}, islands={n_islands}, "
                      f"load_served={load_served:.1f} MW")

            if not new_trips:
                # Cascade has stopped
                break

            # Trip overloaded lines
            self.trip_lines(new_trips)
            all_tripped.update(new_trips)

        result.total_lines_lost = len(all_tripped)
        result.final_load_served = result.steps[-1].total_load_served if result.steps else 0.0
        total_load = sum(b.p_load for b in self.buses.values())
        result.blackout = result.final_load_served < 0.1 * total_load

        return result

    def reset_lines(self) -> None:
        """Restore all lines to in-service."""
        for line in self.lines.values():
            line.in_service = True


# ======================================================================
# IEEE 14-Bus Test System Data
# ======================================================================

def build_ieee14() -> Tuple[List[Bus], List[Line]]:
    """Build the IEEE 14-bus test system with full bus and line data.

    Bus data from the standard IEEE 14-bus case:
    - Bus 1: Slack bus (generator)
    - Bus 2: PV bus (generator)
    - Bus 3: PV bus (generator)
    - Bus 6: PV bus (synchronous condenser)
    - Bus 8: PV bus (synchronous condenser)
    - Remaining: PQ (load) buses

    Line data: all 20 branches with reactances and thermal limits.

    Returns
    -------
    buses : list of Bus
    lines : list of Line
    """
    buses = [
        Bus(1,  "Bus 1 (Slack)", p_gen=232.4, p_load=0.0,   is_slack=True),
        Bus(2,  "Bus 2 (Gen)",   p_gen=40.0,  p_load=21.7),
        Bus(3,  "Bus 3 (Gen)",   p_gen=0.0,   p_load=94.2),
        Bus(4,  "Bus 4 (Load)",  p_gen=0.0,   p_load=47.8),
        Bus(5,  "Bus 5 (Load)",  p_gen=0.0,   p_load=7.6),
        Bus(6,  "Bus 6 (SC)",    p_gen=0.0,   p_load=11.2),
        Bus(7,  "Bus 7 (Load)",  p_gen=0.0,   p_load=0.0),
        Bus(8,  "Bus 8 (SC)",    p_gen=0.0,   p_load=0.0),
        Bus(9,  "Bus 9 (Load)",  p_gen=0.0,   p_load=29.5),
        Bus(10, "Bus 10 (Load)", p_gen=0.0,   p_load=9.0),
        Bus(11, "Bus 11 (Load)", p_gen=0.0,   p_load=3.5),
        Bus(12, "Bus 12 (Load)", p_gen=0.0,   p_load=6.1),
        Bus(13, "Bus 13 (Load)", p_gen=0.0,   p_load=13.5),
        Bus(14, "Bus 14 (Load)", p_gen=0.0,   p_load=14.9),
    ]

    # All 20 lines/transformers of the IEEE 14-bus system
    # (line_id, from_bus, to_bus, reactance_pu, capacity_MW)
    lines = [
        Line(1,  1,  2,  0.05917, 200.0),
        Line(2,  1,  5,  0.22304, 150.0),
        Line(3,  2,  3,  0.19797, 150.0),
        Line(4,  2,  4,  0.17632, 150.0),
        Line(5,  2,  5,  0.17388, 150.0),
        Line(6,  3,  4,  0.17103, 150.0),
        Line(7,  4,  5,  0.04211, 200.0),
        Line(8,  4,  7,  0.20912, 100.0),
        Line(9,  4,  9,  0.55618,  80.0),
        Line(10, 5,  6,  0.25202, 100.0),
        Line(11, 6,  11, 0.19890,  60.0),
        Line(12, 6,  12, 0.25581,  60.0),
        Line(13, 6,  13, 0.13027,  80.0),
        Line(14, 7,  8,  0.17615,  60.0),
        Line(15, 7,  9,  0.11001,  80.0),
        Line(16, 9,  10, 0.08450,  60.0),
        Line(17, 9,  14, 0.27038,  60.0),
        Line(18, 10, 11, 0.19207,  60.0),
        Line(19, 12, 13, 0.19988,  60.0),
        Line(20, 13, 14, 0.34802,  60.0),
    ]

    return buses, lines


# ======================================================================
# Main demonstration
# ======================================================================

def main() -> None:
    """Run DC power flow analysis on the IEEE 14-bus system."""
    print("=" * 70)
    print("DC Power Flow Model with Cascading Failure Simulation")
    print("IEEE 14-Bus Test System")
    print("=" * 70)

    # --- Build system ---
    buses, lines = build_ieee14()
    model = DCPowerFlow(buses, lines)

    total_gen = sum(b.p_gen for b in buses)
    total_load = sum(b.p_load for b in buses)
    print(f"\nSystem: {len(buses)} buses, {len(lines)} lines")
    print(f"Total generation: {total_gen:.1f} MW")
    print(f"Total load:       {total_load:.1f} MW")

    # --- Normal operation power flow ---
    print("\n--- Normal Operation DC Power Flow ---")
    pf = model.solve()
    if pf.converged:
        print("Power flow converged.")
        print(f"\nBus angles (degrees):")
        for i, bid in enumerate(model.bus_ids):
            print(f"  Bus {bid:2d}: theta = {np.degrees(pf.theta[i]):8.3f} deg")

        print(f"\nLine flows (MW):")
        for lid in sorted(pf.line_flows.keys()):
            line = model.lines[lid]
            flow = pf.line_flows[lid]
            loading = abs(flow) / line.capacity * 100
            status = "OVERLOAD" if loading > 100 else "OK"
            print(f"  Line {lid:2d} ({line.from_bus:2d}->{line.to_bus:2d}): "
                  f"flow = {flow:8.2f} MW  "
                  f"({loading:5.1f}% of {line.capacity:.0f} MW) [{status}]")
    else:
        print("Power flow did not converge!")

    # --- Cascading failure: trip the most loaded line ---
    print("\n--- Cascading Failure Simulation ---")

    # Find the most loaded line
    max_loading = 0.0
    critical_line = 1
    for lid, flow in pf.line_flows.items():
        line = model.lines[lid]
        loading = abs(flow) / line.capacity
        if loading > max_loading:
            max_loading = loading
            critical_line = lid

    print(f"\nTriggering failure of the most loaded line: Line {critical_line} "
          f"({model.lines[critical_line].from_bus}->"
          f"{model.lines[critical_line].to_bus}), "
          f"loading = {max_loading * 100:.1f}%")

    model.reset_lines()
    cascade = model.simulate_cascade(
        initial_trips=[critical_line], max_steps=15, verbose=True
    )

    print(f"\n--- Cascade Summary ---")
    print(f"Total lines lost:    {cascade.total_lines_lost}")
    print(f"Final load served:   {cascade.final_load_served:.1f} / {total_load:.1f} MW")
    print(f"Blackout:            {cascade.blackout}")

    # --- Multiple N-1 contingency analysis ---
    print("\n--- N-1 Contingency Analysis ---")
    print("Testing loss of each individual line:\n")
    print(f"{'Line':>6s}  {'From':>4s}  {'To':>4s}  "
          f"{'Lines Lost':>10s}  {'Load Served':>11s}  {'Blackout':>8s}")
    print("-" * 60)

    for lid in sorted(model.lines.keys()):
        model.reset_lines()
        cascade_n1 = model.simulate_cascade(
            initial_trips=[lid], max_steps=10, verbose=False
        )
        line = model.lines[lid]
        print(f"  {lid:4d}  {line.from_bus:4d}  {line.to_bus:4d}  "
              f"{cascade_n1.total_lines_lost:10d}  "
              f"{cascade_n1.final_load_served:9.1f} MW  "
              f"{'YES' if cascade_n1.blackout else 'no':>8s}")

    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
