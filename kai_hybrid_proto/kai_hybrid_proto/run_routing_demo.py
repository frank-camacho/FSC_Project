import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from topology import Topology, LinkProps
from phi_net import make_token, ProgrammedDelay
from omega_net import PolicyNet, RouteDecider

def synthetic_topology():
    nodes = list("ABCDEFGHZ")
    E = {
        ("A","B"): LinkProps(8.0, 2.0, "bronze"),
        ("B","E"): LinkProps(7.0, 2.0, "silver"),
        ("E","H"): LinkProps(6.0, 1.5, "silver"),
        ("H","Z"): LinkProps(9.0, 2.5, "bronze"),
        ("A","C"): LinkProps(6.0, 1.5, "silver"),
        ("C","F"): LinkProps(7.0, 1.8, "silver"),
        ("F","H"): LinkProps(5.0, 1.2, "gold"),
        ("A","D"): LinkProps(7.0, 2.0, "silver"),
        ("D","G"): LinkProps(6.0, 1.5, "silver"),
        ("G","Z"): LinkProps(8.0, 2.0, "bronze"),
        ("B","C"): LinkProps(3.0, 1.0, "gold"),
        ("E","F"): LinkProps(3.0, 1.0, "gold"),
        ("C","D"): LinkProps(3.5, 1.0, "gold"),
    }
    return Topology(nodes, E, seed=11)

def route_total_time_ms(topology: Topology, path, prog_delay, rng) -> float:
    total = 0.0
    for u,v in zip(path[:-1], path[1:]):
        t_there = topology.edge_latency_oneway(u,v)
        t_back = topology.edge_latency_oneway(v,u) if (v,u) in topology.edges else topology.edge_latency_oneway(u,v)
        cls = topology.edges[(u,v)].cls
        dprog = prog_delay.delay_for(cls, rng)
        total += t_there + t_back + dprog
    return total

def simulate_routing(outdir="outputs", seed=17):
    rng = np.random.default_rng(seed)
    topo = synthetic_topology()
    policy = PolicyNet(ttl_ms=1200.0, probe_period_ms=100.0, hysteresis=0.07, min_samples_to_switch=2)
    decider = RouteDecider(policy)
    prog_delay = ProgrammedDelay({"bronze": 14.0, "silver": 9.0, "gold": 5.0}, jitter_ms=0.8)

    candidates = [
        (0, ["A","B","E","H","Z"]),
        (1, ["A","C","F","H","Z"]),
        (2, ["A","D","G","Z"]),
    ]

    rows = []; active_history = []; switches = 0; ttl_drops = 0; fallbacks = 0
    for t in range(200):
        topo.drift(scale=0.01)
        best_route = None; best_time = 1e12; measurements = []
        for rid, path in candidates:
            tok = make_token(rid, path, t0_ms=t*policy.probe_period_ms, ttl_ms=policy.ttl_ms, key="kn")
            tot = route_total_time_ms(topo, path, prog_delay, rng)
            if tot > policy.ttl_ms:
                measurements.append({"t": t, "route_id": rid, "total_ms": None, "expired": True}); ttl_drops += 1; continue
            measurements.append({"t": t, "route_id": rid, "total_ms": tot, "expired": False})
            if tot < best_time: best_time = tot; best_route = rid

        if best_route is None:
            fallbacks += 1; active_history.append(decider.active_route_id if decider.active_route_id is not None else -1)
        else:
            switched = decider.consider(best_route, best_time)
            if switched and t > 0: switches += 1
            active_history.append(decider.active_route_id)

        for m in measurements:
            m["active_route"] = active_history[-1]; rows.append(m)

    df = pd.DataFrame(rows)
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "routing_times.csv"), index=False)
    metrics = {"switches": int(switches), "ttl_drops": int(ttl_drops), "fallbacks": int(fallbacks),
               "active_final": int(active_history[-1] if active_history else -1),
               "unique_active_routes": int(len(set([r for r in active_history if r is not None]))),
               "mean_best_time_ms": float(df["total_ms"].dropna().groupby(df["t"]).min().mean())}
    with open(os.path.join(outdir, "routing_metrics.json"), "w") as f: json.dump(metrics, f, indent=2)

    # Plot active route vs time
    fig = plt.figure(figsize=(8,3.5))
    y = [r if r is not None else -1 for r in active_history]
    plt.step(range(len(y)), y, where="post")
    plt.yticks([-1,0,1,2], ["none","r0","r1","r2"])
    plt.xlabel("Probe round"); plt.ylabel("Active route")
    plt.title("Active route over time (Φ_net with programmed delays)")
    plot_path = os.path.join(outdir, "active_route.png"); fig.tight_layout(); fig.savefig(plot_path, dpi=120)
    return df, metrics, plot_path

if __name__ == "__main__":
    simulate_routing()
