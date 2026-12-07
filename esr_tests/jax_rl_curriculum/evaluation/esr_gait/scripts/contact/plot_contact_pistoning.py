"""
Thin CLI for contact-time and socket/pistoning plots (+ CSV export for pgfplots).
Run like this:
    python -m esr_gait.scripts.contact.plot_contact_pistoning --path plots/ESR/linear/2026-11-16/22-29-13_despiked_lp10/raw_joint_data.csv

Writes into <out_dir>/plot_data:
    contact_times_per_step.csv, contact_times_summary.csv, contact_gait_diagram.csv
    socket_joint_mean_std.csv   mean / SD over the gait cycle
    socket_joint_cycles.csv     single gait cycles (grey lines)
    socket_joint_limits.csv     joint range limits (red dashed lines)
    socket_joint_events.csv     mean toe-off (dotted line)
    socket_joint_stats.csv      statistics per signal
"""

import argparse
import os
import re
import pandas as pd
import json

from esr_gait.analysis.contact_pistoning import (
    plot_contact_times, plot_socket_joint, compute_contact_times)
from esr_gait.analysis.config import BODY_MASS_KG, resolve_socket_signals


def _clean(name):
    """Column name that is safe for pgfplots (letters, digits, underscore)."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_")

def _load_socket_ranges(out_dir):
    """Joint ranges of the socket joints from run_meta.json (written by eval_esr).

    'socket_ranges' = limits of the MuJoCo model, i.e. what the simulation actually enforced
    (they come from the config). 'socket_joint_ranges_config' (optional copy of the config entry)
    only adds joints missing there and warns if it differs from the model.
    A despiked folder has no run_meta.json (unless despike_run copied it) -> the original run
    folder (same name without '_despiked...') is searched as well.
    Returns ({joint name: (lower, upper, limited)} in m / rad, path of the file or None).
    """
    norm = lambda s: re.sub(r"[^0-9a-z]", "", str(s).lower())
    for d in (out_dir, re.sub(r"_despiked.*$", "", out_dir.rstrip(os.sep))):
        p = os.path.join(d, "run_meta.json")
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            meta = json.load(f)
        ranges = {k: (v[0], v[1], bool(v[2])) for k, v in (meta.get("socket_ranges") or {}).items()}
        for name, rng in (meta.get("socket_joint_ranges_config") or {}).items():
            key = next((k for k in ranges if norm(k).startswith(norm(name)) or norm(name).startswith(norm(k))), None)
            if key is None:
                ranges[name] = (float(rng[0]), float(rng[1]), True)
            elif abs(ranges[key][0] - rng[0]) > 1e-9 or abs(ranges[key][1] - rng[1]) > 1e-9:
                print(f"WARNING: config range of {name} {list(rng)} differs from the model range "
                      f"{list(ranges[key][:2])} -> the model range (what the simulation used) is plotted")
        return ranges, p
    return {}, None


def main():
    parser = argparse.ArgumentParser(description="Contact time and socket joint plots")
    parser.add_argument("--path", required=True, help="Path to raw_joint_data.csv")
    parser.add_argument("--out_dir", default=None,
                        help="Output folder for figures/CSV (default: folder of the CSV)")
    parser.add_argument("--body_mass", type=float, default=BODY_MASS_KG)
    parser.add_argument("--dt", type=float, default=None,
                        help="Time step in s, only needed if the CSV has no sim_time column")
    parser.add_argument("--prosthesis_side", default="right", choices=["left", "right"])
    parser.add_argument("--show", action="store_true",
                        help="Show the plots instead of saving them (needs a display / X11)")
    args = parser.parse_args()

    df = pd.read_csv(args.path)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.path))
    os.makedirs(out_dir, exist_ok=True)
    # own folder: aggregate_curves reads every CSV in plot_data/ and expects curve files with 'sim_mean'
    data_dir = os.path.join(out_dir, "contact_socket_data")
    os.makedirs(data_dir, exist_ok=True)
    # data_dir = os.path.join(out_dir, "plot_data")
    # os.makedirs(data_dir, exist_ok=True)

    def _p(name):
        return None if args.show else os.path.join(out_dir, name)

    socket_ranges, meta_path = _load_socket_ranges(out_dir)
    print(f"Socket joint limits: {meta_path}" if meta_path else
          "Socket joint limits: run_meta.json not found -> defaults from config.py (SOCKET_SIGNALS)")
    
    # --- plots ---
    times_df = plot_contact_times(df, body_mass_kg=args.body_mass, dt=args.dt,
                                  prosthesis_side=args.prosthesis_side,
                                  save_path=_p("contact_times.png"))
    # socket_df = plot_socket_joint(df, body_mass_kg=args.body_mass,
    #                               prosthesis_side=args.prosthesis_side,
    #                               save_path=_p("socket_joint.png"),
    #                               export_dir=data_dir)      # cycles / limits / events / stats

    socket_df = plot_socket_joint(df, body_mass_kg=args.body_mass,
                                prosthesis_side=args.prosthesis_side,
                                save_path=_p("socket_joint.png"),
                                export_dir=data_dir,
                                signals=resolve_socket_signals(socket_ranges))

    # --- CSV export for pgfplots ---
    # 1) contact time per step (box plot / scatter)
    times_df.to_csv(os.path.join(data_dir, "contact_times_per_step.csv"),
                    index=False, float_format="%.6g")

    # 2) mean / SD per side
    summary = (times_df.groupby("side")["contact_time"]
               .agg(mean="mean", std="std", n="count").reset_index())
    summary.to_csv(os.path.join(data_dir, "contact_times_summary.csv"),
                   index=False, float_format="%.6g")

    # 3) gait diagram: start / duration of every stance phase per side
    _, _, diagram = compute_contact_times(df, args.body_mass, args.dt, args.prosthesis_side)
    rows = [{"side": side, "start": s, "duration": d}
            for side, intervals in diagram.items() for s, d in intervals]
    pd.DataFrame(rows).to_csv(os.path.join(data_dir, "contact_gait_diagram.csv"),
                              index=False, float_format="%.6g")

    # 4) socket joint mean / SD over the gait cycle
    socket_df = socket_df.rename(columns=_clean)
    socket_df.to_csv(os.path.join(data_dir, "socket_joint_mean_std.csv"),
                     index=False, float_format="%.6g")

    print(f"\nPlot data written to: {data_dir}")


if __name__ == "__main__":
    main()