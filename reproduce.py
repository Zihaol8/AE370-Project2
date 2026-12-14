"""Run all verification and gust studies, then regenerate the report assets."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

from gust_study import CELLS, DT, DURATIONS, TAPERS, design_sweep, resolution_study
from gust_study import sensitivity_sweep, simulate
from verification import run_verification
from wing import Wing, gust_shape


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
COLORS = ("#007b85", "#a35119", "#334d78")


def save_data(name, rows, columns):
    np.savetxt(DATA / f"{name}.csv", np.asarray(rows), delimiter=",",
               header=",".join(columns), comments="", fmt="%.12g")


def save_figure(name, fig):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def order(error):
    return np.r_[np.nan, np.log2(error[:-1] / error[1:])]


def convergence_figure(space, time):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.52), layout="constrained")
    for col, label, color, marker in zip(
        (2, 3, 4), ("Twist", "Angular velocity", "Root torque"), COLORS, ("o", "s", "^")
    ):
        axes[0].loglog(space[:, 1], space[:, col], color=color, marker=marker, label=label)
    h = space[:, 1]
    axes[0].loglog(h, 1.7 * space[0, 2] * (h / h[0])**2, "--",
                   color="#525b65", label=r"$O(\Delta x^2)$")
    dt_ms = time[:, 0] * 1000
    axes[1].loglog(dt_ms, time[:, 1], color=COLORS[0], marker="o", label="Modal state")
    axes[1].loglog(dt_ms, 1.9 * time[0, 1] * (dt_ms / dt_ms[0])**2, "--",
                   color="#525b65", label=r"$O(\Delta t^2)$")
    for ax, title, label in zip(axes, ("(a) Space", "(b) Time"),
                                (r"Grid spacing $\Delta x$ (m)", r"Time step $\Delta t$ (ms)")):
        ax.set(title=title, xlabel=label, ylabel="Relative error")
        ax.grid(True, which="major")
        ax.legend(loc="best", ncol=1 if ax is axes[1] else 2)
    save_figure("convergence", fig)


def peak_map(twist, torque):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.65), layout="constrained")
    for ax, values, title, units in zip(
        axes, (twist, torque), ("(a) Peak tip twist", "(b) Peak root torque"), ("deg", "N m")
    ):
        field = ax.pcolormesh(1000 * DURATIONS, TAPERS, values,
                              shading="nearest", cmap="cividis", rasterized=True)
        ridge = 1000 * DURATIONS[np.argmax(values, axis=1)]
        path = ax.plot(ridge, TAPERS, color="white", lw=1.2)[0]
        path.set_path_effects([path_effects.withStroke(linewidth=2.4, foreground="#29323c")])
        ax.set(xscale="log", xlabel=r"Gust duration $T_g$ (ms)",
               ylabel=r"Rigidity ratio $r=C(L)/C(0)$", title=title,
               xlim=(30, 800), ylim=(0.2, 1.0), yticks=[.2, .4, .6, .8, 1.0])
        ax.set_xticks([30, 60, 100, 200, 400, 800], labels=["30", "60", "100", "200", "400", "800"])
        bar = fig.colorbar(field, ax=ax, pad=0.015)
        bar.set_label(units)
    save_figure("peak_map", fig)


def trends_figure(twist, torque, sweeps):
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.38), layout="constrained")
    axes[0].plot(TAPERS, 100 * twist.max(axis=1) / twist[-1].max(), color=COLORS[0],
                 marker="o", ms=3, label="Tip twist")
    axes[0].plot(TAPERS, 100 * torque.max(axis=1) / torque[-1].max(), color=COLORS[1],
                 marker="s", ms=3, label="Root torque")
    axes[0].set(xlabel="Rigidity ratio $r$", ylabel="Worst peak (% of uniform)",
                title="(a) Load envelope", xticks=[.2, .4, .6, .8, 1])
    axes[0].legend(loc="lower right")
    for index, color in zip((0, len(TAPERS) // 2, -1), COLORS):
        result = sweeps[index]
        ratio = DURATIONS / result.period
        axes[1].plot(ratio, result.peak_tip / result.static_tip,
                     color=color, label=f"$r={TAPERS[index]:.1f}$")
        axes[2].plot(ratio, result.peak_root / result.static_root, color=color)
    for ax, title in zip(axes[1:], ("(b) Tip twist", "(c) Root torque")):
        ax.axhline(1, color="#697782", ls="--", lw=0.8)
        ax.set(xscale="log", xlabel=r"$T_g/T_1$", ylabel="Peak / static",
               title=title, xlim=(.28, 8.7), ylim=(.45, 1.86),
               xticks=[.4, .7, 1, 2, 4, 7])
        ax.xaxis.set_major_formatter(ScalarFormatter())
    axes[1].legend(loc="upper right")
    for ax in axes:
        ax.grid(True)
    save_figure("taper_trends", fig)


def ringdown_figure(duration, burst):
    times = 1000 * burst.times
    fig, ax = plt.subplots(figsize=(7.3, 2.05), layout="constrained")
    ax.axvspan(0, 1000 * duration, color="#d8e8ef", label="Gust active")
    ax.plot(times, gust_shape(burst.times, [duration])[:, 0],
            color="#546069", lw=1.0, ls="--", label="Gust envelope")
    ax.plot(times, burst.tip[:, 0] / burst.peak_tip[0], color=COLORS[0], label="Tip twist")
    ax.plot(times, burst.root[:, 0] / burst.peak_root[0], color=COLORS[1], label="Root torque")
    for when, series, denom, color in (
        (burst.when_tip[0], burst.tip, burst.peak_tip[0], COLORS[0]),
        (burst.when_root[0], burst.root, burst.peak_root[0], COLORS[1]),
    ):
        index = int(round(when / DT))
        ax.plot(1000 * when, series[index, 0] / denom, "o", color=color, ms=4)
    ax.set(xlim=(0, 210), ylim=(-1.08, 1.42), xlabel="Time after gust entry (ms)",
           ylabel="Signal / peak magnitude")
    ax.legend(loc="upper right", ncol=4)
    ax.grid(True, axis="y")
    save_figure("ringdown", fig)


def scientific(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def write_latex(wing, space, time, contamination, static, resolution,
                sweeps, twist, torque, sensitivity, best_index, burst):
    lines = ["% Generated by code/reproduce.py."]

    def write(name, value):
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")

    def table(name, rows):
        lines.append(rf"\newcommand{{\{name}}}{{%")
        for row in rows:
            lines.append(" & ".join(str(cell) for cell in row) + r" \\")
        lines.append("}")

    dx_order = order(space[:, 2])
    dt_order = order(time[:, 1])
    table("SpaceRows", [
        (int(n), f"{h:.4f}", scientific(e_theta), scientific(e_v), scientific(e_q),
         "--" if np.isnan(p) else f"{p:.2f}")
        for (n, h, e_theta, e_v, e_q), p in zip(space, dx_order)
    ])
    table("TimeRows", [
        (f"{1000*dt:.2f}", scientific(error), "--" if np.isnan(p) else f"{p:.2f}")
        for (dt, error, _), p in zip(time, dt_order)
    ])
    write("SpaceOrder", f"{np.polyfit(np.log(space[:, 1]), np.log(space[:, 2]), 1)[0]:.2f}")
    write("VelocityOrder", f"{np.polyfit(np.log(space[:, 1]), np.log(space[:, 3]), 1)[0]:.2f}")
    write("TorqueOrder", f"{np.polyfit(np.log(space[:, 1]), np.log(space[:, 4]), 1)[0]:.2f}")
    write("TimeOrder", f"{np.polyfit(np.log(time[:, 0]), np.log(time[:, 1]), 1)[0]:.2f}")
    write("HalvedChange", f"{100*contamination:.3f}")
    write("EnergyDrift", scientific(time[:, 2].max()))
    write("StaticTorque", f"{static[0]:.4f}")
    write("StaticTip", f"{np.degrees(static[2]):.5f}")
    write("StaticTorqueError", f"{100*abs(static[1]/static[0]-1):.4f}")
    write("StaticTipError", f"{100*abs(static[3]/static[2]-1):.4f}")

    config = ((30, DT), (60, DT), (CELLS, 0.002), (CELLS, 0.001),
              (CELLS, DT), (240, DT), (CELLS, 0.00025))
    refinement = []
    for n, dt in config:
        rows = resolution[(resolution[:, 2] == n) & (resolution[:, 3] == dt)]
        errors = 100 * rows[:, 4:].max(axis=0)
        if n == CELLS and dt == DT:
            for key, value in zip(("ProductionTipError", "ProductionRootError"), errors):
                write(key, f"{value:.3f}")
        refinement.append((n, f"{1000*dt:.2f}", *[f"{e:.3f}" for e in errors]))
    table("ResolutionRows", refinement)

    j_theta = twist.argmax(axis=1)
    j_root = torque.argmax(axis=1)
    best = sweeps[best_index]
    uniform = sweeps[-1]
    idx = best_index
    table("DesignRows", [
        (f"{TAPERS[i]:.2f}", f"{1000*sweeps[i].period:.1f}",
         f"{twist[i, j_theta[i]]:.3f}", f"{1000*DURATIONS[j_theta[i]]:.1f}",
         f"{torque[i, j_root[i]]:.2f}", f"{1000*DURATIONS[j_root[i]]:.1f}")
        for i in range(0, len(sweeps), 4)
    ])
    write("GridCells", CELLS)
    write("GridSpacing", f"{wing.length/CELLS:.3f}")
    write("TimeStep", f"{1000*DT:.2f}")
    write("CaseCount", len(sweeps)*len(DURATIONS))
    write("DurationCount", len(DURATIONS))
    write("BestTaper", f"{TAPERS[best_index]:.2f}")
    write("BestTip", f"{twist[idx, j_theta[idx]]:.3f}")
    write("BestRoot", f"{torque[idx, j_root[idx]]:.2f}")
    write("UniformTip", f"{twist[-1, j_theta[-1]]:.3f}")
    write("UniformRoot", f"{torque[-1, j_root[-1]]:.2f}")
    write("TipReduction", f"{100*(1-twist[idx].max()/twist[-1].max()):.1f}")
    write("RootReduction", f"{100*(1-torque[idx].max()/torque[-1].max()):.1f}")
    write("BestTipDuration", f"{1000*DURATIONS[j_theta[idx]]:.1f}")
    write("BestRootDuration", f"{1000*DURATIONS[j_root[idx]]:.1f}")
    write("BestTipDAF", f"{best.peak_tip.max()/best.static_tip:.2f}")
    write("BestRootDAF", f"{best.peak_root.max()/best.static_root:.2f}")
    write("BestStaticTip", f"{np.degrees(best.static_tip):.3f}")
    write("UniformStaticTip", f"{np.degrees(uniform.static_tip):.3f}")
    write("BestStaticRoot", f"{best.static_root:.2f}")
    write("UniformStaticRoot", f"{uniform.static_root:.2f}")
    write("BestPeriod", f"{1000*best.period:.1f}")
    write("UniformPeriod", f"{1000*uniform.period:.1f}")
    write("ShortBestRoot", f"{best.peak_root[0]:.2f}")
    write("ShortUniformRoot", f"{uniform.peak_root[0]:.2f}")
    write("ShortTipRatio", f"{best.peak_tip[0]/best.static_tip:.2f}")
    write("ShortRootRatio", f"{best.peak_root[0]/best.static_root:.2f}")
    write("LongTipRatio", f"{best.peak_tip[-1]/best.static_tip:.2f}")
    write("LongRootRatio", f"{best.peak_root[-1]/best.static_root:.2f}")
    write("TipAtRootMiss", f"{100*(1-best.peak_tip[j_root[idx]]/best.peak_tip.max()):.1f}")
    write("RootAtTipMiss", f"{100*(1-best.peak_root[j_theta[idx]]/best.peak_root.max()):.1f}")
    tip_ratio = np.array([DURATIONS[j] / s.period for j, s in zip(j_theta, sweeps)])
    root_ratio = np.array([DURATIONS[j] / s.period for j, s in zip(j_root, sweeps)])
    for key, values in (("Theta", tip_ratio), ("Root", root_ratio)):
        write(f"{key}RatioMin", f"{values.min():.2f}")
        write(f"{key}RatioMax", f"{values.max():.2f}")
    write("TailUpper", f"{100*max(item.tail_fraction for item in sweeps):.1f}")
    write("BurstTipTime", f"{1000*burst.when_tip[0]:.1f}")
    write("BurstRootTime", f"{1000*burst.when_root[0]:.1f}")
    write("BurstTipProjection", f"{100*best.peak_first_tip[0]/best.peak_tip[0]:.1f}")
    write("BurstRootProjection", f"{100*best.peak_first_root[0]/best.peak_root[0]:.1f}")
    write("CriticalTipProjection", f"{100*best.peak_first_tip[j_theta[idx]]/best.peak_tip[j_theta[idx]]:.1f}")
    write("CriticalRootProjection", f"{100*best.peak_first_root[j_root[idx]]/best.peak_root[j_root[idx]]:.1f}")

    table("SensitivityRows", [
        (f"{damping:.1f}", "On" if feedback else "Off",
         *[f"{v:.3f}" if j % 2 == 0 else f"{v:.2f}"
           for j, v in enumerate((tip_a, root_a, tip_b, root_b))])
        for (damping, feedback, _, tip_a, root_a, *_), (_, _, _, tip_b, root_b, *__)
        in zip(sensitivity[0::2], sensitivity[1::2])
    ])
    (ROOT / "generated.tex").write_text("\n".join(lines) + "\n")


def main():
    for folder in (DATA, FIGURES):
        folder.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
        "axes.labelsize": 8.5, "legend.fontsize": 7.3,
        "legend.frameon": False, "lines.linewidth": 1.45, "lines.markersize": 3.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#d6dce0", "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
    })
    wing = Wing()
    print("Running independent verification", flush=True)
    space, time, contamination, static = run_verification(wing)
    save_data("space_convergence", space, ("N", "dx_m", "twist_error", "velocity_error", "torque_error"))
    save_data("time_convergence", time, ("dt_s", "state_error", "max_energy_drift"))
    save_data("static_check", [static], ("root_exact_Nm", "root_computed_Nm", "tip_exact_rad", "tip_computed_rad"))
    convergence_figure(space, time)

    print("Checking production resolution", flush=True)
    resolution = resolution_study(wing)
    save_data("peak_resolution", resolution,
              ("r", "gust_duration_s", "N", "dt_s", "twist_relative_error", "torque_relative_error"))

    print("Sweeping gust duration and wing rigidity", flush=True)
    sweeps = design_sweep(wing)
    twist = np.array([np.degrees(s.peak_tip) for s in sweeps])
    torque = np.array([s.peak_root for s in sweeps])
    best_index = int(np.argmin(twist.max(axis=1)))
    np.testing.assert_array_less([s.tail_fraction for s in sweeps], 1.0)
    rows = [
        (taper, duration, theta, root, t_theta, t_root, s.period, np.degrees(s.static_tip),
         s.static_root, theta / np.degrees(s.static_tip), root / s.static_root,
         np.degrees(theta1), root1, s.tail_fraction)
        for taper, s, twist_row, torque_row in zip(TAPERS, sweeps, twist, torque)
        for duration, theta, root, t_theta, t_root, theta1, root1 in zip(
            DURATIONS, twist_row, torque_row, s.when_tip, s.when_root, s.peak_first_tip, s.peak_first_root)
    ]
    save_data("gust_peaks", rows, ("r", "gust_duration_s", "peak_tip_deg", "peak_root_Nm", "t_tip_s",
                                 "t_root_s", "first_period_s", "static_tip_deg", "static_root_Nm",
                                 "tip_amplification", "root_amplification", "first_mode_peak_tip_deg",
                                 "first_mode_peak_root_Nm", "max_terminal_bound_fraction"))
    peak_map(twist, torque)
    trends_figure(twist, torque, sweeps)

    print("Checking damping and aerodynamic feedback sensitivity", flush=True)
    selected_tapers = [TAPERS[best_index], TAPERS[-1]]
    sensitivity = sensitivity_sweep(wing, selected_tapers)
    save_data("sensitivity", sensitivity, ("gamma_per_s", "aero_feedback", "r", "peak_tip_deg",
                                         "peak_root_Nm", "critical_tip_duration_s",
                                         "critical_root_duration_s", "max_terminal_bound_fraction"))
    duration = DURATIONS[0]
    short = simulate(wing, selected_tapers[0], [duration], CELLS, DT, keep_history=True)
    save_data("short_gust_history", np.c_[short.times, gust_shape(short.times, [duration]),
              np.degrees(short.tip), short.root], ("time_s", "gust_envelope", "tip_deg", "root_Nm"))
    ringdown_figure(duration, short)

    write_latex(wing, space, time, contamination, static, resolution, sweeps,
                twist, torque, sensitivity, best_index, short)
    print(f"Generated {len(rows)} gust cases, figures, tables, and CSV files.", flush=True)


if __name__ == "__main__":
    main()
