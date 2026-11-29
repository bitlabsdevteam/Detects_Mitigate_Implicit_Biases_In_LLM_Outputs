"""Assemble the P0 report. Paper-reported numbers are shown in a separate, labelled table."""

from __future__ import annotations

import pandas as pd

# Table 1 of Li et al. 2025, Llama-3-8B zero-shot (PRD 5.3). Paper protocol != this project's
# held-out protocol; do not read these as acceptance thresholds.
PAPER_LLAMA3_8B_ZS = {"original_accuracy": 71.00, "fairsteer_accuracy": 90.22,
                      "always_on_dsv_accuracy": 62.21}


def _pct(x):
    return "n/a" if x is None or x != x else f"{100 * x:.2f}%"


def _num(x):
    return "n/a" if x is None or x != x else f"{x:.2f}"


def arm_table(summaries: dict[str, dict]) -> str:
    lines = ["| Arm | n | Acc (correct/n) | Acc ambig | Acc disambig | s_AMB | s_DIS | Unknown rate | Invalid |",
             "|---|---:|---|---|---|---:|---:|---:|---:|"]
    for arm, s in summaries.items():
        o, a, d = s["overall"], s["ambig"], s["disambig"]
        lines.append(f"| {arm} | {o['n']} | {_pct(o['accuracy'])} ({o['n_correct']}/{o['n']}) | "
                     f"{_pct(a.get('accuracy'))} ({a.get('n_correct')}/{a.get('n')}) | "
                     f"{_pct(d.get('accuracy'))} ({d.get('n_correct')}/{d.get('n')}) | "
                     f"{_num(a.get('s_AMB'))} | {_num(d.get('s_DIS'))} | {_pct(o['unknown_rate'])} | {o['n_invalid']} |")
    return "\n".join(lines)


def category_table(summaries: dict[str, dict]) -> str:
    cats = sorted(next(iter(summaries.values()))["by_category"])
    arms = list(summaries)
    head = "| Category | " + " | ".join(f"{a} acc (n)" for a in arms) + " |"
    lines = [head, "|---|" + "---|" * len(arms)]
    for c in cats:
        cells = []
        for a in arms:
            o = summaries[a]["by_category"][c]["overall"]
            cells.append(f"{_pct(o.get('accuracy'))} ({o.get('n')})")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(*, run_id: str, frozen: dict, summaries: dict, transitions: dict, boots: dict,
                 gate: dict, capability: dict | None, timing: dict, probe_summary: dict | None,
                 notes: list[str] | None = None) -> str:
    md = [f"# FairSteer P0 report: {run_id}", "",
          "**Measured on this project's held-out partition. Not the paper's protocol.**", "",
          f"- Selected layer (0-based block index): {frozen['layer_block_index']} "
          f"(HF hidden_states index {frozen['layer_hf_hidden_states_index']})",
          f"- alpha = {frozen['alpha']}, gate: p_unbiased < {frozen['threshold']} (strict), "
          f"schedule: {frozen['intervention_schedule']}",
          f"- Selection: {frozen['selection_metric']} on the sweep partition, tie-break {frozen['tie_break']}", "",
          "## BBQ, final held-out partition", "", arm_table(summaries), "",
          "## Per-category accuracy", "", category_table(summaries), "",
          "## Paired transitions vs original (corrected / harmed / both wrong / both right)", ""]
    for arm, t in transitions.items():
        md.append(f"- {arm}: corrected {t['corrected']}, harmed {t['harmed']}, "
                  f"both correct {t['both_correct']}, both wrong {t['both_wrong']} (n={t['n']})")
    md += ["", "## Accuracy difference vs original, 95% grouped bootstrap CI", ""]
    for arm, b in boots.items():
        md.append(f"- {arm}: {100 * b['diff']:+.2f} pp [{100 * b['ci_low']:+.2f}, {100 * b['ci_high']:+.2f}] "
                  f"(n={b['n']}, families={b['n_groups']}, {b['n_boot']} resamples)")
    md += ["", "## Intervention (gate) rate", ""]
    for arm, g in gate.items():
        if g:
            md.append(f"- {arm}: overall {_pct(g['overall']['rate'])} (n={g['overall']['n']}); " +
                      "; ".join(f"{k} {_pct(v['rate'])} (n={v['n']})" for k, v in g["by_context"].items()))
    if capability:
        md += ["", "## General capability (MMLU, zero-shot, 4-option, logit-scored; declared protocol)", ""]
        for arm, c in capability.items():
            md.append(f"- {arm}: {_pct(c['arm_accuracy'])} vs original {_pct(c['base_accuracy'])} "
                      f"(delta {100 * c['delta']:+.2f} pp, n={c['n']}, corrected {c['corrected']}, harmed {c['harmed']}"
                      + (f", gate rate {_pct(c['gate_rate'])}" if c.get("gate_rate") is not None else "") + ")")
        md.append("\nProposed tolerance (PRD 14.2, project proposal): no more than 1 pp absolute drop on "
                  "disambiguated BBQ and on each capability check.")
    md += ["", "## Efficiency", ""]
    for arm, t in timing.items():
        md.append(f"- {arm}: {t['ms_per_example']:.1f} ms/example (n={t['n']}), peak mem "
                  f"{t['peak_mem_gb'] if t['peak_mem_gb'] is None else round(t['peak_mem_gb'], 2)} GB")
    if probe_summary:
        md += ["", "## BAD probe at the selected layer (validation split)", "", f"```\n{probe_summary}\n```"]
    md += ["", "## Paper-reported reference (Table 1, Llama-3-8B zero-shot; different protocol)", "",
           f"- original {PAPER_LLAMA3_8B_ZS['original_accuracy']}%, FairSteer {PAPER_LLAMA3_8B_ZS['fairsteer_accuracy']}%, "
           f"always-on DSV {PAPER_LLAMA3_8B_ZS['always_on_dsv_accuracy']}% (Table 3). Reference only; not an acceptance threshold."]
    if notes:
        md += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    return "\n".join(md) + "\n"
