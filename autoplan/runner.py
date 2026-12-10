"""Run an approved, checked plan with APPFL on synthetic hospitals.

Synthetic data is built from the description's columns, so any tabular case in
cases/ can be run. Sites differ on purpose: one is small, one has missing
values, one has a rare outcome and repeated rows, one has an entry error in a
numeric feature. All clients run in one process; nothing leaves this computer.

Approved AIDRIN metrics run at each client through APPFL's CADRE module hook
(aidrin_module.py), and their aggregates join APPFL's report.
"""

import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .aidrin_bridge import aidrin_version, module_configs
from .checker import appfl_dr_metrics
from .description import label_kind

# name, records, missing share, positive rate, inject entry errors, repeated rows
SITES = (
    ("hospital_a", 400, 0.00, 0.30, False, 0.00),
    ("hospital_b", 250, 0.15, 0.25, False, 0.00),
    ("hospital_c", 120, 0.02, 0.03, False, 0.05),
    ("hospital_d", 60, 0.00, 0.35, True, 0.00),
)


def synthetic_site(description, count, missing, positive_rate, entry_errors, seed,
                   repeated=0.0):
    """Return (inputs, labels) for one site as numpy arrays."""
    rng = np.random.default_rng(seed)
    features = [c for c in description["columns"] if c["role"] in ("feature", "subgroup")]
    columns = []
    for column in features:
        kind = column["type"]
        if kind == "numeric":
            values = rng.normal(50, 12, count)
            if entry_errors:
                values[rng.choice(count, max(1, count // 20), replace=False)] *= 100
        elif kind == "binary":
            values = (rng.random(count) < 0.3).astype(float)
        elif kind == "categorical":
            values = rng.integers(0, 4, count).astype(float)
        else:
            continue  # ids, text and dates are not model inputs here
        columns.append(values)
    inputs = np.column_stack(columns)
    if missing:
        inputs[rng.random(inputs.shape) < missing] = np.nan

    task = description["task"]
    if task == "binary_classification":
        labels = (rng.random(count) < positive_rate).astype(int)
    elif task == "multiclass_classification":
        rest = (1 - positive_rate) / 2
        labels = rng.choice(3, count, p=[positive_rate, rest, rest])
    elif task == "time_to_event":
        events = (rng.random(count) < positive_rate).astype(float)
        risk = rng.random(count)
        labels = np.column_stack([events, risk])  # APPFL expects (event, risk) pairs
    else:  # regression and unsupervised: APPFL still wants a label tensor
        labels = rng.normal(5, 2, count)
    if repeated:  # copy some records over others, as a double data export would
        n = max(1, int(count * repeated))
        source, target = rng.choice(count, n, replace=False), rng.choice(count, n, replace=False)
        inputs[target], labels[target] = inputs[source], labels[source]
    return inputs, labels


def default_sites(description, seed=7):
    """The four demo hospitals as [(name, inputs, labels)]."""
    return [(name, *synthetic_site(description, count, missing, rate, errors, seed + offset, repeated))
            for offset, (name, count, missing, rate, errors, repeated) in enumerate(SITES)]


def site_dataset(description, inputs, labels):
    """A torch Dataset shaped the way APPFL's readiness code expects."""
    import torch

    long_labels = label_kind(description) == "class_labels"

    class SiteData(torch.utils.data.Dataset):
        def __init__(self):
            self.data_input = torch.tensor(inputs, dtype=torch.float32)
            self.data_label = torch.tensor(labels, dtype=torch.long if long_labels else torch.float32)

        def __len__(self):
            return len(self.data_label)

        def __getitem__(self, index):
            return self.data_input[index], self.data_label[index]

    return SiteData()


def _close(agents):
    for agent in agents:
        for handler in list(agent.logger.logger.handlers):
            handler.close()
            agent.logger.logger.removeHandler(handler)


def run_profile_round(description, output_dir, sites, module_configs):
    """Round 1: each client runs the profile module and returns {site: profile}."""
    from appfl.agent import ClientAgent, ServerAgent
    from omegaconf import OmegaConf

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    server = ServerAgent(OmegaConf.create({
        "client_configs": {"data_readiness_configs": {
            "generate_dr_report": True,
            "output_dirname": str(output_dir),
            "dr_metrics": {"cadremodule_configs": module_configs},
        }},
        "server_configs": {"num_clients": len(sites), "logging_output_dirname": str(output_dir)},
    }))
    clients, profiles = [], {}
    try:
        for name, inputs, labels in sites:
            client = ClientAgent(OmegaConf.create({
                "client_id": name, "train_configs": {"logging_output_dirname": str(output_dir)}}))
            clients.append(client)
            client.train_dataset = site_dataset(description, inputs, labels)
            config = server.get_client_configs()
            client.load_config(config)
            profiles[name] = _clean(client.generate_readiness_report(config)["specified_metrics"]["profile"])
        return profiles
    finally:
        _close([*clients, server])


def _clean(value):
    """Make APPFL results JSON-safe (inf, nan and numpy types)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _run_aidrin(client, client_config, description, checks, failures):
    """Run approved AIDRIN metrics at one client through APPFL's CADRE module hook."""
    from omegaconf import OmegaConf

    config = OmegaConf.create(OmegaConf.to_container(client_config))
    config.data_readiness_configs.dr_metrics = OmegaConf.create(
        {"cadremodule_configs": module_configs(description, checks)})
    try:
        part = client.generate_readiness_report(config)
        results = _clean(part["specified_metrics"]["aidrin"])
    except Exception as error:
        failures["aidrin"] = f"{type(error).__name__}: {error}"[:200]
        return {}
    for check, summary in results.items():
        if isinstance(summary, dict) and "error" in summary:
            failures[f"aidrin:{check}"] = summary["error"]
    return results


def _report_columns(results):
    """Short AIDRIN columns for APPFL's HTML table."""
    columns = {}
    for check, summary in results.items():
        if check == "flags" or not isinstance(summary, dict) or "error" in summary:
            continue
        shown = {k: v for k, v in summary.items() if not isinstance(v, (dict, list))}
        if shown:
            columns[f"aidrin_{check}"] = ", ".join(f"{k} {v}" for k, v in shown.items())
    columns["aidrin_flags"] = "; ".join(results.get("flags", [])) or "none"
    return columns


def run_plan(description, checked, output_dir, seed=7, sites=None):
    if description["modality"] != "tabular":
        raise ValueError("the synthetic runner only builds tabular data")
    import torch
    from appfl.agent import ClientAgent, ServerAgent
    from omegaconf import OmegaConf

    if sites is None:
        sites = default_sites(description, seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = appfl_dr_metrics(checked["checks"])
    server = ServerAgent(OmegaConf.create({
        "client_configs": {"data_readiness_configs": {
            "generate_dr_report": True,
            "output_dirname": str(output_dir),
            "output_filename": "readiness_report",
            "dr_metrics": metrics,
        }},
        "server_configs": {"num_clients": len(sites),
                           "logging_output_dirname": str(output_dir)},
    }))
    reports, clients, failures = {}, [], {}
    try:
        aidrin_checks = checked.get("aidrin_checks", [])
        aidrin_results = {}
        for name, inputs, labels in sites:
            client = ClientAgent(OmegaConf.create({
                "client_id": name,
                "train_configs": {"logging_output_dirname": str(output_dir)},
            }))
            clients.append(client)
            client.train_dataset = site_dataset(description, inputs, labels)
            client_config = server.get_client_configs()
            client.load_config(client_config)
            # APPFL computes every metric in one call, so one crashing check
            # loses the whole site's report. Run them one at a time instead.
            report = {"plots": {}, "to_combine": {}}
            for check in checked["checks"]:
                single = OmegaConf.create(OmegaConf.to_container(client_config))
                single.data_readiness_configs.dr_metrics = OmegaConf.create(
                    appfl_dr_metrics([check]))
                try:
                    part = client.generate_readiness_report(single)
                except Exception as error:
                    failures.setdefault(name, {})[check] = f"{type(error).__name__}: {error}"[:200]
                    continue
                for key, value in part.items():
                    if key in ("plots", "to_combine"):
                        report[key].update(value)
                    else:
                        report[key] = value
            if aidrin_checks:
                aidrin_results[name] = _run_aidrin(client, client_config, description,
                                                   aidrin_checks, failures.setdefault(name, {}))
                for key, value in _report_columns(aidrin_results[name]).items():
                    report[key] = value
            if not failures.get(name):
                failures.pop(name, None)
            for key, value in report.items():
                reports.setdefault(key, {})[name] = value
        ran = [s for s, *_ in sites]
        for key, by_site in reports.items():  # APPFL's table needs every site in every column
            if key not in ("plots", "to_combine"):
                for site in ran:
                    by_site.setdefault(site, "failed")
        if reports:
            server.data_readiness_report(reports)
        result = {
            "mode": "serial_synthetic",
            "appfl_version": version("appfl"),
            "python_version": platform.python_version(),
            "dataset": description["name"],
            "approved_checks": checked["checks"],
            "client_results": {
                site: {key: _clean(reports[key][site]) for key in checked["checks"]
                       if key in reports and reports[key].get(site, "failed") != "failed"}
                for site in ran
            },
            "plots_made": {site: sorted(reports.get("plots", {}).get(site, {})) for site in ran},
            "aidrin_version": aidrin_version() if aidrin_checks else None,
            "aidrin_checks": aidrin_checks,
            "aidrin_results": aidrin_results,
            "client_failures": failures,
        }
        (output_dir / "readiness_results.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        _close([*clients, server])
