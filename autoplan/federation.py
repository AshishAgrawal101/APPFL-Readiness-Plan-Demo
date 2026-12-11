"""AIDRIN's tools, run across APPFL hospitals.

AIDRIN's MCP tools and CLI send every command to an "executor": its local API,
or a ``RemoteExecutor`` that runs the command on a Globus Compute endpoint and
returns only the result. ``APPFLExecutor`` has the same methods, but runs the
command at every hospital in an APPFL federation, through a CADRE module
(aidrin_remote_module.py), and returns each hospital's released result plus a
cross-site comparison. So AIDRIN's own agent skill can assess data it can
never see, exactly the way it already assesses a remote dataset.

A federation is a small JSON file naming each hospital's table:

    {"name": "thyroid",
     "about": "one line on the study",
     "sites": {"hospital_a": "hospital_a.csv", "hospital_b": "hospital_b.csv"}}

Here every hospital runs as an APPFL client in this process, reading its own
file. In a real study each client runs at its hospital (over gRPC or Globus
Compute) and reads its own path; the module and the release rules are the same.
"""

import json
import math
import tempfile
from pathlib import Path

from .profile_round import GAP_SHARE, MIN_RECORDS, UNIT_RATIO

HERE = Path(__file__).resolve().parent
MODULE = HERE / "aidrin_remote_module.py"
PREFIX = "appfl:"
FEDERATIONS = HERE.parent / "federations"


def federation_path(name):
    """'thyroid', 'appfl:thyroid' or a path -> the federation's JSON file."""
    name = str(name)
    if name.startswith(PREFIX):
        name = name[len(PREFIX):]
    path = Path(name)
    if path.suffix == ".json" and path.exists():
        return path.resolve()
    candidate = FEDERATIONS / name / "federation.json"
    if candidate.exists():
        return candidate
    raise ValueError(f"no APPFL federation named {name!r} (see list_federations)")


def list_federations():
    found = {}
    for path in sorted(FEDERATIONS.glob("*/federation.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        found[PREFIX + path.parent.name] = {
            "about": config.get("about", ""), "sites": sorted(config["sites"])}
    return found


def load_federation(name):
    path = federation_path(name)
    config = json.loads(path.read_text(encoding="utf-8"))
    sites = {site: (path.parent / file) for site, file in config["sites"].items()}
    return config, sites


def _table_dataset(frame):
    """A torch Dataset APPFL can hold, carrying the hospital's table as ``.frame``."""
    import pandas as pd
    import torch

    codes = frame.apply(lambda column: column if pd.api.types.is_numeric_dtype(column)
                        else pd.factorize(column)[0]).astype(float)

    class SiteTable(torch.utils.data.Dataset):
        def __init__(self):
            self.frame = frame
            self.data_input = torch.tensor(codes.values, dtype=torch.float32)
            self.data_label = torch.zeros(len(frame))

        def __len__(self):
            return len(self.frame)

        def __getitem__(self, index):
            return self.data_input[index], self.data_label[index]

    return SiteTable()


def run_round(sites, command, kwargs, output_dir=None):
    """Send one AIDRIN command to every hospital through APPFL; {site: result}."""
    import pandas as pd
    from appfl.agent import ClientAgent, ServerAgent
    from omegaconf import OmegaConf

    from .runner import _close

    with tempfile.TemporaryDirectory() as scratch:
        output_dir = Path(output_dir or scratch)
        output_dir.mkdir(parents=True, exist_ok=True)
        server = ServerAgent(OmegaConf.create({
            "client_configs": {"data_readiness_configs": {
                "generate_dr_report": True,
                "output_dirname": str(output_dir),
                "dr_metrics": {"cadremodule_configs": {
                    "cadremodule_path": str(MODULE),
                    "cadremodule_name": "AIDRINRemote",
                    "cadremodule_kwargs": {"command": command,
                                           "kwargs_json": json.dumps(kwargs, default=str)},
                }},
            }},
            "server_configs": {"num_clients": len(sites),
                               "logging_output_dirname": str(output_dir)},
        }))
        clients, results = [], {}
        try:
            for name, path in sites.items():
                client = ClientAgent(OmegaConf.create({
                    "client_id": name,
                    "train_configs": {"logging_output_dirname": str(output_dir)}}))
                clients.append(client)
                client.train_dataset = _table_dataset(pd.read_csv(path))
                config = server.get_client_configs()
                client.load_config(config)
                report = client.generate_readiness_report(config)
                results[name] = json.loads(report["specified_metrics"]["aidrin_remote"])
            return results
        finally:
            _close([*clients, server])


def cross_site(summaries):
    """Compare hospitals from their released summaries: record counts, missing
    values anywhere, and numeric columns whose middle halves do not overlap and
    whose medians differ a lot (the profile round's site-difference rule)."""
    notes = {"records": {}, "missing_anywhere": {}, "possible_measurement_differences": []}
    numeric = {}
    for site, summary in summaries.items():
        if not isinstance(summary, dict) or "Error" in summary:
            continue
        notes["records"][site] = (summary.get("shape") or {}).get("rows")
        for kind in ("numerical", "categorical"):
            for column, stats in (summary.get(kind) or {}).items():
                if isinstance(stats, dict) and stats.get("missing"):
                    notes["missing_anywhere"].setdefault(column, {})[site] = stats["missing"]
        for column, stats in (summary.get("numerical") or {}).items():
            if isinstance(stats, dict) and all(k in stats for k in ("25%", "50%", "75%")):
                numeric.setdefault(column, {})[site] = (stats["25%"], stats["50%"], stats["75%"],
                                                         stats.get("count", 0))
    for column, by_site in numeric.items():
        names = [s for s, v in by_site.items() if v[3] >= MIN_RECORDS]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                (q1a, ma, q3a, _), (q1b, mb, q3b, _) = by_site[a], by_site[b]
                if q3a < q1b or q3b < q1a:
                    spread = max(q3a - q1a, q3b - q1b, 1e-9)
                    gap = max(q1b - q3a, q1a - q3b)
                    ratio = (max(abs(ma), abs(mb)) / min(abs(ma), abs(mb))
                             if min(abs(ma), abs(mb)) > 0 else math.inf)
                    if ratio >= UNIT_RATIO or gap >= GAP_SHARE * spread:
                        notes["possible_measurement_differences"].append(
                            {"column": column, "sites": [a, b],
                             "medians": [ma, mb], "median_ratio": round(ratio, 2)})
    return notes


class APPFLExecutor:
    """Drop-in for AIDRIN's executor: same methods, run at every hospital."""

    def __init__(self, federation, output_dir=None):
        self.name = federation
        self.config, self.sites = load_federation(federation)
        self.output_dir = output_dir

    def _wrap(self, command, results, extra=None):
        wrapped = {"federated": True, "federation": PREFIX + Path(
                       federation_path(self.name)).parent.name,
                   "command": command, "sites": results,
                   "note": "Each hospital ran AIDRIN on its own data inside its APPFL client; "
                           "only these released results left the hospitals."}
        wrapped.update(extra or {})
        return wrapped

    def summarize_dataset(self, file_path=None, file_type=None, max_features=None,
                          loader=None, selected_keys=None):
        results = run_round(self.sites, "summarize", {"max_features": max_features},
                            self.output_dir)
        return self._wrap("summarize", results, {"cross_site": cross_site(results)})

    def run_data_quality(self, file_path=None, file_type=None, file_name=None, verbose=False,
                         strip_visualizations=True, loader=None, selected_keys=None):
        return self._wrap("data_quality",
                          run_round(self.sites, "data_quality", {}, self.output_dir))

    def run_metric(self, metric_name, file_path=None, file_type=None, file_name=None,
                   save_images=False, image_dir=None, verbose=False,
                   strip_visualizations=None, **kwargs):
        kwargs.pop("session_id", None)
        kwargs["metric_name"] = metric_name
        return self._wrap(f"run_metric:{metric_name}",
                          run_round(self.sites, "run_metric", kwargs, self.output_dir))

    def run_batch_metrics(self, config, verbose=False, strip_visualizations=None):
        """AIDRIN batch config: a metric list plus shared column arguments."""
        from dataclasses import asdict, is_dataclass

        config = asdict(config) if is_dataclass(config) else dict(config)
        skip = {"file_path", "file_type", "file_name", "metrics", "loader", "selected_keys",
                "base_dir", "unit_metadata", "unit_metadata_file", "save_images", "image_dir",
                "max_results", "scan_limit", "target_match", "path_targets"}
        shared = {k: (",".join(v) if isinstance(v, list) else v) for k, v in config.items()
                  if k not in skip and v not in (None, "", [], {})}
        out = {name: self.run_metric(name, **shared)["sites"] for name in config.get("metrics") or []}
        return self._wrap("batch", out)
