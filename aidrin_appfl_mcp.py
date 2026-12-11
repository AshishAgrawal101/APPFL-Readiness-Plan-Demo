"""AIDRIN's MCP server, able to assess a federated dataset through APPFL.

This starts AIDRIN's own MCP server (every AIDRIN tool, unchanged) and adds one
thing: when a tool is called with ``profile="appfl:<federation>"``, the command
runs at every hospital in that APPFL federation instead of on one file or one
Globus Compute endpoint. AIDRIN's agent skill already knows how to work with a
remote dataset by passing ``profile=``, so it can drive a federated assessment
without changes. The extra instructions an agent needs are in
skills/aidrin-appfl/SKILL.md.

Run:  python aidrin_appfl_mcp.py
Add to Claude Code:  claude mcp add aidrin-appfl -- python /path/to/aidrin_appfl_mcp.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import aidrin.mcp.server as aidrin_server  # noqa: E402

from autoplan.aidrin_remote_module import NOT_FEDERATED  # noqa: E402
from autoplan.federation import PREFIX, APPFLExecutor, list_federations  # noqa: E402

_aidrin_executor = aidrin_server._executor


def _executor(endpoint, profile):
    """AIDRIN asks this for an executor on every call; route appfl: profiles."""
    if profile and str(profile).startswith(PREFIX):
        return APPFLExecutor(profile)
    return _aidrin_executor(endpoint, profile)


aidrin_server._executor = _executor
mcp_server = aidrin_server.mcp_server


@mcp_server.tool()
def list_appfl_federations() -> str:
    """
    List APPFL federations: datasets split across hospitals that never leave them.
    Pass a federation's name (e.g. "appfl:thyroid") as the `profile` argument of
    summarize_dataset, run_data_quality_check, run_aidrin_metric or run_batch to run
    that AIDRIN command at every hospital through APPFL. file_path is then ignored.
    Results come back per hospital, plus a cross-site comparison from summarize_dataset.
    Custom metrics, remedies and the agentic pipeline are not available for federations,
    the same as for any remote dataset.
    """
    return json.dumps({"federations": list_federations(),
                       "not_run_across_hospitals": NOT_FEDERATED}, indent=2)


def main():
    aidrin_server.main()


if __name__ == "__main__":
    main()
