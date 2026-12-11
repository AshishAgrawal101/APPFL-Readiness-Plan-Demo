"""Assess a federated dataset with AIDRIN's agent skill, through APPFL.

Claude follows AIDRIN's own skill (installed with AIDRIN, aidrin/skill/SKILL.md)
plus skills/aidrin-appfl/SKILL.md, using AIDRIN's MCP tools from
aidrin_appfl_mcp.py. It asks you how the data will be used, looks at each
hospital's summary, proposes a plan, waits for your yes, runs it at every
hospital through APPFL, and writes a report. You answer its questions here.

    python -X utf8 assess.py appfl:thyroid
    python -X utf8 assess.py appfl:thyroid --report output/thyroid_report.md

Needs `pip install anthropic` and Claude API access: `ant auth login`, or set
ANTHROPIC_API_KEY.

Without API access you can call the same tools yourself, one at a time, and
follow the skill by hand:

    python -X utf8 assess.py --call list_appfl_federations
    python -X utf8 assess.py --call summarize_dataset '{"file_path": "thyroid", "profile": "appfl:thyroid"}'
"""

import argparse
import asyncio
import json
import sys
from importlib.resources import files
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER = HERE / "aidrin_appfl_mcp.py"
ADDENDUM = HERE / "skills" / "aidrin-appfl" / "SKILL.md"
MODEL = "claude-opus-5-5"


def system_prompt():
    skill = files("aidrin").joinpath("skill/SKILL.md").read_text(encoding="utf-8")
    metrics = files("aidrin").joinpath("skill/reference/metrics.md").read_text(encoding="utf-8")
    template = files("aidrin").joinpath("skill/assets/report-template.md").read_text(encoding="utf-8")
    return "\n\n".join([
        "You assess datasets with AIDRIN through the tools provided. Follow the two "
        "skills below exactly. The person you talk to answers in this terminal. Ask "
        "one clear question at a time when the skill says to ask, then stop and wait.",
        "# Skill: aidrin\n\n" + skill,
        "# Skill: aidrin-appfl\n\n" + ADDENDUM.read_text(encoding="utf-8"),
        "# aidrin reference/metrics.md\n\n" + metrics,
        "# aidrin assets/report-template.md\n\n" + template,
    ])


AUTO_INTENT = ("No domain literature. The data will be used to train a federated model that "
               "predicts Recurred, and to check fairness across Gender.")


def auto_answer(question):
    """Scripted answers for --auto runs, chosen from what Claude just asked.
    The same answers a person gave in the first, hand-driven run."""
    q = question.lower()
    approve = ("Yes. Target is Recurred, the sensitive attribute is Gender, there is no ID "
               "column and no quasi-identifiers. Yes, run this plan.")
    if "run this plan" in q or "run the plan" in q:
        return approve
    if "custom metric" in q or "additional metric" in q:
        return "No custom metrics, thanks."
    if "remed" in q:
        return "No remedies, thanks. That's all."
    if "readiness report" in q:
        return "done"
    if "literature" in q or "domain" in q:
        return AUTO_INTENT
    if "confirm" in q or "correct" in q or "right?" in q:
        return approve
    if "use" in q or "intent" in q or "goal" in q:
        return AUTO_INTENT
    return "Yes, that's right. Please go on."


def _server_params():
    from mcp.client.stdio import StdioServerParameters

    return StdioServerParameters(command=sys.executable, args=["-X", "utf8", str(SERVER)])


async def call_tool(name, arguments):
    """One tool call through the MCP server, the same path the agent uses."""
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments)
            return "\n".join(getattr(part, "text", "") for part in result.content)


async def converse(federation, model, report_path, ask=input, say=print, client=None,
                   auto=False, max_answers=12):
    """Talk with Claude until the assessment is done; tools run through MCP."""
    import anthropic
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    client = client or anthropic.Anthropic()
    opening = (f"Please assess the federated dataset {federation} for AI readiness. "
               f"When the report is ready, give it in full.")
    messages = [{"role": "user", "content": opening}]
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = [{"name": t.name, "description": t.description or "",
                      "input_schema": getattr(t, "input_schema", None) or t.inputSchema}
                     for t in (await session.list_tools()).tools]
            system = system_prompt()
            last_text = report_text = ""
            while True:
                response = client.messages.create(
                    model=model, max_tokens=16000, system=system, tools=tools,
                    thinking={"type": "adaptive"}, messages=messages)
                messages.append({"role": "assistant", "content": response.content})
                text = "\n".join(b.text for b in response.content if b.type == "text").strip()
                if text:
                    say(f"\nClaude: {text}\n")
                    last_text = text
                    if "readiness report" in text.lower() and len(text) > 1500:
                        report_text = text
                if response.stop_reason == "pause_turn":
                    continue
                uses = [b for b in response.content if b.type == "tool_use"]
                if uses:
                    results = []
                    for use in uses:
                        say(f"  [running {use.name} {json.dumps(use.input)[:120]}]")
                        result = await session.call_tool(use.name, use.input)
                        content = "\n".join(getattr(p, "text", "") for p in result.content)
                        results.append({"type": "tool_result", "tool_use_id": use.id,
                                        "content": content or "(no output)",
                                        "is_error": bool(getattr(result, "isError", False))})
                    messages.append({"role": "user", "content": results})
                    continue
                if auto:
                    answered = sum(1 for m in messages if m["role"] == "user"
                                   and isinstance(m["content"], str))
                    answer = ("done" if report_text or answered > max_answers
                              else auto_answer(last_text))
                    say(f"You (auto): {answer}")
                else:
                    answer = ""
                    while not answer:  # a blank line is not an answer; ask again
                        answer = ask("You (type your answer, or 'done' to finish): ").strip()
                if answer.lower() in ("done", "quit", "exit"):
                    break
                messages.append({"role": "user", "content": answer})
    if report_path and (report_text or last_text):
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(report_text or last_text, encoding="utf-8")
        say(f"Saved the {'report' if report_text else 'last message'} to {report_path}")
    return messages


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("federation", nargs="?", help='e.g. "appfl:thyroid"')
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--report", help="save Claude's report here")
    parser.add_argument("--auto", action="store_true",
                        help="answer Claude's questions automatically (training + fairness by "
                             "Gender, approve the plan); shown as 'You (auto)' in the output")
    parser.add_argument("--call", metavar="TOOL", help="call one MCP tool and print its result")
    parser.add_argument("arguments", nargs="?", default="{}", help="JSON arguments for --call")
    args = parser.parse_args(argv)
    if args.call:
        arguments = args.federation if args.federation and args.federation.startswith("{") \
            else args.arguments
        print(asyncio.run(call_tool(args.call, json.loads(arguments))))
        return 0
    if not args.federation:
        parser.error("name a federation, e.g. appfl:thyroid (or use --call)")
    asyncio.run(converse(args.federation, args.model, args.report, auto=args.auto))
    return 0


if __name__ == "__main__":
    sys.exit(main())
