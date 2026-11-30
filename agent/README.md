# Attribution tools for coding agents

These tools tell a coding agent which line of its SVG program drew each pixel, while it edits the program to match a reference image. They see only the reference image and the agent's program, and run on the CPU.

## Tools

```
render       renders the program
compare      shows the reference and the render side by side
pixel_diff   shows where the render differs from the reference
who_draws    tells which element and code line drew a given pixel
fit          measures the position, size and colors an element should have
findings     lists the wrong elements with their code lines and suggests fixes that are checked by rendering
```

The first three are standard tools and the last three are the attribution tools. None of them edit the program.

The code is in `tools/`. `session.py` holds the tool functions and `findings.py` builds the report.

## Running the tools

```
python -m agent.mcp_server --arm attribution --workdir DIR
```

`DIR` holds the reference `input.png` and the agent's `program.svg`. With `--arm baseline` the server only offers the three standard tools. You can add this command as an MCP server to any agent.

## Running Claude Code on one figure

```
export ANTHROPIC_BASE_URL=...  ANTHROPIC_API_KEY=...  AGENT_MODEL=...
python agent/run_claude_code.py --image input.png --draft draft.svg --out runs/fig1 --arm attribution --max-turns 4
```

This runs Claude Code in a clean temporary folder with the tools attached. `--max-turns` sets the number of turns. The edited program is saved to `runs/fig1/final.svg`, and `runs/fig1/run.json` records the turns, tokens and tool calls. Add `--sandbox` to lock the run into its folder on Linux.

In the paper, each agent starts from its own draft and gets 2, 4, 8 or 16 turns. We served Qwen3.8-27B with vLLM and used Claude Sonnet 5.5 through an Anthropic-compatible API.

## Prompts

`prompts/task.txt` is the task prompt. With the attribution tools, we also add `prompts/attribution_tools.txt`. This is the only difference between the two prompts.
