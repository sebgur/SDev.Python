---
name: qr
description: Send recent quant research / backtesting learning content from this conversation to the qr-writer agent, which integrates it into the structured handbook claude/notes/qr_notes.html (merging, editing, restructuring as needed). Optional argument = which reply to send, and/or editorial instructions. Run on demand only.
---
Send content from this conversation to the `qr-writer` agent (Agent tool, `subagent_type: qr-writer`).

Which content:
- Default: my most recent substantive reply on the quant research / backtesting learning topic. Skip
  replies about tooling, git, agents or this skill itself.
- If the arguments point to other or several replies ("the last two", "the momentum one"), send those,
  in order, separated by `---`.
- Arguments with no content to send (e.g. "add a glossary entry for IC", "merge parts 3 and 4") are
  editorial instructions only: send them with `Content: (none, editorial request)`.

Prompt to the agent:
- `Question:` the user's message that prompted the reply, condensed to one or two sentences.
- `Instructions:` any editorial requests from the arguments, else omit.
- `Content (verbatim markdown):` the reply exactly as I wrote it. Copy it in full: no summarising,
  trimming or rewording.

Run it in the foreground, then reply with the agent's short result and nothing else.

Arguments: $ARGUMENTS
