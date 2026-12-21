# DR NO (model-guard)

A Claude Code plugin with one PreToolUse hook. In the main session it allows reading, planning, delegating and small local jobs, and asks for the rest to go to a subagent. Every subagent launch must name a `model` and an `effort`.

It fails open. If the script or Python is missing, or the guard crashes, the call goes ahead. On Windows it runs through Git Bash; without Git Bash, calls go ahead unguarded.

The plugin is installed and turned on through the organisation's managed settings, so members do not install it themselves. This repository is a published copy. The source, its tests and the change process live in the private `coinstash-ai/cluster-ops` repository, and every change is made there first.

## Commands

Type `/model-guard:status` for the active version, role, guard state, worker and fast-mode choices and edit
budget. Use `/model-guard:why` for the last refusal in this session or
`/model-guard:log` for up to five across sessions on this machine.
These reports use a short hash of the session ID in new local log entries.
The hook report includes the reason and time. It omits the hash, tool
names, logged commands and free-text arguments. The client can still show
the model text after a command as user input. Only this turn's matching
hook report supplies live values. Without one, those values are unavailable.
Type the command directly. The guard refuses Skill calls to these commands
in both master and worker sessions, even when a prompt mentions them.
Their bare names (`status`, `log`, `why`, `workers`, `update`) are reserved
too. Use the qualified name for a different skill such as `other:log`.

Use `/model-guard:workers` to see your options or add a pick such as
`both` to check it. This personal pick means `claude,codex`: choose one eligible provider per task. Use `/model-guard:workers fast codex` to check a
fast-mode pick. Permission to request speed is separate from provider
eligibility. Only Codex workers can request fast mode. The ceiling and pick
each accept only `off` (default) or `codex`. Both must be `codex`.
Unknown settings count as off. Status shows the default
when a ceiling is absent. A displayed value alone cannot prove its source.
Without managed policy, the settings owner can set both ceiling and pick. A worker may still
inherit its parent’s speed. Apply a permitted choice yourself in `/plugin`.
Use `/model-guard:update` for upgrade instructions. These commands are
read-only. Live reports require a client with UserPromptExpansion support.

## Report a problem

Organisation members: tell your Claude Code organisation admin, and include the tool call that was blocked and the message shown. Issues and pull requests in this repository are not monitored.

Copyright TWMT Pty Ltd trading as Coinstash AU. All rights reserved; no licence is granted.
