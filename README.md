# DR NO (model-guard)

A Claude Code plugin with one PreToolUse hook. In the main session it allows reading, planning, delegating and small local jobs, and asks for the rest to go to a subagent. Every subagent launch must name a `model` and an `effort`.

It fails open. If the script or Python is missing, or the guard crashes, the call goes ahead. On Windows it runs through Git Bash; without Git Bash, calls go ahead unguarded.

The plugin is installed and turned on through the organisation's managed settings, so members do not install it themselves. This repository is a published copy. The source, its tests and the change process live in the private `coinstash-ai/cluster-ops` repository, and every change is made there first.

## Report a problem

Organisation members: tell your Claude Code organisation admin, and include the tool call that was blocked and the message shown. Issues and pull requests in this repository are not monitored.

Copyright TWMT Pty Ltd trading as Coinstash AU. All rights reserved; no licence is granted.
