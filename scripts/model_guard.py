"""PreToolUse hook: master sessions orchestrate and do small jobs, subagents do the work.

Main session (no agent_id in hook input):
  - may read, plan, monitor and delegate, and do small jobs itself;
  - file tools (Edit, Write, NotebookEdit) within a change budget: at most
    BUDGET_MAX calls in any rolling BUDGET_WINDOW seconds per session, never
    on git configuration or Claude Code settings, hook, plugin or MCP files
    (config_file);
  - Bash commands must pass an allowlist of two classes: reads, and local
    changes (listed git and gh changes, mkdir/touch/cp/mv/rm inside the
    working directory or /tmp, and test and build runners), each with
    argument checks. Monitor commands (watching is a core master job) are
    denied only when a lenient scan finds a command that clearly changes
    things or runs code (an agent CLI, an interpreter, a script, inline
    shell code).
  - PowerShell commands must be one read in plain literal words (a listed
    cmdlet with listed parameters, a git, gh or kubectl read, or
    `TOOL --version`); PowerShell has no local-change class.
  - everything else (write-style MCP tools, other commands) is delegated to a
    subagent with the right model and effort;
  - a skill's load-time shell commands arrive on PreSkillShellCommand and get
    the rules of the tool that would run them (Bash or PowerShell).
A chat that a Conductor started as a worker gets a subagent's rules
(conductor_worker); a Conductor's own chat and any unclear one stay masters.
Every non-fork subagent launch must name both `model` and `effort`.
Worker providers (providers.json): a Codex worker is launched through the
worker shim (Agent subagent_type model-guard:worker, brief starting
`WORKER codex <model> <effort> <sandbox> [fast]`) or a Conductor CreateSession /
CreateWorkspace with agent codex, only when the member's `workers` option,
the organisation's `allowed_workers` ceiling and the registry (platform,
machine) all allow it; inside the shim only the runner runs. Unset: `claude`.
Masters and workers cannot invoke the five user commands through Skill,
including by bare name. Ordinary subagents otherwise keep their tool access.
On SessionStart the guard prints one line with the session's worker mode.

Failure policy: failures allow the call. Unreadable or malformed input, and any
unexpected exception, allow the call with exit status 0 and no output; the
exception type and tool name (never the tool input) are appended to
~/.claude/logs/model-guard-errors.log, best effort. Each refusal adds one
line (time, session kind, tool, rule class, first command word; never the
input) to logs/model-guard-refusals.log in the Claude config folder, after the
refusal is sent. The shell classifier and
the Monitor scanner are the places that fail closed: a command the classifier
cannot parse is "not read-only", and a scanner crash denies the Monitor call,
so the master delegates it.
"""
import json
import ntpath
import os
import posixpath
import re
import shlex
import stat
import sys
import time

POLICY_NOTE = "Policy lives in claude-code/model-guard in coinstash-ai/cluster-ops."

MODEL_GUIDE = (
    "fable = judgement, planning, audits, security, red team, high-stakes review; "
    "opus = design, hard code, debugging, ordinary building; "
    "sonnet = reading, research, routine edits and builds; "
    "haiku = mechanical lookups, grep-and-report, copying. "
    "Effort: low = mechanical, medium = routine, high = hard or multi-step and "
    "the default for building (also on security, money or production work), "
    "xhigh = only the final review or audit of a change with security, money or "
    "production risk, or a hard-to-reverse decision. "
    "A checker is never on a weaker model than what it checks."
)

LAUNCH_RULE = (
    "[model-guard] Subagent launch blocked: every Agent call (forks excepted) "
    "must set both `model` and `effort`. " + MODEL_GUIDE + " Retry the same call "
    "with both set. " + POLICY_NOTE
)

# A skill's load-time line refused in the master (review F5 of PR #25): shown
# inside the loaded skill as `[not run: blocked by hook: ...]`, so it is short.
SKILL_RULE = (
    "[model-guard] This skill's load-time command was not run in the main session "
    "(only plain reads run there). Invoke the skill from a subagent if it needs "
    "this command."
)

COMMAND_RULE = (
    "[model-guard] These commands are user-only. Ask the user to type the slash "
    "command directly. Do not invoke it with Skill or delegate it."
)
USER_COMMAND = re.compile(r"/?\s*(?:model-guard\s*:\s*)?(?:status|log|why|workers|update)", re.I)

# Tag pushes and pull request approvals (decision 3, 10 Dec 2026).
RELEASE_RULE = (
    "[model-guard] Blocked in the master session: releases and approvals are "
    "delegated. A tag push (`git push --tags`, `--follow-tags`, `--mirror`, "
    "`refs/tags/...`, `tag NAME`) can start a release pipeline, and `gh pr review "
    "--approve` approves under your name; neither is a small job. Launch a subagent "
    "(Agent tool, with `model` and `effort`) and continue from its report. " + POLICY_NOTE
)
DELEGATE_RULE = (
    "[model-guard] Blocked in the master session. The master does small jobs "
    "itself (file edits within the budget, reads, listed git, gh, file and test "
    "commands); delegate the rest to a subagent (Agent tool, with `model` and "
    "`effort`) and continue from its report. " + MODEL_GUIDE + " " + POLICY_NOTE
)
# A Monitor command that runs code (an agent CLI, an interpreter, a script or
# inline shell code) gets its own reason; command_at sets the flag.
MONITOR_CODE_RULE = (
    "[model-guard] Blocked in the master session: this Monitor command runs "
    "code (an interpreter, a script, inline shell code or an agent CLI). Run it "
    "from a subagent (Agent tool, with `model` and `effort`) and continue from "
    "its report, or watch with plain commands (tail, grep, gh, kubectl get, "
    "curl, jq, sleep loops). " + MODEL_GUIDE + " " + POLICY_NOTE
)
# A Monitor command that sets a variable which changes which program or code
# runs (PATH=, HOME=, LD_PRELOAD=, ...) gets its own reason.
MONITOR_ENV_RULE = (
    "[model-guard] Blocked in the master session: this Monitor command sets an "
    "environment variable that changes which program runs (PATH, HOME, "
    "LD_PRELOAD, NODE_OPTIONS, PAGER, ...). Run it from a subagent (Agent tool, "
    "with `model` and `effort`) and continue from its report. " + MODEL_GUIDE + " "
    + POLICY_NOTE
)
# A main session's Monitor command longer than MAX_MONITOR_CHARS is not read.
MONITOR_LONG_RULE = (
    "[model-guard] Blocked in the master session: this Monitor command is too "
    "long to read; run it from a subagent (Agent tool, with `model` and `effort`) "
    "and continue from its report, or watch with a shorter plain command. "
    + MODEL_GUIDE + " " + POLICY_NOTE
)
_MONITOR_RUNS_CODE = [False]  # False, True (runs code) or "env" (sets a variable)
# A refused Bash command of a common fixable shape gets the reason and the fix
# instead of the general list (see shell_hint).
HINT_RULE = (
    "[model-guard] Blocked in the master session: %s. To keep it a small job: %s "
    "Otherwise delegate to a subagent (Agent tool, with `model` and `effort`) "
    "and continue from its report. " + POLICY_NOTE
)
# Tools a subagent cannot use on the master's behalf: they act on the master's
# own session (its checkout), so "delegate" is no answer.
_WORKTREE = ("it would move the master's own session to another checkout",
             "Stay in this checkout; a subagent can still work in its own worktree.")
NOT_AVAILABLE = {"EnterWorktree": _WORKTREE, "ExitWorktree": _WORKTREE}
NOT_AVAILABLE_RULE = (
    "[model-guard] %s is not available in the master session: %s, and a "
    "subagent cannot do that for the master. %s " + POLICY_NOTE
)
# Change budget for the master's file tools: at most BUDGET_MAX calls in any
# rolling BUDGET_WINDOW seconds, counted per session in BUDGET_DIR.
CHANGE_TOOLS = {"Edit", "Write", "NotebookEdit"}
BUDGET_MAX, BUDGET_WINDOW = 15, 1200
BUDGET_TTL = 7 * 86400  # prune stale per-session budget files untouched for >7 days
BUDGET_DIR = "~/.local/state/model-guard"
BUDGET_RULE = (
    "[model-guard] Change budget used: %d file edits in %d minutes, so this job "
    "has grown past a small job. Delegate the rest to a subagent (Agent tool, "
    "with `model` and `effort`). The budget frees up in %d minute(s). " + POLICY_NOTE
)

CONFIG_RULE = (
    "[model-guard] Settings and git configuration edits are delegated: the master "
    "does not write Claude Code settings, hook, plugin or MCP files or git "
    "configuration; launch a subagent (Agent tool, with `model` and `effort`) for "
    "this edit and continue from its report. " + MODEL_GUIDE + " " + POLICY_NOTE
)

ERROR_LOG = "~/.claude/logs/model-guard-errors.log"
ERROR_LOG_MAX = 1 << 20  # stop appending once the log reaches 1 MiB
# Refusal log (decision 7, 10 Dec 2026): one line per refused call, written
# after the refusal is sent, under the user's Claude config folder.
REFUSAL_LOG = "logs/model-guard-refusals.log"
REFUSAL_LOG_MAX = 1 << 20  # at 1 MiB the log moves to .1 (one rotation) and starts again
_LOG_WORD = re.compile(r"[A-Za-z0-9_.+-]{1,40}")
_LOG_ASSIGN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=", re.S)

# Built-in tools the master may use directly. Monitor is handled separately:
# its shell `command` goes through the same classifier as Bash.
# StructuredOutput is a schema-bound session's own final answer: it changes
# nothing, and a subagent cannot give it for the master.
MASTER_TOOLS = {
    "Read", "Grep", "Glob", "LS", "ToolSearch", "Agent", "Task", "SendMessage",
    "ListAgents", "AskUserQuestion", "Skill", "Workflow", "TaskStop",
    "TaskOutput", "TaskGet", "TaskList", "TaskCreate", "TaskUpdate",
    "McpTaskCheck", "ScheduleWakeup", "CronList", "CronCreate", "CronDelete",
    "WebSearch", "WebFetch",
    "TodoWrite", "EnterPlanMode", "ExitPlanMode", "ReportFindings",
    "ListMcpResourcesTool", "ReadMcpResourceTool", "ReadMcpResourceDirTool",
    "LSP", "PushNotification", "StructuredOutput",
}
# MCP servers whose every tool is orchestration (always allowed for the master).
# The ccd_* entries are the Claude desktop app's own servers whose tools only
# draw its interface: ccd_turn (the task list and the end-of-turn summary),
# ccd_view (panes), ccd_window (split view, windows, sidebar collapse) and
# ccd_sidebar (session groups, sections, pins). The app's other ccd_* servers
# (ccd_session, ccd_session_mgmt, ccd_pr, ccd_host, ccd_directory,
# ccd_connectors, ccd_settings) reach outside the app and keep the verb rule.
# Matched on the whole server segment: ccd_turn_x or xccd_turn is not allowed.
# tui-do (decision 9, 10 Dec 2026): the member's own task list and plans,
# which the master keeps (start_task, update_plan, complete_task).
CONDUCTOR_SERVERS = ("conductor_app", "conductor")
MASTER_MCP_SERVERS = {*CONDUCTOR_SERVERS, "ccd_turn", "ccd_view", "ccd_window", "ccd_sidebar", "tui-do"}
# Single MCP tools allowed for the master by their full name. ccd_session_mgmt
# send_message is the app's message to another of the user's sessions (like
# conductor's SendSessionMessage); the rest of that server can export files,
# delete sessions or change a session's model or permission mode.
MASTER_MCP_TOOLS = {"mcp__ccd_session_mgmt__send_message"}
# MCP tools: the first read or write verb in the tool's own name decides.
READ_VERBS = {
    "get", "list", "search", "read", "fetch", "query", "view", "show", "find",
    "whoami", "status", "describe", "check", "wait", "explain", "estimate",
    "preview", "aggregate", "count", "analyze", "retrieve", "explore",
}
WRITE_VERBS = {
    "create", "update", "delete", "remove", "save", "add", "set", "send", "run",
    "execute", "exec", "bulk", "write", "edit", "put", "post", "patch",
    "insert", "upsert", "move", "archive", "unarchive", "cancel", "publish",
    "unpublish", "deploy", "merge", "apply", "start", "stop", "restart",
    "import", "upload", "submit", "rename", "trash", "untrash", "reply",
    "forward", "restore", "duplicate", "clone", "mark", "unmark", "unlabel",
    "untag", "assign", "unassign", "unlink", "share", "unshare", "resolve",
    "reopen", "close", "approve", "reject", "enable", "disable", "activate",
    "deactivate", "suspend", "install", "uninstall", "register", "unregister",
    "invite", "revoke", "rotate", "reset", "purge", "clear", "drop", "push",
    "attach", "detach", "append", "replace", "modify", "toggle", "convert",
    "connect", "disconnect", "confirm", "accept", "decline", "dismiss",
    "retire", "complete", "unblock", "kill", "terminate", "abort", "retry",
    "rerun", "resubmit", "withdraw", "unschedule", "subscribe", "unsubscribe",
    "unpin", "invoke", "launch", "spawn", "generate", "mutate", "mutation",
    "destroy", "erase", "wipe", "flush", "migrate", "upgrade", "downgrade",
    "rollback", "revert", "provision", "init", "initialize", "login", "logout",
    "notify", "react", "follow", "unfollow", "undo", "redo", "fork", "tag",
    "label", "record", "block", "commit", "sync", "draft", "trigger", "link",
    "copy", "schedule", "transfer", "charge", "refund", "store", "overwrite",
    "click", "pay",
}
_NAME_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")

# Read-only shell commands the master may run directly.
SAFE_CMDS = {
    "ls", "cat", "head", "tail", "wc", "grep", "rg", "pwd", "echo", "printf",
    "date", "which", "whoami", "jq", "du", "df", "stat", "file", "tree",
    "sort", "uniq", "cut", "tr", "basename", "dirname", "cd", "true", "env",
    "comm", "diff", "cmp", "realpath", "readlink", "id", "uname", "hostname",
    "test", "[", "sleep", "shasum", "sha256sum", "md5", "ps", "printenv", "nl",
    "column", "base64", "pgrep", "uuidgen",
}
SAFE_SUB = {
    "git": {"status", "log", "diff", "show", "rev-parse", "ls-files", "blame",
            "describe", "shortlog", "grep", "rev-list", "merge-base", "ls-tree",
            "cat-file", "for-each-ref", "ls-remote", "cherry"},
    "kubectl": {"get", "describe", "logs", "top", "version", "explain", "api-resources"},
    "gh": {"pr view", "pr list", "pr checks", "pr diff", "pr status",
           "run view", "run list", "run watch", "repo view", "repo list",
           "issue view", "issue list", "search", "api", "auth status"},
    # The Orca app's CLI: these read. Its other subcommands change the app,
    # start agents in worktrees or drive terminals, and stay refused.
    "orca": {"status", "bot list", "bot connectors", "bot item list", "bot item show",
             "bot work list", "automations list", "repo list", "worktree ps", "skills get"},
}
# orca reads that take one operand (an item ID, a guide's topic).
ORCA_OPERAND = {"bot item show", "skills get"}
# kubectl commands that read only with this second word, right after the first.
KUBECTL_READ_PAIRS = {"rollout": {"status", "history"},
                      "config": {"get-contexts", "current-context"}, "auth": {"can-i"}}
# Options allowed before the subcommand. Anything else there is denied, so an
# unknown value-taking flag cannot swallow the real subcommand.
# No --git-dir, --work-tree or --bare (which makes the working directory the
# repository): a repository the master wrote (DIR/config, DIR/HEAD, ...) runs
# programs from its config (remote.NAME.uploadpack, core.fsmonitor,
# diff.external, textconv) during a read.
GLOBAL_VALUE = {"git": {"-C", "--namespace"},
                "kubectl": {"-n", "--namespace", "--context", "--kubeconfig"},
                "gh": {"-R", "--repo"}}
GLOBAL_BOOL = {"git": {"--no-pager", "-P", "-p", "--paginate",
                       "--no-replace-objects", "--literal-pathspecs",
                       "--glob-pathspecs", "--noglob-pathspecs",
                       "--icase-pathspecs", "--no-optional-locks", "--no-advice"},
               "kubectl": set(), "gh": set()}
# `TOOL --version` (or the tool's own short version flag) is a read.
VERSION_ARGS = {
    "node": {"--version", "-v"}, "npm": {"--version", "-v"},
    "pnpm": {"--version", "-v"}, "yarn": {"--version", "-v"},
    "bun": {"--version", "-v"}, "python3": {"--version", "-V"},
    "python": {"--version", "-V"}, "pip": {"--version", "-V"},
    "pip3": {"--version", "-V"}, "go": {"--version", "version"},
    "cargo": {"--version", "-V"}, "rustc": {"--version", "-V"},
    "docker": {"--version", "-v"}, "kubectl": {"--version"},
    "helm": {"--version", "version"}, "terraform": {"--version", "-v"},
    "gh": {"--version"}, "git": {"--version"}, "java": {"--version", "-version"},
    "ruby": {"--version", "-v"}, "claude": {"--version", "-v"},
}
# Leading VAR=value prefixes that cannot change what a command does.
SAFE_ENV = re.compile(r"^(LC_[A-Z_]+|LANG|TZ|NO_COLOR|KUBECONFIG)=")
ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# Commands may be bare names or live in these system directories only.
SYSTEM_DIRS = {"/bin", "/usr/bin", "/usr/local/bin", "/opt/homebrew/bin",
               "/usr/sbin", "/sbin"}
FIND_WRITE = re.compile(r"^-(delete|exec|ok|fprint|fls)")
SED_RANGE = re.compile(r"^(\d+|\$)(,(\d+|\$))?p$")
# --contains and friends imply list mode; --sort and --format do not.
BRANCH_LIST_VALUE = {"--contains", "--no-contains", "--merged", "--no-merged",
                     "--points-at"}
BRANCH_VALUE = BRANCH_LIST_VALUE | {"--sort", "--format"}
BRANCH_BOOL = {"-a", "--all", "-r", "--remotes", "-l", "--list", "-v", "-vv",
               "--verbose", "--show-current", "-i", "--ignore-case", "--no-color",
               "--color", "--column", "--no-column", "--omit-empty", "-q",
               "--quiet", "--no-abbrev"}
CONFIG_ACTIONS = {"--get", "--get-all", "--get-regexp", "--list", "-l"}
CONFIG_BOOL = {"--global", "--system", "--local", "--worktree", "--show-origin",
               "--show-scope", "--name-only", "-z", "--null", "--includes",
               "--no-includes", "--bool", "--int", "--bool-or-int", "--path",
               "--expiry-date", "--no-type", "--fixed-value"}
CONFIG_VALUE = {"--file", "-f", "--blob", "--type", "--default"}
TAG_BOOL = {"-l", "--list", "-n", "-i", "--ignore-case", "--column",
            "--no-column", "--color"}
TAG_VALUE_EQ = {"--sort", "--format", "--contains", "--no-contains", "--merged",
                "--no-merged", "--points-at", "--color", "--column"}

# Shell reserved words the classifier understands. Loops and conditionals are
# allowed when every command inside them is read-only.
KEYWORDS = {"if", "then", "elif", "else", "fi", "while", "until", "do", "done",
            "for", "!"}
LOOP_VAR = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
# Lowercase names that bash or zsh treat specially (zsh ties `path` to PATH).
SHELL_SPECIAL = {
    "argv", "cdpath", "fignore", "fpath", "histchars", "mailpath", "manpath",
    "module_path", "path", "prompt", "psvar", "status", "pipestatus", "signals",
    "watch", "options", "aliases", "galiases", "saliases", "builtins",
    "commands", "functions", "parameters", "modules", "history",
    "historywords", "jobdirs", "jobstates", "jobtexts", "nameddirs",
    "userdirs", "usergroups", "reswords", "dirstack", "funcfiletrace",
    "funcsourcetrace", "funcstack", "functrace", "patchars", "mapfile",
    "termcap", "terminfo", "errnos", "sysparams", "epochtime", "match",
    "mbegin", "mend", "reply", "keymaps", "widgets",
}
MAX_LOOP_COMBOS = 256
# Total simple-command checks one Bash command may cost (loops multiply them).
MAX_SEGMENT_CHECKS = 20000
# Total size one Bash command's simple commands may reach with their loop
# values put in: the words and characters of every combination. A larger
# command is refused before any value is put in. A command without a loop
# never reaches it: MAX_COMMAND_CHARS bounds its words and characters.
MAX_EXPANDED = 400_000
# Longer Bash or Monitor commands are denied before parsing, so the hook always
# answers well inside its 10 s timeout.
MAX_COMMAND_CHARS = 65536
# A main session's Monitor command longer than this is refused unread: twice
# the longest real one in 30 days of transcripts (1,110 bytes, 13 Dec 2026),
# rounded up to a whole KB. It keeps every Monitor decision short.
MAX_MONITOR_CHARS = 3072
# Commands for which no argument, whatever its value, can write or run a
# program: a $ expansion is allowed in their arguments. Elsewhere an argument
# may hold a $ expansion only of a checked for-loop variable, because an unset
# or chosen value can turn the word into an option (`find . $nope-delete`).
FREE_REF_CMDS = {
    "ls", "cat", "head", "tail", "wc", "grep", "pwd", "echo", "which", "whoami",
    "du", "df", "stat", "basename", "dirname", "cd", "true", "comm", "diff",
    "cmp", "realpath", "readlink", "id", "uname", "column", "nl", "ps",
    "printenv", "shasum", "sha256sum", "md5", "sleep", "jq", "tr", "cut", "test",
    "[",
}
# zsh evaluates arguments of these builtins as arithmetic in some forms, and an
# array subscript there runs $( ) even from quoted text.
ARITH_BUILTINS = {"printf", "test", "[", "echo"}
_ARITH_INJECT = re.compile(r"\$\(|`|\[.*\$")
_TEST_ARITH_OPS = {"-eq", "-ne", "-lt", "-le", "-gt", "-ge"}
_TEST_ARITH_UNARY = {"-t"}  # zsh reads the fd number as an arithmetic expression
# test/[ operators whose operands zsh and bash read as data (file names, strings)
_TEST_DATA_UNARY = {"-a", "-b", "-c", "-d", "-e", "-f", "-g", "-h", "-k", "-n", "-o", "-p",
                    "-r", "-s", "-u", "-w", "-x", "-z", "-L", "-O", "-G", "-S", "-N"}
_TEST_DATA_BINARY = {"=", "==", "!=", "<", ">", "-nt", "-ot", "-ef"}
_TEST_DATA_OPS = _TEST_DATA_UNARY | _TEST_DATA_BINARY | {"!", "(", ")"}
_PLAIN_OPERAND = re.compile(r"^(-?[0-9]+|[A-Za-z_][A-Za-z0-9_]*|\$([A-Za-z_][A-Za-z0-9_]*|[0-9?$#!]))$")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PRINTF_TEXT_CONV = re.compile(r"%[-0-9.]*[sbqc]")


def printf_format_safe(fmt: str) -> bool:
    """True only when the format provably takes no numeric argument: a plain
    literal (no $ or backtick, no escape that spells a character: \\0, \\x,
    \\u, \\U, \\digit) whose every conversion is %%, or %s, %b, %q or %c with
    only digits, - and . before the letter (no length modifier, *, n$ or
    backslash). zsh evaluates the argument of any other conversion as
    arithmetic (%d, %ld, %1$d, %\\x64, %*s, ...)."""
    if "$" in fmt or "`" in fmt or re.search(r"\\[0-9xuU]", fmt):
        return False
    i = fmt.find("%")
    while i >= 0:
        if fmt[i + 1:i + 2] == "%":
            end = i + 2
        else:
            m = _PRINTF_TEXT_CONV.match(fmt, i)
            if not m:
                return False
            end = m.end()
        i = fmt.find("%", end)
    return True


def deny(reason: str) -> str:
    return json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                              "permissionDecision": "deny",
                                              "permissionDecisionReason": reason}})


def log_error(exc: BaseException, tool) -> None:
    """Append one line (UTC time, exception type, tool name) to the error log."""
    try:
        name = re.sub(r"[^A-Za-z0-9_.:-]", "?", str(tool))[:120] or "?"
        path = os.path.expanduser(ERROR_LOG)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) >= ERROR_LOG_MAX:
            return
        with open(path, "a") as f:
            f.write("%s %s tool=%s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                         type(exc).__name__, name))
    except Exception:
        pass  # best effort


def reason_class(reason: str, tool, command) -> str:
    """A short name for the rule that refused the call (never its text)."""
    if reason == LAUNCH_RULE:
        return "launch"
    if reason == COMMAND_RULE:
        return "user-only"
    if reason == SKILL_RULE:
        return "skill"
    if reason == RELEASE_RULE:
        return "release"
    if reason == CONFIG_RULE:
        return "config"
    if reason == PS_RULE:
        return "powershell"
    if reason in (MONITOR_CODE_RULE, MONITOR_ENV_RULE):
        return "monitor"
    if reason == MONITOR_LONG_RULE:
        return "too-long"
    if reason == DELEGATE_RULE:
        if isinstance(command, str) and len(command) > MAX_COMMAND_CHARS:
            return "too-long"
        return "monitor" if tool == "Monitor" else "delegate"
    if reason.startswith(BUDGET_RULE.split("%")[0]):
        return "budget"
    if reason.startswith(HINT_RULE.split("%")[0]):
        return "hint"
    if reason == SHIM_RULE:
        return "shim"
    if " DR NO workers for this session: " in reason:
        return "worker"
    if " is not available in the master session" in reason:
        return "not-available"
    return "other"


def first_word(command) -> str:
    """The command's first word, as the guard's own tokenizer (split_shell)
    reads it after complete `VAR=value` prefixes, when it is a plain unquoted
    word of letters, digits and `_ . + -` (no `/`, `=`, quote, backslash or
    `$`); `?` for anything else, and for any command the tokenizer refuses.
    Never an argument: a word inside a quoted or escaped value stays inside
    its assignment."""
    if not isinstance(command, str):
        return "-"
    try:
        segs = split_shell(join_continuations(command), [])
    except Exception:
        return "?"
    if not segs or not segs[0]:
        return "-"
    for w in segs[0]:
        m = _LOG_ASSIGN.match(w)
        # an assignment only when its NAME= was typed unquoted in the command
        if m and re.search(r"(?:^|[\s;&|(])" + re.escape(m.group(1)) + "=", command):
            continue
        ok = getattr(w, "plain", False) and not w.refs and not w.glob and _LOG_WORD.fullmatch(w)
        return str(w) if ok else "?"
    return "?"  # only assignments in the first command


def log_refusal_bounded(event, reason, frontend):
    """Include tagging and file I/O in one best-effort wait after flushing the denial."""
    try:
        import threading
        logger = threading.Thread(target=log_refusal, args=(event, reason, frontend), daemon=True)
        logger.start()
        logger.join(timeout=0.25)
    except Exception:
        pass


def log_refusal(event: dict, reason: str, frontend="claude") -> None:
    """Append one line: UTC time, session kind, hook event, tool name, rule
    class and, for shell tools, the first command word only. At
    REFUSAL_LOG_MAX the file moves to .1 first. Best effort: never raises."""
    try:
        tool = event.get("tool_name")
        tool_input = event.get("tool_input")
        command = tool_input.get("command") if isinstance(tool_input, dict) else None
        base = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude")
        path = os.path.join(base, REFUSAL_LOG)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            st = None
        if st is not None and not stat.S_ISREG(st.st_mode):
            return  # a symlink, FIFO, directory or device: no log line
        if st is not None and st.st_size >= REFUSAL_LOG_MAX:
            os.replace(path, path + ".1")
        line = "%s frontend=%s kind=%s event=%s tool=%s class=%s" % (
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), frontend,
            "subagent" if event.get("agent_id") else "main",
            "skill" if event.get("hook_event_name") == "PreSkillShellCommand" else "tool",
            re.sub(r"[^A-Za-z0-9_.:-]", "?", str(tool))[:120] or "?",
            reason_class(reason, tool, command))
        if tool in ("Bash", "Monitor", "PowerShell"):
            line += " cmd=" + first_word(command)
        tag = session_tag(event)
        if tag:
            line += " sid=" + tag
        # O_NOFOLLOW: never through a symlink; O_NONBLOCK: a FIFO put there
        # after the check fails at once instead of waiting for a reader. Windows
        # has neither flag (nor FIFOs at file paths); the lstat check above and
        # the fstat check below cover it.
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) \
            | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags, 0o600)
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                os.write(fd, (line + "\n").encode("ascii", "replace"))
        finally:
            os.close(fd)
    except BaseException:
        pass  # a log failure never changes the decision


def short_cluster(w: str):
    """'-abc' -> 'abc'; long options, '-' and non-options -> None."""
    if len(w) > 1 and w[0] == "-" and w[1] != "-":
        return w[1:]
    return None


def cluster_has(w: str, bad: str, value_chars: str = "") -> bool:
    """A short-option cluster sets one of `bad` before any value-taking option."""
    c = short_cluster(w)
    if c is None:
        return False
    for ch in c:
        if ch in bad:
            return True
        if ch in value_chars:
            return False  # rest of the cluster is that option's value
    return False


def long_hit(w: str, names) -> bool:
    """`--name`, `--name=v` or any abbreviation of a listed long option."""
    if not w.startswith("--") or len(w) < 3:
        return False
    name = w.split("=", 1)[0]
    return any(full.startswith(name) for full in names)


def log_opts_safe(args: list) -> bool:
    """Options passed on to the log/diff machinery: no output file, no external diff."""
    return not any(long_hit(w, {"--output", "--ext-diff"}) for w in args)


def git_branch_safe(args: list) -> bool:
    listing, positional, i = False, [], 0
    while i < len(args):
        w = args[i]
        name = w.split("=", 1)[0]
        if w in BRANCH_VALUE:
            if i + 1 < len(args) and args[i + 1].startswith("-"):
                return False
            listing, i = listing or w in BRANCH_LIST_VALUE, i + 2
            continue
        if "=" in w and name in BRANCH_VALUE | {"--color", "--column", "--abbrev"}:
            listing = listing or name in BRANCH_LIST_VALUE
            i += 1
            continue
        c = short_cluster(w)
        if w in BRANCH_BOOL or (c and set(c) <= set("arlvi")):
            listing = listing or w == "--list" or (c is not None and "l" in c)
            i += 1
            continue
        if w.startswith("-"):
            return False  # -d/-D/-m/-c/-f/-u/--set-upstream-to/... change branches
        positional.append(w)
        i += 1
    return not positional or listing  # `git branch NAME` creates a branch


def git_remote_safe(args: list) -> bool:
    """`git remote [-v]`, `git remote [-v] get-url ...`, `git remote [-v] show ...`."""
    i = 0
    while i < len(args) and args[i] in ("-v", "--verbose"):
        i += 1
    if i == len(args):
        return True
    sub, rest = args[i], args[i + 1:]
    allowed = {"get-url": {"--push", "--all"}, "show": {"-n"}}.get(sub)
    if allowed is None:
        return False  # add, remove, rename, set-url, prune, update, ...
    return all(w in allowed or not w.startswith("-") for w in rest)


def git_config_safe(args: list) -> bool:
    """Only the read actions --get, --get-all, --get-regexp and --list/-l."""
    action, i = False, 0
    while i < len(args):
        w = args[i]
        if w in CONFIG_ACTIONS:
            action = True
        elif w in CONFIG_VALUE:
            i += 1  # the next word is this option's value
        elif w.startswith("--") and w.split("=", 1)[0] in CONFIG_VALUE and "=" in w:
            pass
        elif w in CONFIG_BOOL:
            pass
        elif w.startswith("-"):
            return False  # --unset, --add, --edit, --replace-all, abbreviations, ...
        i += 1
    return action


def git_tag_safe(args: list) -> bool:
    """Bare `git tag`, or listing with -l/--list and patterns."""
    listing, positional = False, False
    for w in args:
        if w in BRANCH_LIST_VALUE:  # --contains X, --points-at X, ...: list mode, X a commit or pattern
            listing = True
        elif w in TAG_BOOL or re.match(r"^-n[0-9]+$", w):
            listing = listing or w in ("-l", "--list")
        elif w.startswith("--") and "=" in w and w.split("=", 1)[0] in TAG_VALUE_EQ:
            pass
        elif w.startswith("-"):
            return False  # -a, -d, -f, -m, -s, -v, ...
        else:
            positional = True
    return listing or not positional  # `git tag NAME` creates a tag


def git_reflog_safe(args: list) -> bool:
    """Bare `git reflog`, `git reflog show ...`, or options only (also show)."""
    if not args:
        return True
    if args[0] == "show":
        return log_opts_safe(args[1:])
    return args[0].startswith("-") and log_opts_safe(args)


def git_worktree_safe(args: list) -> bool:
    return (bool(args) and args[0] == "list"
            and all(w in ("-v", "--verbose", "--porcelain", "-z")
                    or w.startswith("--expire=") for w in args[1:]))


def gh_api_safe(args: list) -> bool:
    for w in args:
        if w.strip("/") == "graphql" or w.endswith("/graphql"):
            return False  # GraphQL can mutate
        if long_hit(w, {"--method", "--field", "--raw-field", "--input"}):
            return False
        if cluster_has(w, "XfF", "Hpqt"):
            return False
    return True


GIT_SPECIAL = {"branch": git_branch_safe, "remote": git_remote_safe,
               "config": git_config_safe, "tag": git_tag_safe,
               "reflog": git_reflog_safe, "worktree": git_worktree_safe,
               "stash": lambda a: bool(a) and a[0] in ("list", "show") and log_opts_safe(a[1:])}


def orca_safe(args: list) -> bool:
    """The words before the first option are a listed read, with exactly one
    operand where it takes one; an option before the subcommand is refused."""
    if any(ch in w for w in args for ch in "*?["):
        return False  # a glob: the shell may expand it into --offer or more operands
    k = next((i for i, w in enumerate(args) if w.startswith("-")), len(args))
    if " ".join(args[:k]) not in SAFE_SUB["orca"] - ORCA_OPERAND \
            and not (k and " ".join(args[:k - 1]) in ORCA_OPERAND):
        return False
    return not any(long_hit(w, {"--offer"}) for w in args[k:])  # shows a Connect card


def sub_is_safe(cmd: str, args: list) -> bool:
    if cmd == "orca":
        return orca_safe(args)
    pos, i, need = [], 0, (2 if cmd == "gh" else 1)
    while i < len(args) and len(pos) < need:
        w = args[i]
        if w.startswith("-"):
            name = w.split("=", 1)[0]
            if w in GLOBAL_VALUE[cmd]:
                i += 2
            elif "=" in w and (cmd == "kubectl" or name in GLOBAL_VALUE[cmd]):
                i += 1
            elif w in GLOBAL_BOOL[cmd]:
                i += 1
            else:
                return False  # git -c/--config-env/--exec-path=, unknown globals
            continue
        pos.append(w)
        if cmd == "gh" and len(pos) == 1 and w in ("api", "search"):
            need = 1
        i += 1
    if len(pos) < need:
        return False
    after = args[i:]
    if cmd == "kubectl":
        if pos[0] in KUBECTL_READ_PAIRS:  # rollout restart, config use-context, ... change
            return after[:1] != [] and after[0] in KUBECTL_READ_PAIRS[pos[0]]
        return pos[0] in SAFE_SUB["kubectl"]
    if cmd == "gh":
        if pos[0] == "api":
            return gh_api_safe(after)
        if pos == ["auth", "status"] and any(long_hit(w, {"--show-token"}) or cluster_has(w, "t", "h")
                                             for w in after):
            return False  # -t/--show-token prints the token
        return pos[0] == "search" or " ".join(pos) in SAFE_SUB["gh"]
    sub = pos[0]  # git
    if sub in GIT_SPECIAL:
        return GIT_SPECIAL[sub](after)
    if sub not in SAFE_SUB["git"]:
        return False
    if not log_opts_safe(after):
        return False
    if sub == "grep" and any(long_hit(w, {"--open-files-in-pager"})
                             or cluster_has(w, "O", "efABCm") for w in after):
        return False
    if sub == "ls-remote" and any(long_hit(w, {"--upload-pack", "--exec"}) for w in after):
        return False  # --upload-pack and its alias --exec run a program
    return True


def simple_cmd_safe(cmd: str, args: list) -> bool:
    if cmd == "env":
        return not args
    if cmd == "base64":  # macOS: -o/--output FILE writes a file
        return not any(long_hit(w, {"--output"}) or cluster_has(w, "o", "biw") for w in args)
    if cmd == "hostname":  # `hostname NAME` sets the host name
        return all(w.startswith("-") for w in args)
    if cmd == "printf":  # `printf -v VAR` assigns a shell variable
        return not (args and args[0].startswith("-v"))
    if cmd == "sort":
        return not any(long_hit(w, {"--output", "--compress-program"})
                       or cluster_has(w, "o", "ktTS") for w in args)
    if cmd == "tree":  # -o writes a file; -R writes 00Tree.html per directory
        return not any(long_hit(w, {"--output"}) or cluster_has(w, "oR") for w in args)
    if cmd == "rg":
        return not any(long_hit(w, {"--pre", "--hostname-bin"}) for w in args)
    if cmd == "file":  # -C compiles a magic file into the current directory
        return not any(long_hit(w, {"--compile"}) or cluster_has(w, "C", "eFfmP")
                       for w in args)
    if cmd == "uniq":  # a second positional is an output file
        pos, skip = [], False
        for w in args:
            if skip:
                skip = False
                continue
            c = short_cluster(w)
            if c is not None:
                skip = c[-1] in "fsw" and not any(ch.isdigit() for ch in c)
            elif w.startswith("--"):
                skip = "=" not in w and long_hit(w, {"--skip-fields", "--skip-chars", "--check-chars"})
            else:
                pos.append(w)
        return len(pos) < 2
    if cmd == "date":  # -s/--set or a non-+ operand without -j sets the clock
        has_j, pos, i = False, [], 0
        while i < len(args):
            w = args[i]
            c = short_cluster(w)
            if w.startswith("--"):
                if long_hit(w, {"--set"}):
                    return False
            elif c:
                for k, ch in enumerate(c):
                    if ch == "s":
                        return False
                    has_j = has_j or ch == "j"
                    if ch in "rvfdz":
                        if k == len(c) - 1:
                            i += 1  # value is the next word
                        break
            else:
                pos.append(w)
            i += 1
        return has_j or all(p.startswith("+") for p in pos)
    return True


# curl as a read (decision 2, 10 Dec 2026): a GET or HEAD of a literal http(s)
# URL that writes no file and reads no file. An allowlist: any option not named
# here exactly (an abbreviation, `--opt=value`, `--no-...`, `--`) is refused.
# curl reads ~/.curlrc first; the master may not write a .curlrc (config_file).
CURL_BOOL_SHORT = set("sSLfiIvN46#qGg")
CURL_BOOL_LONG = {
    "--silent", "--show-error", "--location", "--fail", "--fail-with-body", "--fail-early",
    "--include", "--show-headers", "--head", "--verbose", "--no-buffer", "--ipv4", "--ipv6",
    "--progress-bar", "--no-progress-meter", "--disable", "--get", "--globoff",
    "--compressed", "--http1.0", "--http1.1", "--http2", "--http2-prior-knowledge",
    "--retry-connrefused", "--retry-all-errors", "--no-keepalive", "--tcp-nodelay",
    "--path-as-is",
}
_CURL_NUMBER = re.compile(r"[0-9]+(\.[0-9]+)?[kKmMgG]?")
_CURL_TEXT = re.compile(r"[^@$`\\\x00-\x1f\x7f][^$`\x00-\x1f\x7f]*")  # no @file, no $, no control chars
# Header names and URL query keys that carry a credential: never in argv.
_CURL_SECRET = re.compile(r"auth|cookie|token|key|secret|session|passw|credential|signature|jwt|bearer",
                          re.I)
_CURL_URL = re.compile(r"https?://[^\s{}\[\]\\$`@/?#]+(/[^\s{}\[\]\\$`]*)?")


def curl_url_ok(u: str) -> bool:
    """A literal http or https URL: no user:password@, no globbing ({}, []), no
    query key that names a credential (?token=, ?api_key=)."""
    if not _CURL_URL.fullmatch(u):
        return False
    query = u.split("#", 1)[0].partition("?")[2]
    return not any(_CURL_SECRET.search(kv.split("=", 1)[0]) for kv in query.split("&") if kv)


def curl_header_ok(h: str) -> bool:
    """`Name: value` or `Name;` with a plain name that does not name a
    credential, and a value with no $ and no Bearer/Basic/Token scheme."""
    m = re.fullmatch(r"([A-Za-z0-9-]+)\s*([:;])(.*)", h, re.S)
    return bool(m) and _CURL_TEXT.fullmatch(h) is not None and not _CURL_SECRET.search(m.group(1)) \
        and not re.match(r"\s*(bearer|basic|token|digest|negotiate)\b", m.group(3), re.I)


CURL_READ_VALUE = {  # option -> check of its value
    "-m": _CURL_NUMBER.fullmatch, "--max-time": _CURL_NUMBER.fullmatch,
    "--connect-timeout": _CURL_NUMBER.fullmatch, "--retry": _CURL_NUMBER.fullmatch,
    "--retry-delay": _CURL_NUMBER.fullmatch, "--retry-max-time": _CURL_NUMBER.fullmatch,
    "--max-redirs": _CURL_NUMBER.fullmatch, "--max-filesize": _CURL_NUMBER.fullmatch,
    "--limit-rate": _CURL_NUMBER.fullmatch, "-Y": _CURL_NUMBER.fullmatch,
    "--speed-limit": _CURL_NUMBER.fullmatch, "-y": _CURL_NUMBER.fullmatch,
    "--speed-time": _CURL_NUMBER.fullmatch,
    "-w": lambda v: bool(_CURL_TEXT.fullmatch(v)) and "%output" not in v.lower(),
    "--write-out": lambda v: bool(_CURL_TEXT.fullmatch(v)) and "%output" not in v.lower(),
    "-H": curl_header_ok, "--header": curl_header_ok,
    "-A": _CURL_TEXT.fullmatch, "--user-agent": _CURL_TEXT.fullmatch,
    "-e": curl_url_ok, "--referer": curl_url_ok,
    "-r": re.compile(r"[0-9,-]+").fullmatch, "--range": re.compile(r"[0-9,-]+").fullmatch,
    "-o": lambda v: v == "/dev/null", "--output": lambda v: v == "/dev/null",
    "-D": lambda v: v in ("/dev/null", "-"), "--dump-header": lambda v: v in ("/dev/null", "-"),
    "-X": lambda v: v in ("GET", "HEAD"), "--request": lambda v: v in ("GET", "HEAD"),
    "--url": curl_url_ok,
}


def curl_read(args: list) -> bool:
    """curl that only reads: every option on the lists above (short options may be
    clustered, `-sSLo /dev/null`, `-m10`), and at least one URL, every positional
    word a URL that curl_url_ok accepts; or `curl --version`."""
    if args in (["--version"], ["-V"]):
        return True
    urls, i = 0, 0
    while i < len(args):
        w = args[i]
        i += 1
        if w[:2] == "--":
            if w in CURL_BOOL_LONG:
                continue
            if w not in CURL_READ_VALUE or i == len(args) or not CURL_READ_VALUE[w](args[i]):
                return False  # unknown, abbreviated, `--opt=value`, `--no-x`, `--`
            urls += w == "--url"
            i += 1
        elif w[:1] == "-" and len(w) > 1:
            for k, ch in enumerate(w[1:]):
                if ch in CURL_BOOL_SHORT:
                    continue
                o = "-" + ch
                if o not in CURL_READ_VALUE:
                    return False  # -k, -d, -F, -T, -O, -K, -x, -u, -b, -c, -E, -n, ...
                v = w[k + 2:]
                if not v:
                    if i == len(args):
                        return False
                    v, i = args[i], i + 1
                if not CURL_READ_VALUE[o](v):
                    return False
                break
        elif curl_url_ok(w):
            urls += 1
        else:
            return False  # not a URL: file:, ftp:, a bare host, `-`, a glob
    return urls > 0


def arith_args_safe(cmd: str, args: list) -> bool:
    """zsh arithmetic in printf, test and [ can run $( ) inside a subscript."""
    if any(_ARITH_INJECT.search(w) for w in args):
        return False
    if cmd in ("test", "[") and "-v" in args:
        return False  # -v evaluates an array subscript in bash and zsh
    if cmd in ("test", "["):
        for k, w in enumerate(args):
            if w in _TEST_ARITH_OPS or w in _TEST_ARITH_UNARY:
                around = args[k + 1:k + 2] if w in _TEST_ARITH_UNARY else \
                    args[k - 1:k] + args[k + 1:k + 2]
                for x in around:
                    if x != "]" and not _PLAIN_OPERAND.match(x):
                        return False  # an arithmetic operand that is not a number or name
    if cmd == "printf" and args[:1] == ["--"]:
        args = args[1:]
    if cmd == "printf" and args and not printf_format_safe(args[0]):
        if any(ch in w for w in args[1:] for ch in "[=(") or \
                any("++" in w or "--" in w for w in args[1:]):
            return False  # assignment, subscript or call in an arithmetic argument
    return True


def segment_is_safe(words: list) -> bool:
    """words: one simple command, already tokenised with quotes removed."""
    i = 0
    while i < len(words) and ASSIGN.match(words[i]):
        if not SAFE_ENV.match(words[i]):
            return False  # GIT_*, PAGER, LD_*, RIPGREP_CONFIG_PATH, ... change behaviour
        i += 1
    had_assign, words = i > 0, words[i:]
    if not words:
        return not had_assign  # bare assignment sets a shell variable
    if "$" in words[0]:
        return False  # the command name comes from a variable
    if "/" in words[0] and words[0].rsplit("/", 1)[0] not in SYSTEM_DIRS:
        return False  # ./cat or /tmp/x/git runs an arbitrary program
    cmd = words[0].rsplit("/", 1)[-1]
    args = words[1:]
    if cmd in VERSION_ARGS and len(args) == 1 and args[0] in VERSION_ARGS[cmd]:
        return True
    if cmd in ARITH_BUILTINS and not arith_args_safe(cmd, args):
        return False
    if cmd == "uniq" and any(ch in w for w in args if not w.startswith("-") for ch in "*?["):
        return False  # a glob can match two files, and uniq writes the second
    if cmd in SAFE_CMDS:
        return simple_cmd_safe(cmd, args)
    if cmd in ("break", "continue"):
        return len(args) <= 1 and all(w.isdigit() for w in args)
    if cmd == "command":  # only `command -v NAME...` / `command -V NAME...`
        return (len(args) >= 2 and args[0] in ("-v", "-V")
                and not any(w.startswith("-") for w in args[1:]))
    if cmd == "find":
        return not any(FIND_WRITE.match(w) for w in args)
    if cmd == "sed":  # only `sed -n N[,M]p [FILE...]`
        return (len(args) >= 2 and args[0] == "-n" and bool(SED_RANGE.match(args[1]))
                and not any(w.startswith("-") for w in args[2:]))
    if cmd in SAFE_SUB:
        return sub_is_safe(cmd, args)
    if cmd == "curl":
        return curl_read(args)
    return False


# Local changes the master may make itself. Each spec is "BOOL OPTIONS|VALUE
# OPTIONS": an allowlist, so any other option (and any abbreviation) denies.
GIT_CHANGE = {  # each also takes -q --quiet -v --verbose
    "add": "-A --all -u --update|",
    "commit": "-a --all -s --signoff --allow-empty --allow-empty-message|-m --message",
    "switch": "-d --detach -t --track --no-track|-c --create",
    "checkout": "--detach -t --track --no-track|-b",
    "branch": "-d --delete -m --move -c --copy -t --track --no-track --unset-upstream|-u --set-upstream-to",
    "fetch": "--all -p --prune --tags --no-tags --dry-run|--depth",
    "pull": "--ff-only --ff --no-ff --no-rebase -p --prune --tags --no-tags|--depth",
    "merge": "--ff-only --stat -n --no-stat|",
    "push": "-u --set-upstream -n --dry-run|",  # no --tags/--follow-tags: tag pushes are releases
    "restore": "-W --worktree -S --staged|-s --source",
    "mv": "-n --dry-run -k -f --force|",
    "tag": "-a --annotate|-m --message",
    "stash push": "-u --include-untracked -k --keep-index|-m --message",
    "stash apply": "--index|",
    "worktree add": "--detach|-b",
}
_GH_BODY = " -b --body -F --body-file"
_GH_EDIT = " -t --title --add-assignee --remove-assignee --add-label --remove-label" + _GH_BODY
GH_CHANGE = {
    "pr create": "-d --draft -f --fill --dry-run|-t --title -B --base -H --head -a --assignee"
                 " -l --label -r --reviewer" + _GH_BODY,
    "pr edit": "|-B --base --add-reviewer --remove-reviewer" + _GH_EDIT,
    "pr ready": "--undo|", "pr comment": "--edit-last|" + _GH_BODY,
    "pr review": "-c --comment -r --request-changes|" + _GH_BODY,  # no -a/--approve: delegated
    "pr merge": "-s --squash -m --merge -r --rebase -d --delete-branch --auto --disable-auto|"
                "-t --subject --match-head-commit" + _GH_BODY,
    "pr checkout": "--detach|-b --branch", "pr close": "-d --delete-branch|-c --comment",
    "pr reopen": "|-c --comment", "issue comment": "--edit-last|" + _GH_BODY,
    "issue create": "|-t --title -a --assignee -l --label" + _GH_BODY,
    "issue edit": "|" + _GH_EDIT, "issue close": "|-c --comment -r --reason",
    "run rerun": "--failed -d --debug|-j --job", "run cancel": "|",
}
_JS = "--frozen-lockfile --no-audit --no-fund --silent -s --ignore-scripts|"
# Test and build runners: command -> {subcommand: spec}.
RUNNERS = {
    "npm": dict.fromkeys(("test", "run", "install", "ci", "lint", "build", "typecheck"), _JS),
    "pytest": {"": "-x -q -v -s -l --lf --ff --sw --co|-k -m -n --maxfail --tb --durations -r"},
    "make": {"": "-k -s --silent --keep-going|"},
}
MAKE_TARGETS = {"test", "lint", "build", "check", "fmt", "typecheck"}
for _r in ("pnpm",):  # bun and yarn run a program when no script has the name
    RUNNERS[_r] = RUNNERS["npm"]
# `orca bot suggest`: one suggestion in the owner's own Orca app.
ORCA_SUGGEST = "--json|--title --why --ask --link"
FILE_CHANGE = {"mkdir": "-p -v --parents --verbose|", "touch": "-a -c -m|",
               "cp": "-r -R -p -a -f -i -n -v -L -P -H|", "mv": "-f -i -n -v|", "rm": "-i -v|"}
# A path outside the working directory (absolute, ~, =cmd, .., $, a glob or a
# pathspec magic); absolute paths are allowed under /tmp only.
_BAD_PATH = re.compile(r"^-?$|^['\"]?[~=:/]|[=:]['\"]?[/~]|[$*?[]|(^|[/=:])\.\.($|[/=:])")
# A ref name a push may use: ASCII, no component starting with "." (git
# forbids those; a reftable HEAD reads refs/heads/.invalid), or @.
_REF = re.compile(r"(?!(.*/)?\.)[\w./-]+|@", re.A)
# A push destination that is main, or a ref that is not a branch or a tag.
_MAIN = re.compile(r"((refs/)?heads/)?(main|master)|refs/(?!heads/|tags/).*", re.I)
# A refspec side that names a tag (git resolves `tags/x` to refs/tags/x).
_TAG_REF = re.compile(r"(refs/)?tags/.*", re.I)
# fetch/pull from a configured remote only (review F4): no `:`, `/` or `\`,
# so no URL, scp-style address, `ext::` command or path; no leading `.`
# (`.` and `..` are paths).
_REMOTE_NAME = re.compile(r"(?!\.)[A-Za-z0-9._-]+")


# An absolute folder for `git -C DIR fetch` and `cd DIR && git fetch` (decision
# 4, 10 Dec 2026): literal, no `..`, no `.git` component, not /dev or /proc.
_ABS_DIR = re.compile(r"/[^\x00-\x1f$`*?\[\]~\\]*")


def abs_dir_ok(p: str) -> bool:
    return bool(_ABS_DIR.fullmatch(p)) and ".." not in p.split("/") and not git_dir_in(p) \
        and not re.match(r"/(private/)?(dev|proc)(/|$)", p)


def path_ok(p: str) -> bool:
    if p[:1] != "/":
        return not _BAD_PATH.search(p)
    return write_target_ok(p, {}, False)  # no /dev path: /dev/stdin reads what is piped in


def literal(v) -> bool:
    """An unquoted word of plain characters: what the merge-guard hook reads is
    what gh receives (a repository or pull request)."""
    return getattr(v, "plain", 0) and bool(re.fullmatch(r"[\w./:@#][\w./:@#-]*", v, re.A))


def real(p) -> str:
    """The resolved, lower-cased path with a trailing slash (macOS file names
    ignore case), for prefix tests. On Windows the separators become `/`, so
    the `.git` and budget-directory tests read Windows paths too."""
    r = os.path.realpath(os.path.expanduser(str(p))).lower()
    if os.sep == "\\":
        r = r.replace("\\", "/")
    return r + "/"


# Git configuration and Claude Code settings, hook, plugin and MCP files. The
# master may not write them with its file tools, nor with cp, mv, rm, touch,
# mkdir or `git mv`: a line there runs a program later (core.fsmonitor in
# ~/.gitconfig runs on the next `git status`; a hook, a status line or an MCP
# server runs in the next session) or undoes the managed environment (a
# settings `env` with GIT_CONFIG_PARAMETERS). Paths are compared lower-cased,
# with `/` separators and a trailing `/` (see _canon).
WINDOWS = os.name == "nt" or sys.platform.startswith(("win", "cygwin", "msys"))
# Names refused at any depth: project settings load from the project folder
# and its parents, and a project's .mcp.json from its folder.
_EXTRA_CONFIG_DIRS = ()  # additional hook directories supplied by a host adapter
_CONFIG_END = (
    "/.claude/settings.json/", "/.claude/settings.local.json/",  # user and project settings
    "/.mcp.json/",  # project MCP servers (the exact name: .mcp.json.example is fine)
    "/com.anthropic.claudecode.plist/",  # macOS managed preferences domain (a unique name)
    "/.curlrc/", "/_curlrc/",  # curl reads it first (output, upload, proxy): curl_read trusts it
)
_CONFIG_IN = ("/.claude/plugins/", "/.claude/hooks/", "/.claude/tools/")  # inside one of these, at any depth
# Absolute locations only: system git config and the managed-settings folders
# on macOS, Linux and Windows (any drive). The home-directory files (~/.gitconfig*,
# ~/.config/git/config, ~/.claude.json, the managed-settings caches) and the
# env-named ones come from config_concrete.
_CONFIG_ABS = re.compile(
    r"^/(private/)?etc/(gitconfig/$|claude-code/)"
    r"|^/usr/(local/)?etc/gitconfig/$|^/opt/homebrew/etc/gitconfig/$|^/home/linuxbrew/\.linuxbrew/etc/gitconfig/$"
    r"|^/library/developer/commandlinetools/usr/share/git-core/gitconfig/$"
    r"|^/applications/xcode[^/]*\.app/contents/developer/usr/share/git-core/gitconfig/$"
    r"|^/library/application support/claudecode/"
    r"|^/[a-z]:/program files( \(x86\))?/git/((mingw(32|64)|usr)/)?etc/gitconfig/$"
    r"|^/[a-z]:/programdata/git/config/$|^/[a-z]:/program files/claudecode/")
# Keys of a settings file whose string value is a command Claude Code runs.
_HELPER_KEYS = ("apiKeyHelper", "awsAuthRefresh", "awsCredentialExport", "otelHeadersHelper",
                "gcpAuthRefresh")
_SYSTEM_GITCONFIG = (
    "/etc/gitconfig", "/opt/homebrew/etc/gitconfig", "/usr/local/etc/gitconfig",
    "/Library/Developer/CommandLineTools/usr/share/git-core/gitconfig",
    "/Applications/Xcode.app/Contents/Developer/usr/share/git-core/gitconfig",
    "C:\\Program Files\\Git\\etc\\gitconfig", "C:\\ProgramData\\Git\\config",
)
_MANAGED_DIR = ("C:\\Program Files\\ClaudeCode" if WINDOWS else "/Library/Application Support/ClaudeCode"
                if sys.platform == "darwin" else "/etc/claude-code")
_config_cache = {}


# Windows 8.3 short names of these files and folders (`.claude` is CLAUDE~1,
# `.gitconfig` GITCON~1, `settings.json` SETTIN~1.JSO): refused wherever they
# appear, to be safe, since the long name they stand for is not known here.
_CONFIG_SHORT = re.compile(r"/(claude~\d+|gitcon~\d+|(mcp|claude|settin|remote|policy|manage)~\d+\.jso"
                           r"|config~\d+/git)/")


def git_dir_in(path) -> bool:
    """A `.git` folder in the path (`/`, `\\` or `=` separated), also as Windows
    reads one: a drive prefix, trailing dots and spaces and a `:stream` suffix
    dropped (`.git.`, `.git::$DATA`), and an 8.3 short name like `GIT~1`."""
    for x in re.split(r"[/\\=]", str(path)):
        x = re.sub(r"^[A-Za-z]:(?=.)", "", x).split(":", 1)[0].rstrip(". ").lower()
        if x == ".git" or re.fullmatch(r"git~[0-9]+", x):
            return True
    return False


def _canon(p: str) -> str:
    """Lower case, `/` separators, a leading and a trailing `/`. On Windows a
    name loses trailing dots and spaces and anything from a `:` (Windows does
    the same: `settings.json.` and `settings.json::$DATA` are that file)."""
    if WINDOWS:
        parts = p.replace("\\", "/").split("/")
        p = "/".join(parts[:1] + [x.split(":", 1)[0].rstrip(". ") or x for x in parts[1:]])
    p = p.lower().rstrip("/")
    return ("" if p.startswith("/") else "/") + p + "/"


def _path_forms(p, cwd=None) -> set:
    """The path as written (`~` expanded, made absolute against cwd, `..` and
    `.` removed) and, on the platform it names, with symlinks resolved: both
    after that text clean-up and the way the system walks it (a `..` after a
    linked folder leaves the link's target, not the link)."""
    key = ("forms", str(p), str(cwd), WINDOWS)  # once per path in one hook run
    if key in _config_cache:
        return _config_cache[key]
    mod = ntpath if WINDOWS else posixpath
    p = mod.expanduser(str(p))
    if cwd:
        p = mod.join(str(cwd), p)
    n = mod.normpath(p)
    forms = _config_cache[key] = {_canon(n)}
    if WINDOWS == (os.name == "nt"):
        for x in {n, p}:
            try:
                forms.add(_canon(os.path.realpath(x)))
            except (OSError, ValueError):
                pass
    return forms


def _git_value(v: str) -> str:
    out, quoted, i = "", False, 0
    while i < len(v):
        c = v[i]
        if c == '"':
            quoted = not quoted
        elif c == "\\" and i + 1 < len(v):
            i += 1
            out += {"n": "\n", "t": "\t"}.get(v[i], v[i])
        elif c in ";#" and not quoted:
            break
        else:
            out += c
        i += 1
    return out.strip()


CONFIG_READ_MAX = 1 << 20  # a git config or settings file larger than this is not read
CONFIG_SCAN_SECONDS = 0.25  # time for the include and settings scan of one hook run


def _read_capped(path: str) -> str:
    """The text of a small file; "" when it is missing, unreadable or larger
    than CONFIG_READ_MAX (then it adds nothing: no includes, no scripts)."""
    try:
        with open(path, "rb") as f:
            data = f.read(CONFIG_READ_MAX + 1)
    except (OSError, ValueError):
        return ""
    return "" if len(data) > CONFIG_READ_MAX else data.decode("utf-8", errors="replace")


def _git_includes(path: str) -> list:
    """The include.path and includeIf.*.path values of one git config file,
    resolved as git does (`~`, and relative to the including file)."""
    found, section = [], ""
    for line in _read_capped(path).splitlines():
        s = line.strip()
        if s.startswith("["):
            m = re.match(r'\[\s*([A-Za-z0-9.-]+)\s*("(?:[^"\\]|\\.)*")?\s*\]', s)
            section, s = (m.group(1).lower(), s[m.end():].strip()) if m else ("", "")
        m = re.match(r"path\s*=(.*)", s, re.I)
        if m and section.startswith("include"):
            v = _git_value(m.group(1))
            if v:
                v = os.path.expanduser(v)
                found.append(v if os.path.isabs(v) else os.path.join(os.path.dirname(path), v))
    return found


def _repo_git_configs(cwd) -> list:
    """The config files of the repository at cwd (for their include targets);
    the last item is the folder that holds `.git` (the repository root)."""
    d = os.path.abspath(cwd)
    while True:
        g = os.path.join(d, ".git")
        if os.path.isfile(g):
            with open(g, encoding="utf-8", errors="replace") as f:
                g = os.path.join(d, f.read().split("gitdir:", 1)[-1].strip())
        if os.path.isdir(g):
            out = [os.path.join(g, "config"), os.path.join(g, "config.worktree")]
            if os.path.isfile(os.path.join(g, "commondir")):
                with open(os.path.join(g, "commondir"), encoding="utf-8", errors="replace") as f:
                    out.append(os.path.join(g, f.read().strip(), "config"))
            return out + [d]
        if os.path.dirname(d) == d:
            return []
        d = os.path.dirname(d)


def _strings_under(v, keys, out: list) -> None:
    if isinstance(v, dict):
        for k, x in v.items():
            if k in keys and isinstance(x, str):
                out.append(x)
            elif k == "args" and isinstance(x, list):
                out.extend(a for a in x if isinstance(a, str))
            else:
                _strings_under(x, keys, out)
    elif isinstance(v, list):
        for x in v:
            _strings_under(x, keys, out)


def _command_paths(command: str, env: dict, project) -> list:
    """Absolute paths named in a hook or helper command: the scripts it runs."""
    words = command.split()
    try:
        words += shlex.split(command)
    except ValueError:
        pass
    out = []
    for w in words:
        w = w.strip("\"'")
        for name, value in env.items():
            if value:
                w = re.sub(r"\$(\{%s\}|%s(?![A-Za-z0-9_]))|%%%s%%" % (name, name, name),
                           lambda _: value.replace("\\", "/"), w)
        if w[:1] == "~":
            w = os.path.expanduser(w)
        if "$" in w or "%" in w or w[:1] == "-" or not re.search(r"[/\\]", w):
            continue
        if w[:1] in "/\\" or re.match(r"[A-Za-z]:[/\\]", w):
            out.append(w)
        elif project:
            out.append(os.path.join(project, w))
    return out


def config_concrete(cwd=None):
    """(file forms, folder forms) of the configuration files this machine and
    this session name: environment overrides (CLAUDE_CONFIG_DIR,
    XDG_CONFIG_HOME, GIT_CONFIG_GLOBAL, GIT_CONFIG_SYSTEM), the targets of git
    includes, and the scripts that settings hooks and helpers run. Each part is
    best effort: what cannot be read adds nothing."""
    key = ("concrete", str(cwd), WINDOWS)
    if key in _config_cache:
        return _config_cache[key]
    mod = ntpath if WINDOWS else posixpath
    home = mod.expanduser("~")
    homes = [h for h in {home, os.environ.get("HOME"), os.environ.get("USERPROFILE")} if h]
    ccd = os.environ.get("CLAUDE_CONFIG_DIR") or mod.join(home, ".claude")
    xdg = os.environ.get("XDG_CONFIG_HOME") or mod.join(home, ".config")
    caches = ("settings.json", "settings.local.json", "remote-settings.json",
              "remote-settings-consent.json", "policy-limits.json")
    files = [mod.join(h, n) for h in homes for n in (".gitconfig", ".claude.json")]
    files += [mod.join(h, ".config", "git", "config") for h in homes]
    files += [mod.join(xdg, "git", "config"), mod.join(ccd, ".claude.json")]
    files += [mod.join(xdg, "curlrc")] + [mod.join(h, ".config", "curlrc") for h in homes]
    files += [mod.join(d, n) for d in {ccd, mod.join(home, ".claude")} for n in caches]
    files += [os.environ[v] for v in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM") if os.environ.get(v)]
    git_files = [mod.join(h, ".gitconfig") for h in homes] + [mod.join(xdg, "git", "config")]
    git_files += [os.environ[v] for v in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM") if os.environ.get(v)]
    system = list(_SYSTEM_GITCONFIG)
    for d in os.environ.get("PATH", "").split(os.pathsep):  # $(prefix)/etc/gitconfig of the git on PATH
        g = os.path.join(d, "git.exe" if os.name == "nt" else "git")
        if d and os.path.isfile(g):
            for x in {g, os.path.realpath(g)}:
                prefix = os.path.dirname(os.path.dirname(x))
                system += [os.path.join(prefix, "etc", "gitconfig"),
                           os.path.join(prefix, "mingw64", "etc", "gitconfig")]
            break
    files += system
    extra_env = [p.strip() for p in os.environ.get("DRNO_PROTECTED_PATHS", "").split(os.pathsep) if p.strip()]
    dirs = [mod.join(ccd, "plugins"), mod.join(ccd, "hooks"), mod.join(ccd, "tools"),
            _MANAGED_DIR, *_EXTRA_CONFIG_DIRS, *extra_env]
    projects = []
    if cwd:
        projects.append(str(cwd))
        try:
            top = _repo_git_configs(cwd)[-1]
            if top not in projects and os.path.isdir(top):
                projects.append(top)
        except Exception:
            pass
    # git: include targets, read from every git config file git would read here
    # (git config files only; capped in size, count and time: past a cap, no more)
    queue = git_files + system
    try:
        queue += _repo_git_configs(cwd)[:-1] if cwd else []
    except Exception:
        pass
    seen, deadline = set(), time.monotonic() + CONFIG_SCAN_SECONDS
    while queue and len(seen) < 64 and time.monotonic() < deadline:
        f = queue.pop(0)
        if f in seen:
            continue
        seen.add(f)
        try:
            inc = _git_includes(f)
        except Exception:
            continue
        files += inc
        queue += inc
    # Claude Code: scripts named by hooks, the status line, file suggestions and helpers
    settings = [os.path.join(ccd, n) for n in ("settings.json", "settings.local.json", "remote-settings.json")]
    settings += [os.path.join(p, ".claude", n) for p in projects for n in ("settings.json", "settings.local.json")]
    settings.append(os.path.join(_MANAGED_DIR, "managed-settings.json"))
    try:
        d = os.path.join(_MANAGED_DIR, "managed-settings.d")
        settings += [os.path.join(d, n) for n in sorted(os.listdir(d)) if n.endswith(".json")]
    except OSError:
        pass
    env = {"HOME": home, "USERPROFILE": os.environ.get("USERPROFILE") or home,
           "CLAUDE_CONFIG_DIR": ccd, "CLAUDE_PROJECT_DIR": projects[0] if projects else ""}
    for s in settings:
        if time.monotonic() >= deadline:
            break
        try:
            data = json.loads(_read_capped(s) or "{}")
            commands = []
            _strings_under({k: data[k] for k in ("hooks", "statusLine", "fileSuggestion") if k in data},
                           {"command"}, commands)
            commands += [data[k] for k in _HELPER_KEYS if isinstance(data.get(k), str)]
            for c in commands:
                files += _command_paths(c, env, projects[0] if projects else None)
        except Exception:
            continue
    file_forms = set().union(*(_path_forms(f) for f in files))
    dir_forms = tuple(set().union(*(_path_forms(d) for d in dirs)))
    home_forms = set().union(*(_path_forms(h) for h in homes))
    _config_cache[key] = file_forms, dir_forms, home_forms
    return _config_cache[key]


def config_file(p, cwd=None) -> bool:
    """p (relative paths against cwd) is a git configuration file or a Claude
    Code settings, hook, plugin or MCP file, as written or after symlinks."""
    key = ("file", str(p), str(cwd), WINDOWS)  # once per path in one hook run
    if key not in _config_cache:
        _config_cache[key] = _config_file(p, cwd)
    return _config_cache[key]


def _config_file(p, cwd) -> bool:
    forms = _path_forms(p, cwd)
    if any(f.endswith(_CONFIG_END) or any(d in f for d in _CONFIG_IN) or _CONFIG_ABS.match(f)
           or WINDOWS and _CONFIG_SHORT.search(f) for f in forms):
        return True
    files, dirs, homes = config_concrete(cwd)
    return any(f in files or f.startswith(dirs)
               or f[:f.rstrip("/").rfind("/") + 1] in homes and f.rstrip("/").rsplit("/", 1)[-1].startswith(".gitconfig")
               for f in forms)  # ~/.gitconfig and ~/.gitconfig.local, ...


def config_parent(p, cwd=None) -> bool:
    """p is a folder that holds such a file: moving or removing it moves the file
    (a `.claude` folder anywhere; a folder above a file named in config_concrete)."""
    key = ("parent", str(p), str(cwd), WINDOWS)  # once per path in one hook run
    if key not in _config_cache:
        _config_cache[key] = _config_parent(p, cwd)
    return _config_cache[key]


def _config_parent(p, cwd) -> bool:
    files, dirs, homes = config_concrete(cwd)
    held = files.union(dirs).union(homes)
    return any(f.rstrip("/").rsplit("/", 1)[-1] == ".claude" or _CONFIG_ABS.match(f)
               or any(c != f and c.startswith(f) for c in held) for f in _path_forms(p, cwd))


def _tree_writes_config(src: str, roots: list, cwd=None) -> bool:
    """Copying or moving the folder src to each of roots would create a config
    file (more than 2,000 entries: assume it would)."""
    n, errors = 0, []
    for top, subdirs, names in os.walk(src, onerror=errors.append):
        if errors:
            return True  # a folder that cannot be read: its contents are not known
        for name in subdirs + names:
            n += 1
            if n > 2000:
                return True
            rel = os.path.relpath(os.path.join(top, name), src)
            if any(config_file(os.path.join(r, rel), cwd) for r in roots):
                return True
    return bool(errors)


# Paths that earlier commands of the one being classified write (made or
# filled folders, files, > targets), set by classify_shell before it checks
# each simple command: a folder made or filled there has contents unknown at
# check time.
_written = {"made": [], "redirected": [], "k": 0, "looped": False}


def _fresh(path: str, missing=True) -> bool:
    """An earlier command writes path, a file inside it or a folder that holds
    it (in a loop: any other command; and every > target of the whole
    command); or path is missing at check time and missing is True, or an
    earlier command could have made it."""
    k, looped = _written["k"], _written["looped"]
    if not os.path.lexists(os.path.expanduser(path)):
        return missing or k > 0 or looped
    p = os.path.realpath(os.path.expanduser(path)).lower().rstrip("/\\")
    earlier = list(_written["redirected"])
    for j, ws in enumerate(_written["made"]):
        if j < k or looped and j != k:
            earlier += ws
    return any(p == w or p.startswith(w + "/") or w.startswith(p + "/") for w in earlier)


def segment_writes(words: list, cwd) -> list:
    """The paths one simple command makes or fills: mkdir and touch operands,
    the destination of cp, mv and `git mv` (last operand, or -t DIR)."""
    ws = [w for w in words if not SAFE_ENV.match(w)]
    name = ws[0].rsplit("/", 1)[-1] if ws else ""
    if name == "git" and "mv" in ws:
        name, ws = "mv", ws[ws.index("mv"):]
    if name not in FILE_CHANGE:
        return []
    ops = [w for w in ws[1:] if not w.startswith("-")]
    if name in ("cp", "mv"):
        ops = ops[-1:] + [w[2:] or "" for w in ws if w.startswith("-t")] \
            + [w.partition("=")[2] for w in ws if w.startswith("--target-directory=")]
    elif name not in ("mkdir", "touch"):
        return []
    return [_written_form(w, cwd) for w in ops if w]


def _written_form(w, cwd) -> str:
    key = ("written", str(w), str(cwd))
    if key not in _config_cache:
        p = os.path.join(cwd or "", os.path.expanduser(w))
        try:
            p = os.path.realpath(p)
        except (OSError, ValueError):  # a NUL byte (Python 3.14 raises): no shell passes one
            p = os.path.normpath(p)
        _config_cache[key] = p.lower().rstrip("/\\")
    return _config_cache[key]


def _expand(word, full):
    """The paths an operand names now: a glob operand (an unquoted *, ? or [)
    becomes its matches on disk, sorted as the shell sorts them; [] when it
    matches nothing (the shell then passes it as written)."""
    if not getattr(word, "glob", False):
        return [full(word)]
    try:
        import glob  # only here: importing it costs every hook run about 1 to 5 ms
        return sorted(glob.glob(os.path.expanduser(full(word))))
    except Exception:
        return []


def config_change(cmd: str, args: list, base, cwd=None) -> bool:
    """cp, mv, rm, touch, mkdir (or `git mv`, as mv) whose operands, resolved
    against base, would write, replace, move or remove a config file (cwd: the
    session's, for the files its project names). A glob is expanded now and
    every match checked; a glob destination that matches nothing is refused."""
    ops, target, i, ended = [], None, 0, False
    while i < len(args):  # operands as tmp_operands_only reads them
        w = args[i]
        if ended or not w.startswith("-") or w == "-":
            ops.append(w)
        elif w == "--":
            ended = True
        elif cmd in ("cp", "mv") and ("t" in w and w[1] != "-" or long_hit(w, {"--target-directory"})):
            target = w.partition("=")[2] if w[1] == "-" else w[w.index("t") + 1:]
            if not target and i + 1 < len(args):
                target, i = args[i + 1], i + 1
        elif w in TMP_OPERAND_CMDS.get(cmd, ()):
            i += 1
        i += 1
    full = (lambda w: os.path.join(base, w)) if base else (lambda w: w)
    t_dir = target is not None  # -t DIR: always a folder
    if t_dir:
        targets = _expand(target, full)
        if len(targets) != 1:
            return True  # a -t glob that matches nothing, or several folders
        target = targets[0]
    paths = []
    for w in ops:
        found = _expand(w, full)
        if not found and (cmd in ("touch", "mkdir") or w is ops[-1] and cmd in ("cp", "mv") and not t_dir):
            return True  # a glob destination that matches nothing
        paths += found or [full(w)]
    if cmd in ("cp", "mv") and target is None and len(paths) > 1:
        target, paths = paths[-1], paths[:-1]
    if cmd in ("cp", "mv") and target is not None:
        t = target
        if config_file(t, cwd):
            return True
        # A folder whose contents are not known at check time (made or filled by
        # this same command) could hold .claude/settings.json at any depth:
        # refused for mv and a recursive cp. Into a folder that holds config
        # files (.claude, ~), also any source missing now or ending in / or /.
        deep = cmd == "mv" or any(w[:1] == "-" and w[1:2] != "-" and set(w[1:]) & set("Rra")
                                  or long_hit(w, {"--recursive", "--archive"}) for w in args)
        parent = config_parent(t, cwd)
        for s in paths:
            if parent and (_fresh(s) or s.endswith(("/", "/.", "\\", "\\."))) or deep and _fresh(s, False):
                return True
        t_dir = t_dir or t.endswith(("/", "\\")) or os.path.isdir(os.path.expanduser(t))
        for s in paths:
            into = os.path.join(t, os.path.basename(s.rstrip("/\\")))
            if t_dir and config_file(into, cwd):
                return True
            src = os.path.expanduser(s)
            if os.path.isdir(src) and _tree_writes_config(src, [into, t] if t_dir else [t], cwd):
                return True
        removed = paths if cmd == "mv" else []
    else:
        if any(config_file(w, cwd) for w in paths):
            return True
        removed = paths if cmd in ("rm", "mv") else []
    return any(config_file(w, cwd) or config_parent(w, cwd) for w in removed)


def config_git_mv(args: list, cwd) -> bool:
    """`git [-C DIR]... mv ...` that would move a config file in or out."""
    dirs, i = [], 0
    while i < len(args) and args[i][:1] == "-":
        if args[i] == "-C" and i + 1 < len(args):
            dirs.append(args[i + 1])
            i += 1
        i += 1
    if args[i:i + 1] != ["mv"]:
        return False
    base = os.path.join(cwd or "", *dirs) if cwd or dirs else None
    return config_change("mv", args[i + 1:], base, cwd)


# Checks for option values that name a file or a repository (others: non-empty).
VALUE_CHECKS = {"-F": path_ok, "--body-file": path_ok, "-R": literal, "--repo": literal}


def opt_scan(args: list, spec: str):
    """(positionals, words after `--` or None) when every option is in spec,
    else None. Short options may be clustered (-am) and a value attached
    (-mtext, --message=text); VALUE_CHECKS vets the values."""
    bools, vals = (set(s.split()) for s in spec.split("|"))
    pos, i = [], 0
    while i < len(args):
        w = args[i]
        i += 1
        if w == "--":
            return pos, args[i:]
        if w[:1] != "-" or w == "-":
            pos.append(w)
            continue
        # a cluster's letters one by one; only a value option's letter needs the rest of the word
        opts = [w] if w[1] == "-" else (
            "-" + c + (w[k + 2:] if "-" + c in vals else "") for k, c in enumerate(w[1:]))
        for o in opts:
            name, eq, v = o.partition("=") if o[:2] == "--" else (o[:2], o[2:], o[2:])
            if name in vals:
                if not eq:  # the value is the next word; an option there denies
                    if i == len(args) or args[i][:1] == "-":
                        return None
                    v, i = args[i], i + 1
                if not VALUE_CHECKS.get(name, bool)(v):
                    return None
                break
            if name not in bools or (eq and o[:2] == "--"):
                return None
    return pos, None


def current_branch(cwd, dirs: list) -> str:
    """The branch checked out at cwd/dirs, read from the repository's HEAD file
    (a worktree's .git file points to its own git directory); "" if unknown."""
    try:
        d = os.path.join(cwd, *dirs)
        while os.path.isabs(d):
            g = os.path.join(d, ".git")
            if os.path.isfile(g):
                g = os.path.join(d, open(g).read().split("gitdir:", 1)[1].strip())
            if os.path.isdir(g):
                head = open(os.path.join(g, "HEAD")).read().strip()
                return head[16:] if head.startswith("ref: refs/heads/") else ""
            d = "" if os.path.dirname(d) == d else os.path.dirname(d)
    except Exception:
        pass
    return ""


PACKED_REFS_MAX = 4 << 20  # a larger packed-refs file is not searched: the push is refused


def tag_in_repo(cwd, dirs: list, name: str) -> bool:
    """`refs/tags/NAME` exists in the repository at cwd/dirs, loose or in
    packed-refs (a worktree's tags live in its common directory). Read at
    check time with a bounded read; True when packed-refs is too large to
    search; False when no repository is found. Never raises."""
    try:
        d = os.path.join(cwd, *dirs)
        while os.path.isabs(d):
            g = os.path.join(d, ".git")
            if os.path.isfile(g):
                with open(g, encoding="utf-8", errors="replace") as f:
                    g = os.path.join(d, f.read(4096).split("gitdir:", 1)[1].strip())
            if os.path.isdir(g):
                common = os.path.join(g, "commondir")
                if os.path.isfile(common):
                    with open(common, encoding="utf-8", errors="replace") as f:
                        g = os.path.join(g, f.read(4096).strip())
                if os.path.exists(os.path.join(g, "refs", "tags", *name.split("/"))):
                    return True
                packed = os.path.join(g, "packed-refs")
                if not os.path.isfile(packed):
                    return False
                if os.path.getsize(packed) > PACKED_REFS_MAX:
                    return True
                want = (" refs/tags/" + name).encode()
                with open(packed, "rb") as f:
                    return any(line.rstrip(b"\r\n").endswith(want) for line in f.read(PACKED_REFS_MAX).splitlines())
            d = "" if os.path.dirname(d) == d else os.path.dirname(d)
    except Exception:
        pass
    return False


def tags_made(cmds: list) -> set:
    """The tag names a command creates with `git tag NAME` (any of its simple
    commands); `{""}` for a `git tag` whose name cannot be read."""
    made = set()
    for ws in cmds:
        ws = [w for w in ws if not SAFE_ENV.match(w)]
        if not ws or ws[0].rsplit("/", 1)[-1] != "git":
            continue
        i = 1
        while i < len(ws) and ws[i][:1] == "-":
            i += 2 if ws[i] == "-C" else 1
        if ws[i:i + 1] == ["tag"]:
            r = opt_scan(ws[i + 1:], "-q --quiet -v --verbose " + GIT_CHANGE["tag"])
            pos = r and r[0] + (r[1] or [])
            made.add(pos[0] if pos else "")
    return made


def git_change(args: list, cwd, repo_cwd=None, made=frozenset()) -> bool:
    """repo_cwd: where the repository is (cwd is None when HEAD may change
    before a push); made: tag names `git tag` creates in the same command."""
    dirs, i = [], 0
    while i < len(args) and args[i][:1] == "-":
        if args[i] == "-C" and i + 1 < len(args) and not git_dir_in(args[i + 1]) \
                and (path_ok(args[i + 1]) or abs_dir_ok(args[i + 1])):
            dirs.append(args[i + 1])
            i += 2
        elif args[i] in GLOBAL_BOOL["git"]:
            i += 1
        else:
            return False  # -c, --git-dir, --work-tree, --exec-path, ...
    sub, rest = (args[i:i + 1] or [""])[0], args[i + 1:]
    if sub != "fetch" and not all(map(path_ok, dirs)):
        return False  # an absolute -C DIR outside /tmp: fetch only (decision 4)
    if sub in ("stash", "worktree") and rest:
        sub, rest = sub + " " + rest[0], rest[1:]
    r = sub in GIT_CHANGE and opt_scan(rest, "-q --quiet -v --verbose " + GIT_CHANGE[sub])
    if not r:
        return False
    pos = r[0] + (r[1] or [])
    if not all(path_ok(p) for p in pos) or (sub == "merge" and "--ff-only" not in rest):
        return False
    if sub == "tag":
        return 0 < len(pos) < 3
    if sub in ("fetch", "pull"):  # src:dst would move a local branch
        if pos and not _REMOTE_NAME.fullmatch(pos[0]):
            return False  # review F4: a URL, a path, `ext::...`: only a configured remote's name
        return not any(":" in p or p[0] == "+" for p in pos[1:])
    if sub == "push" and "tag" in pos[1:]:
        return False  # `git push origin tag v1` pushes refs/tags/v1: a release, delegated
    if sub == "push" and not pos[1:] and made:
        return False  # a refspec-less push next to `git tag` (push.followTags): a release
    for ref in pos[1:] or ["HEAD"] if sub == "push" else ():
        src, c, dst = ref.partition(":")
        if _TAG_REF.fullmatch(src) or _TAG_REF.fullmatch(dst):
            return False  # a tag push starts release pipelines: delegated
        if pos[1:] and ("" in made or any(n in made or tag_in_repo(repo_cwd or cwd or "", dirs, n)
                                           for n in {src, dst} - {""})):
            return False  # NAME is a tag (made here, or in the repository): a release
        dst = dst if c else src
        if dst.upper() in ("HEAD", "@"):  # pushes the current branch; x:HEAD makes refs/heads/HEAD
            dst = "" if c else current_branch(cwd, dirs)
        if not all(map(_REF.fullmatch, (src, dst))) or _MAIN.fullmatch(dst) \
                or src.upper().split("/")[-1] == "HEAD" != src:  # main-worktree/HEAD, head
            return False
    return True


def local_change(words: list, cwd=None, moved=False, made=frozenset()) -> bool:
    """One simple command that only makes a local change the master may make
    itself: listed git and gh changes, file commands on paths inside the
    working directory or /tmp, test and build runners, and `orca bot
    suggest`. No $ expansion."""
    i = 0
    while i < len(words) and SAFE_ENV.match(words[i]):
        i += 1
    words = words[i:]
    if not words or any(w.refs or "\0" in w for w in words) \
            or ("/" in words[0] and words[0].rsplit("/", 1)[0] not in SYSTEM_DIRS):
        return False
    cmd, args = words[0].rsplit("/", 1)[-1], words[1:]
    globs, b = [w for w in words if w.glob], real(BUDGET_DIR)
    for w in args if cmd in FILE_CHANGE else ():
        f = real(os.path.join(cwd, w)) if cwd else "-"  # no cwd: cannot be resolved
        if git_dir_in(w) or f.startswith(b) or b.startswith(f):
            return False  # git's own files (HEAD, refs, config), or the change budget's state
    if cmd in FILE_CHANGE and config_change(cmd, args, cwd, cwd):
        return False  # git configuration, Claude Code settings, hooks, plugins, MCP files
    if cmd == "git" and config_git_mv(args, cwd):
        return False
    if cmd in FILE_CHANGE and all(w[:1] == "/" for w in globs) and tmp_operands_only(cmd, args, {}):
        return True  # every path under /tmp: as for Monitor
    if globs:
        return False  # the shell may expand it into other words, options too
    if cmd == "orca":
        r = args[:2] == ["bot", "suggest"] and opt_scan(args[2:], ORCA_SUGGEST)
        return bool(r) and not r[0] and r[1] is None
    if cmd == "git":
        return git_change(args, None if moved else cwd, cwd, made)
    if cmd == "gh":  # and the merge-guard hook must read the repository gh uses
        k = 0
        while args[k:k + 1] in (["-R"], ["--repo"]):
            k += 2
        spec, rest = GH_CHANGE.get(" ".join(args[k:k + 2])), args[:k] + args[k + 2:]
        r = spec and opt_scan(rest, spec + " -R --repo")
        pos, opts = r and r[0] + (r[1] or []), [w for w in rest if w[:1] == "-"]
        repo = "".join(w for w in opts if w[1:2] != "-" and "R" in w or w[:6] == "--repo")  # -sR too
        return bool(r) and not words[0].comment and all(map(literal, words[:1] + args[k:k + 2] + pos)) \
            and all(w.plain for w in opts) and repo in ("", "-R", "--repo") \
            and not (repo and ":" in "".join(pos))  # one -R, no URL with it
    if cmd in FILE_CHANGE:
        r = opt_scan(args, FILE_CHANGE[cmd])
        pos = r and r[0] + (r[1] or [])
        return bool(pos) and all(map(path_ok, pos))
    if cmd == "python3" and args[:2] == ["-m", "pytest"]:
        cmd, args = "pytest", args[2:]
    if cmd in ("pytest", "make"):  # no subcommand; make -j[N] runs jobs in parallel
        args = [""] + [w for w in args if cmd == "pytest" or not re.fullmatch(r"-j[0-9]*|--jobs=[0-9]+", w)]
    spec = RUNNERS.get(cmd, {}).get(args[0] if args else None)
    r = spec and opt_scan(args[1:], spec)
    if not r:
        return False
    pos, after = r
    if cmd == "make":
        return bool(pos) and after is None and set(pos) <= MAKE_TARGETS
    if args[0] in ("install", "ci"):
        return not pos and after is None
    return all(path_ok(p) for p in pos) and all(
        path_ok(w) if w[:1] != "-" else bool(re.fullmatch(r"--?[A-Za-z][\w-]*(=.*)?", w))
        and path_ok(w.partition("=")[2] or "x") for w in after or ())


class _Unsafe(Exception):
    """The command uses a construct that may write or execute, or cannot be parsed."""


class Word(str):
    """A shell word after quote removal.

    plain: no quoting or escaping, so it can be a reserved word.
    refs: (start, end, name, quoted) for each `$NAME` or special parameter
    (`$1`, `$?`, `$#`, ...) expansion outside single quotes; quoted is True
    inside double quotes.
    glob: an unquoted *, ? or [ (the shell may expand it to other words).
    comment: the command holds a comment (a raw-text reader may read it as words).
    """
    plain = True
    refs = ()
    glob = comment = False


def _skip_pairs(text: str, j: int) -> int:
    """Index of the first character at or after j that does not belong to a
    backslash-newline pair."""
    while text.startswith("\\\n", j):
        j += 2
    return j


def _closes_together(parens: dict, text: str, o1: int, o2: int) -> bool:
    """The `(` at o2 closes right before the `(` at o1 does: (( )) arithmetic."""
    return o2 in parens and parens.get(o1) == _skip_pairs(text, parens[o2] + 1)


def join_everywhere(text: str) -> str:
    """The text with every backslash-newline pair removed (a backslash before
    any other character keeps that character)."""
    out, i = [], 0
    while True:
        j = text.find("\\", i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:j])
        if text[j + 1:j + 2] != "\n":
            out.append(text[j:j + 2])
        i = j + 2


def join_continuations(text: str) -> str:
    """The text as the shell tokenises it: the shell removes a backslash-newline
    pair before it splits words, so `$\\<newline>(` is `$(`. The pairs stay
    inside single quotes, ANSI-C $'...' strings, comments and quoted heredoc
    bodies; inside backticks every pair goes. Both the Bash classifier and the
    Monitor scanner read this text."""
    if "\\\n" not in text:
        return text
    out, n, i = [], len(text), 0
    parens = paren_matches(text)
    stack = []  # open contexts: dq, sub ( ), subst $( ), arith, ap (a ( in arithmetic), brace ${ }
    have = False  # the current word has started: a # there is not a comment
    heredocs = []  # (delimiter, strip tabs, quoted), read after the next newline

    def delimiter(j):
        d, quoted = [], False
        while j < n and text[j] not in " \t\n;|&<>()":
            ch = text[j]
            if ch == "\\":
                if text[j + 1:j + 2] != "\n":
                    quoted = True
                    d.append(text[j + 1:j + 2])
                    out.append(text[j:j + 2])
                j += 2
            elif ch in "'\"":
                e = text.find(ch, j + 1)
                e = n if e < 0 else e
                quoted = True
                d.append(text[j + 1:e])
                out.append(text[j:e + 1])
                j = e + 1
            else:
                d.append(ch)
                out.append(ch)
                j += 1
        return "".join(d), quoted, j

    def bodies(j):
        for delim, dash, quoted in heredocs:
            while j < n:
                e = text.find("\n", j)
                e = n if e < 0 else e
                if quoted:  # kept as written
                    line = text[j:e]
                    out.append(text[j:e + 1])
                    j = e + 1
                else:  # an unquoted body joins its lines first
                    parts = []
                    while j < n and text[j] != "\n":
                        if text[j] == "\\":
                            if text[j + 1:j + 2] != "\n":
                                parts.append(text[j:j + 2])
                            j += 2
                        else:
                            parts.append(text[j])
                            j += 1
                    line = "".join(parts)
                    out.append(line + text[j:j + 1])
                    j += 1
                if (line.lstrip("\t") if dash else line) == delim:
                    break
        heredocs.clear()
        return min(j, n)

    while i < n:
        c = text[i]
        top = stack[-1] if stack else None
        if c == "\\":
            if text[i + 1:i + 2] != "\n":
                out.append(text[i:i + 2])
                have = True
            i += 2
        elif c == "`":  # the shell removes every pair before it reads the inside
            j, buf = i + 1, ["`"]
            while j < n and text[j] != "`":
                if text[j] == "\\":
                    if text[j + 1:j + 2] != "\n":
                        buf.append(text[j:j + 2])
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            buf.append(text[j:j + 1])
            out.extend(buf)
            i, have = j + 1, True
        elif c == "$":
            k = _skip_pairs(text, i + 1)
            nx = text[k:k + 1]
            if nx == "(":
                k2 = _skip_pairs(text, k + 1)
                if text[k2:k2 + 1] == "(" and _closes_together(parens, text, k, k2):
                    out.append("$((")
                    stack.append("arith")
                    i = k2 + 1
                else:
                    out.append("$(")
                    stack.append("subst")
                    i = k + 1
                have = False
            elif nx == "{":
                out.append("${")
                stack.append("brace")
                i, have = k + 1, True
            elif nx == "'" and top != "dq":  # ANSI-C: a backslash escapes any character
                j = k + 1
                while j < n and text[j] != "'":
                    j += 2 if text[j] == "\\" else 1
                out.append("$" + text[k:j + 1])
                i, have = j + 1, True
            else:
                out.append("$")
                i, have = i + 1, True
        elif top == "dq":
            if c == '"':
                stack.pop()
            out.append(c)
            i += 1
        elif c == "'":
            j = text.find("'", i + 1)
            j = n if j < 0 else j
            out.append(text[i:j + 1])
            i, have = j + 1, True
        elif c == '"':
            stack.append("dq")
            out.append(c)
            i, have = i + 1, True
        elif c == "#" and not have and top in (None, "sub", "subst"):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(text[i:j])
            i = j
        elif c == "(":
            k = _skip_pairs(text, i + 1)
            if top == "arith" or top == "ap":
                stack.append("ap")
                out.append(c)
                i += 1
            elif not have and text[k:k + 1] == "(" and _closes_together(parens, text, i, k):
                stack.append("arith")
                out.append("((")
                i = k + 1
            else:
                stack.append("sub")
                out.append(c)
                i += 1
            have = False
        elif c == ")":
            out.append(c)
            i += 1
            if top == "arith":
                k = _skip_pairs(text, i)
                if text[k:k + 1] == ")":
                    out.append(")")
                    i = k + 1
            if top in ("sub", "subst", "ap", "arith"):
                stack.pop()
            have = top in ("subst", "arith", "ap")
        elif c == "}" and top == "brace":
            stack.pop()
            out.append(c)
            i, have = i + 1, True
        elif c == "<" and top in (None, "sub", "subst") and "arith" not in stack:
            k = _skip_pairs(text, i + 1)
            k2 = _skip_pairs(text, k + 1)
            if text[k:k + 1] == "<" and text[k2:k2 + 1] == "<":
                out.append("<<<")  # here-string
                i, have = k2 + 1, False
            elif text[k:k + 1] == "<":
                out.append("<<")
                j = k2
                dash = text[j:j + 1] == "-"
                if dash:
                    out.append("-")
                    j += 1
                while j < n and (text[j] in " \t" or text.startswith("\\\n", j)):
                    if text[j] != "\\":
                        out.append(text[j])
                    j += 1 if text[j] != "\\" else 2
                delim, quoted, j = delimiter(j)
                heredocs.append((delim, dash, quoted))
                i, have = j, True
            else:
                out.append(c)
                i, have = i + 1, False
        elif c == "\n":
            out.append(c)
            i, have = i + 1, False
            if heredocs and top in (None, "sub", "subst"):
                i = bodies(i)
        else:
            out.append(c)
            i += 1
            have = c not in " \t;|&<>"
    return "".join(out)


_WORD_END = set(" \t\n;|&<>()")
_VAR_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_ZSH_MODIFIER = re.compile(r"[A-Za-z&]")
_SPECIAL_PARAM = set("0123456789?$#@*!-")


def split_shell(command: str, writes=None) -> list:
    """Quote-aware split of a shell command into simple commands (lists of Words).

    Operators, redirects and heredocs count only outside quotes; an unquoted `#`
    at the start of a word begins a comment that runs to the end of the line.
    Raises _Unsafe on unbalanced quotes, command/process substitution outside
    single quotes, heredocs, subshell parentheses, ANSI-C quoting, parameter
    expansion that can inject or assign text (`${...}`, `$[...]`, `$_`, zsh
    `$name[...]` subscripts and `$name:x` modifiers), unquoted brace expansion
    (`{a,b}`, `{1..3}`), and any redirect that is not a read (`<`), a write to
    /dev/null, or an fd duplication (`2>&1`). With a `writes` list, the target of
    a `>` (or `&>`) write goes there instead (the caller checks it).
    """
    segs, words, cur = [], [], []
    st = {"have": False, "quoted": False, "redir": None, "brace": False,
          "list": False, "prev": "", "len": 0, "refs": [], "glob": False}
    i, n = 0, len(command)

    def add(s):
        cur.append(s)
        st["len"] += len(s)
        st["have"] = True

    def reset_word():
        cur.clear()
        st["have"] = st["quoted"] = st["brace"] = st["list"] = st["glob"] = False
        st["prev"], st["len"], st["refs"] = "", 0, []

    def end_word():
        if not st["have"]:
            return
        if st["brace"] and st["list"]:
            raise _Unsafe("brace expansion")
        word = Word("".join(cur))
        word.plain, word.refs, word.glob = not st["quoted"], tuple(st["refs"]), st["glob"]
        reset_word()
        if st["redir"] == ">":
            if word != "/dev/null":
                if writes is None:
                    raise _Unsafe("redirect writes a file")
                writes.append(word)
            st["redir"] = None
        elif st["redir"] == "<":
            st["redir"] = None  # input file: read only, not an argument
        else:
            words.append(word)

    def drop_fd_number():
        # A bare unquoted number right before the operator is an fd, not a word.
        if st["have"] and not st["quoted"] and "".join(cur).isdigit():
            reset_word()

    def start_redirect(kind):
        drop_fd_number()
        end_word()
        if st["redir"]:
            raise _Unsafe("redirect without target")
        st["redir"] = kind

    def end_segment():
        end_word()
        if st["redir"]:
            raise _Unsafe("redirect without target")
        segs.append(list(words))
        words.clear()

    def dollar(j, quoted):
        """`$` at j outside single quotes; returns the index after the expansion."""
        nx = command[j + 1:j + 2]
        if nx in ("(", "{", "[", "_") or (not quoted and nx in ("'", '"')):
            raise _Unsafe("substitution, expansion or ANSI-C/locale quoting")
        if nx and nx in "=~^+":
            raise _Unsafe("zsh $=x, $~x, $^x or $+x expansion")
        if nx and ord(nx) > 127:
            raise _Unsafe("$ before a non-ASCII letter (a zsh name)")
        if nx and nx in _SPECIAL_PARAM:
            st["refs"].append((st["len"], st["len"] + 2, nx, quoted))
            add(command[j:j + 2])
            st["prev"] = nx
            return j + 2
        m = _VAR_NAME.match(command, j + 1)
        if not m:
            add("$")
            st["prev"] = "$"
            return j + 1
        k = m.end()
        after = command[k:k + 1]
        if after == "[" or (after == ":" and _ZSH_MODIFIER.match(command[k + 1:k + 2])):
            raise _Unsafe("zsh subscript or modifier")
        if after and ord(after) > 127:
            raise _Unsafe("$name before a non-ASCII letter (zsh reads a longer name)")
        st["refs"].append((st["len"], st["len"] + k - j, m.group(0), quoted))
        add(command[j:k])
        st["prev"] = command[k - 1]
        return k

    while i < n:
        c = command[i]
        nxt = command[i + 1] if i + 1 < n else ""
        if c == "'":
            j = command.find("'", i + 1)
            if j < 0:
                raise _Unsafe("unbalanced single quote")
            add(command[i + 1:j])
            st["quoted"] = True
            i = j + 1
        elif c == '"':
            st["have"] = st["quoted"] = True
            i += 1
            while True:
                if i >= n:
                    raise _Unsafe("unbalanced double quote")
                d = command[i]
                if d == '"':
                    i += 1
                    break
                if d == "`":
                    raise _Unsafe("substitution inside double quotes")
                if d == "$":
                    i = dollar(i, True)
                    continue
                if d == "\\" and i + 1 < n and command[i + 1] in '$`"\\\n':
                    if command[i + 1] != "\n":
                        add(command[i + 1])
                    i += 2
                    continue
                add(d)
                i += 1
        elif c == "\\":
            if not nxt:
                raise _Unsafe("trailing backslash")
            if nxt != "\n":  # backslash-newline is a line continuation
                add(nxt)
                st["quoted"] = True
            i += 2
        elif c == "`":
            raise _Unsafe("backtick substitution")
        elif c == "$":
            i = dollar(i, False)
        elif c == "#" and not st["have"]:
            j = command.find("\n", i)  # comment: skip to the newline, keep it
            i = n if j < 0 else j
            st["hash"] = True
        elif c in " \t":
            end_word()
            i += 1
        elif c in ";\n":
            end_segment()
            i += 1
        elif c == "|":
            if nxt == "|":
                i += 1
            end_segment()
            i += 1
        elif c == "&":
            if nxt == ">":  # &> / &>> : stdout+stderr
                if command[i + 2:i + 3] in (">", "|", "(", "&"):
                    raise _Unsafe("append or unusual redirect")
                start_redirect(">")
                i += 2
            else:
                if nxt == "&":
                    i += 1
                end_segment()
                i += 1
        elif c == ">":
            if nxt in (">", "|", "("):
                raise _Unsafe("append, clobber or process substitution")
            if nxt == "&":  # >&N or >&- duplicates/closes an fd; >&file writes
                j = i + 2
                while j < n and command[j].isdigit():
                    j += 1
                if j == i + 2 and command[j:j + 1] == "-":
                    j += 1
                if j == i + 2 or (j < n and command[j] not in _WORD_END):
                    raise _Unsafe("redirect writes a file")
                drop_fd_number()
                end_word()
                i = j
            else:
                start_redirect(">")
                i += 1
        elif c == "<":
            if nxt in ("<", "(", ">", "&"):
                raise _Unsafe("heredoc, process substitution or unusual redirect")
            start_redirect("<")
            i += 1
        elif c in "()":
            raise _Unsafe("subshell or grouping")
        else:
            if c == "{":
                st["brace"] = True
            elif c == "," or (c == "." and st["prev"] == "."):
                st["list"] = True
            elif c in "*?[":
                st["glob"] = True
            st["prev"] = c
            add(c)
            i += 1
    end_segment()
    for w in [w for s in segs for w in s] if "hash" in st else ():
        w.comment = True
    return segs


def parse_compound(segs: list):
    """Strip reserved words and check their nesting.

    Returns (commands, bindings, enclosing): the simple commands in order; for
    each `for NAME in WORDS` loop variable the set of values it can take; and
    for each command the loop variables whose loop body contains it (there the
    variable always holds a list value; elsewhere it may still be unset). Raises
    _Unsafe on anything outside if/while/until/for, or on a loop variable or
    word list that could change how other commands run.
    """
    stack, cmds, binds, enclosing = [], [], {}, []
    for words in segs:
        k = 0
        while k < len(words) and words[k].plain and words[k] in KEYWORDS:
            w = words[k]
            top = stack[-1] if stack else None
            if w == "for":
                if len(words) < k + 4 or not words[k + 1].plain or words[k + 2] != "in" \
                        or not words[k + 2].plain:
                    raise _Unsafe("for loop without `NAME in WORDS`")
                name = words[k + 1]
                if not LOOP_VAR.match(name) or name in SHELL_SPECIAL or "proxy" in name \
                        or name.startswith(("dis_", "zsh_")):
                    raise _Unsafe("loop variable name")
                values = words[k + 3:]
                if any("$" in v or re.search(r"\s", v) for v in values):
                    raise _Unsafe("loop word list with expansion or whitespace")
                binds.setdefault(str(name), set()).update(str(v) for v in values)
                stack.append(["for", "header", str(name)])
                k = len(words)
                break
            if w == "if" or w in ("while", "until"):
                stack.append(["if" if w == "if" else "loop", "cond"])
            elif w == "then" and top == ["if", "cond"]:
                top[1] = "body"
            elif w == "elif" and top == ["if", "body"]:
                top[1] = "cond"
            elif w == "else" and top == ["if", "body"]:
                top[1] = "else"
            elif w == "fi" and top in (["if", "body"], ["if", "else"]):
                stack.pop()
            elif w == "do" and top is not None and top[:2] in (["loop", "cond"], ["for", "header"]):
                top[1] = "body"
            elif w == "done" and top is not None and top[:2] in (["loop", "body"], ["for", "body"]):
                stack.pop()
            elif w != "!":
                raise _Unsafe("reserved word out of place")
            k += 1
        rest = words[k:]
        if rest:
            if stack and stack[-1][:2] == ["for", "header"]:
                raise _Unsafe("command where `do` was expected")
            cmds.append(rest)
            enclosing.append({e[2] for e in stack if e[:2] == ["for", "body"]})
    if stack:
        raise _Unsafe("unclosed if, while, until or for")
    return cmds, binds, enclosing


def substitute(word, values: dict):
    """The word with loop values put in, or None when it disappears (an unquoted
    lone expansion of an empty value)."""
    refs = getattr(word, "refs", ())
    if len(refs) == 1 and refs[0][0] == 0 and refs[0][1] == len(word) and not refs[0][3] \
            and values.get(refs[0][2]) == "":
        return None
    out, last = [], 0
    for start, end, name, _quoted in refs:
        if name in values:
            out.append(word[last:start])
            out.append(values[name])
            last = end
    out.append(word[last:])
    return "".join(out)


def refs_allowed(words: list, binds: dict) -> bool:
    """No expansion in the command name, and none outside a loop variable in the
    arguments of a command where an argument could become an option."""
    i = 0
    while i < len(words) and ASSIGN.match(words[i]):
        i += 1  # VAR=value prefixes: SAFE_ENV checks the name, any value is data
    if i == len(words):
        return True
    if "$" in words[i]:
        return False  # the command name comes from a variable
    cmd = words[i].rsplit("/", 1)[-1]
    if cmd in FREE_REF_CMDS:
        return True
    for k, w in enumerate(words[i + 1:], 1):
        if cmd == "printf" and k > 1:
            continue  # printf data arguments are never options
        if any(r[2] not in binds for r in getattr(w, "refs", ())):
            return False
    return True


def loop_arith_safe(words: list, binds: dict, original: list = None) -> bool:
    """zsh evaluates a numeric printf argument, or a test/[ arithmetic operand,
    as an arithmetic expression, and a variable named anywhere in it (x, -x,
    x+0, 'x ') is evaluated on its value, so a loop value such as 'a[`cmd`]'
    would run cmd. words: the command with loop values already put in;
    original: the same command before that. Both checks are allowlists: a
    printf argument may hold a loop variable's name as an identifier only when
    the format is a literal that provably takes no number
    (printf_format_safe); a test/[ argument only when it is the operand of a
    file or string operator and next to no other operator. echo evaluates
    nothing."""
    i = 0
    while i < len(words) and ASSIGN.match(words[i]):
        i += 1
    if i == len(words) or not binds:
        return True
    cmd, args = words[i].rsplit("/", 1)[-1], [str(w) for w in words[i + 1:]]
    if cmd not in ARITH_BUILTINS:
        return True
    def names_loop_var(a):
        return any(name in binds for name in _IDENTIFIER.findall(a))
    if cmd == "printf":
        orig = list((original if original is not None else words)[i + 1:])
        if orig[:1] == ["--"]:
            orig = orig[1:]
        if args[:1] == ["--"]:
            args = args[1:]
        literal = bool(orig) and not getattr(orig[0], "refs", ())  # not from a variable
        if args and not (literal and printf_format_safe(args[0])):
            return not any(names_loop_var(a) for a in args[1:])
        return True
    if cmd in ("test", "["):
        for k, a in enumerate(args):
            if not names_loop_var(a):
                continue
            near = [x for x in (args[k - 1] if k else None, args[k + 1] if k + 1 < len(args) else None)
                    if x is not None]
            if any(x.startswith("-") and x not in _TEST_DATA_OPS for x in near):
                return False  # next to -eq, -t or an unknown operator: may be arithmetic
            if a in _TEST_DATA_OPS:
                continue  # the operator itself (-f with a loop variable named f)
            prev = args[k - 1] if k else None
            nxt = args[k + 1] if k + 1 < len(args) else None
            if not (prev in _TEST_DATA_UNARY or prev in _TEST_DATA_BINARY
                    or nxt in _TEST_DATA_BINARY):
                return False
        return True
    return True


def cds_literal(cmds: list) -> bool:
    """Every `cd` in the command takes one literal folder: absolute (abs_dir_ok)
    or relative by the path rule, with no `.git` component and no expansion."""
    for words in cmds:
        if words and words[0] == "cd":
            if len(words) != 2 or words[1].refs or words[1].glob or git_dir_in(words[1]) \
                    or not (abs_dir_ok(words[1]) or path_ok(words[1])):
                return False
    return True


def git_fetch(words: list) -> bool:
    """`git [global options] fetch ...` (local_change still checks all of it)."""
    if not words or words[0] != "git":
        return False
    i = 1
    while i < len(words) and words[i][:1] == "-":
        i += 2 if words[i] == "-C" else 1
    return words[i:i + 1] == ["fetch"]


def classify_shell(command: str, cwd=None, *, reads_only=False, hints=None) -> int:
    """The class of `command`: 1 if every command in it reads, 2 if every
    command reads or makes a listed local change, 0 otherwise. Local changes
    take no $ expansion and no `cd` anywhere in the command (a relative path
    after a cd is no longer inside the working directory). Raises _Unsafe or bugs."""
    writes = []
    cmds, binds, enclosing = parse_compound(split_shell(join_continuations(command), writes))
    # A remote target cannot be resolved here, even for a tentative write.
    if reads_only and writes:
        return 0
    made = [] if reads_only else [segment_writes(ws, cwd) for ws in cmds]
    redirected = [_written_form(w, cwd) for w in writes]
    looped = any(w in ("for", "while", "until") for w in join_continuations(command).split())
    for target in writes:  # `> FILE`: a local change when Monitor's target rule allows it
        if target.refs or not redirect_target_ok(target, cwd):
            return 0
    budget, level, flat = MAX_SEGMENT_CHECKS, 1, {w for ws in cmds for w in ws}
    room, longest = MAX_EXPANDED, {n: max(map(len, vs), default=0) for n, vs in binds.items()}
    # the branch may change before a push (gh pr merge|close -d switch too): HEAD read now is unknown
    moved = bool({"switch", "checkout", "branch", "worktree"} & flat) or any(
        {"merge", "close"} & set(ws) and "gh" in {w.rsplit("/", 1)[-1] for w in ws} for ws in cmds)
    late = "cd" in flat or ("\\\n" in command and "merge" in flat)  # merge-guard reads it as written
    # decision 4: `cd DIR && git fetch` when every cd names one literal folder
    fetch_after_cd = "cd" in flat and "merge" not in flat and cds_literal(cmds)
    made = tags_made(cmds) if "tag" in flat and "push" in flat else frozenset()  # review F3
    for k, (words, inside) in enumerate(zip(cmds, enclosing)):
        _written.update(made=made, redirected=redirected, k=k, looped=looped)  # for _fresh
        if not refs_allowed(words, binds):
            return 0
        names = sorted({r[2] for w in words for r in w.refs if r[2] in binds})
        combos = [{}]
        for name in names:  # every loop value, and unset outside the loop's own body
            values = binds[name] if name in inside else binds[name] | {""}
            combos = [dict(c, **{name: v}) for c in combos for v in sorted(values)]
            if len(combos) > MAX_LOOP_COMBOS:
                return 0
        room -= len(combos) * (len(words) + sum(map(len, words)) + sum(
            longest[r[2]] for w in words for r in w.refs if r[2] in binds))
        if room < 0:
            if hints is not None:
                hints.append("Loop expansion exceeds 400,000 units. Please split the loop or delegate it.")
            return 0  # too large to check: the master delegates
        for c in combos:
            budget -= 1
            if budget < 0:
                return 0  # too costly to check: the master delegates
            subst = [x for x in (substitute(w, c) for w in words) if x is not None]
            if not segment_is_safe(subst if names else words) \
                    or not loop_arith_safe(subst if names else words, binds, words):
                if reads_only or names or (late and not (fetch_after_cd and git_fetch(words))) \
                        or not local_change(words, cwd, moved, made):
                    return 0
                level = 2
    return 2 if writes else level


def redirect_target_ok(target: str, cwd=None) -> bool:
    """A `>` target: a path under /tmp (Monitor's rule, no fds), not in a .git
    directory, and not a settings or git configuration file."""
    if ".." in re.split(r"[/\\]", target):
        return False  # the system walks `..` after a link from the link's target
    if re.search(r"[*?\[]", target):
        return False  # a glob: the file it names is not known here
    return write_target_ok(target, {}, False) \
        and not git_dir_in(target) and not config_file(target, cwd)


_HINTS = {
    "cd": ("a `cd` in a command that makes a local change",
           "drop the `cd`; use paths relative to the working directory, or `git -C DIR`."),
    "redirect": ("a write redirect",
                 "write the file with the Write tool, or redirect with a single `>` into /tmp."),
    "subst": ("command substitution, `${...}` or a `VAR=` assignment",
              "run the commands as separate calls with the values written out."),
    "path": ("a local change outside the working directory and /tmp",
             "change files inside the working directory or under /tmp only."),
    "watch": ("a long-running watch",
              "use the Monitor tool for `-w`/`--watch`, `logs -f` or `tail -f`."),
}


def release_shape(command, cwd=None) -> bool:
    """A refused Bash command that pushes tags or approves a pull request, for
    RELEASE_RULE: also a push next to `git tag`, or of a NAME that is a tag in
    the repository at cwd (review F3). Never raises."""
    try:
        segs = split_shell(join_continuations(command), [])
        made = tags_made(segs)
        for ws in segs:
            ws = [w for w in ws if w not in KEYWORDS]
            name = ws[0].rsplit("/", 1)[-1] if ws else ""
            if name == "git" and "push" in ws:
                rest = ws[ws.index("push") + 1:]
                if made or any(w in ("--tags", "--follow-tags", "--mirror", "tag")
                               or any(_TAG_REF.fullmatch(x) for x in w.split(":")) for w in rest):
                    return True
                dirs = [ws[k + 1] for k in range(ws.index("push")) if ws[k] == "-C" and k + 1 < len(ws)]
                refs = [x for w in rest if w[:1] != "-" for x in w.lstrip("+").split(":") if x]
                if isinstance(cwd, str) and any(tag_in_repo(cwd, dirs, x) for x in refs[1:]):
                    return True
            if name == "gh" and "review" in ws and "pr" in ws:
                if any(w == "--approve" or long_hit(w, {"--approve"}) or cluster_has(w, "a", "bF")
                       for w in ws):
                    return True
    except Exception:
        pass
    return False


def shell_hint(command, cwd=None):
    """For a refused Bash command of one of five common shapes, the
    (reason, fix) pair for the message; None otherwise. Never raises."""
    try:
        return _shell_hint(command, cwd)
    except Exception:
        return None


def _shell_hint(command, cwd):
    if not isinstance(command, str) or len(command) > 4000:
        return None
    text = join_continuations(command)
    try:
        segs = split_shell(text, [])
    except _Unsafe as exc:
        why = str(exc)
        if "redirect" in why or "append" in why or "clobber" in why:
            return _HINTS["redirect"]
        if "substitution" in why or "expansion" in why or "backtick" in why:
            return _HINTS["subst"]
        return None
    try:
        split_shell(text)
    except _Unsafe as exc:
        if "redirect" in str(exc):
            return _HINTS["redirect"]  # a `>` target the /tmp rule refused
    heads = [[w for w in ws if w not in KEYWORDS] for ws in segs]
    heads = [ws for ws in heads if ws]
    for ws in heads:
        if re.match(r"[A-Za-z_][A-Za-z0-9_]*=", ws[0]) and not SAFE_ENV.match(ws[0]):
            return _HINTS["subst"]
    for ws in heads:
        name, args = ws[0].rsplit("/", 1)[-1], ws[1:]
        if name == "kubectl" and any(w in ("-w", "--watch", "--watch-only", "-f", "--follow")
                                     or w.startswith(("--watch=", "--follow=")) for w in args) \
                or name == "tail" and any(w in ("-f", "-F", "--follow") or w.startswith("--follow=")
                                          for w in args):
            return _HINTS["watch"]
    if any(ws[0] == "cd" for ws in heads):
        rest = "\n".join(" ".join(shlex.quote(w) for w in ws) for ws in heads if ws[0] != "cd")
        if rest and shell_class(rest, "Bash", cwd):
            return _HINTS["cd"]
        return None
    for ws in heads:
        name = ws[0].rsplit("/", 1)[-1]
        if name in FILE_CHANGE and any(w[:1] in ("/", "~") and not w.startswith(("/tmp/", "/private/tmp/"))
                                       for w in ws[1:]):
            return _HINTS["path"]
    return None


def shell_class(command, tool="Bash", cwd=None, **options) -> int:
    if not isinstance(command, str):
        return 0
    try:
        return classify_shell(command, cwd, **options)
    except _Unsafe:
        return 0  # fail closed: the master delegates
    except Exception as exc:  # a classifier bug: log it, still fail closed
        log_error(exc, tool)
        return 0


# Monitor: a lenient denylist. Watching is a core master job, so a Monitor
# command is denied only when a scan finds a command that clearly changes
# things.
MONITOR_CHANGING = {
    "rm", "rmdir", "mv", "cp", "ln", "mkdir", "touch", "chmod", "chown", "chgrp",
    "truncate", "dd", "tee", "install", "rsync", "scp", "sftp", "patch", "npm",
    "npx", "pnpm", "yarn", "bun", "pip", "pip3", "make", "cargo", "go",
    "docker", "helm", "terraform", "brew", "launchctl", "kill", "pkill",
    "killall", "crontab", "osascript", "open", "unlink", "ditto", "sponge",
}
# Read-only subcommands of changing tools (bare version flags are reads too).
MONITOR_READ_SUBS = {
    "docker": {"ps", "logs", "inspect", "images", "version", "info", "stats",
               "events", "top"},
    "helm": {"status", "list", "ls", "get", "history", "version", "show", "search"},
    "launchctl": {"list", "print", "print-disabled"},
    "brew": {"list", "ls", "info", "outdated", "search", "services list",
             "services info"},
    "pip": {"list", "show", "freeze", "check"}, "pip3": {"list", "show", "freeze", "check"},
    "npm": {"ls", "list", "view", "info", "outdated"},
    "go": {"version", "env", "list"},
    "cargo": {"metadata", "tree", "version"},
    "terraform": {"version", "show", "output"},
}
MONITOR_TOOL_VALUE = {"docker": {"-H", "--host", "-c", "--context", "--config", "-l",
                                 "--log-level"},
                      "helm": {"-n", "--namespace", "--kube-context", "--kubeconfig"},
                      "go": {"-C"}}
VERSION_FLAGS = {"--version", "-v", "-V", "-version"}
# Changing commands that are fine when every path operand is under /tmp, with
# their options that take a (non-path) value.
TMP_OPERAND_CMDS = {"rm": set(), "rmdir": set(), "mv": {"-S"}, "cp": {"-S"},
                    "touch": {"-t", "-d", "-r", "-A"}, "mkdir": {"-m"}}
# Words after which a later word runs as a command. The scan skips option
# words and treats each of the next few words as a possible command name.
# Words that run the command after them, with each one's options that take a
# value. After a wrapper the first non-option word is the command; wrappers
# chain (sudo env timeout 5 rm ...). timeout also takes a duration first.
_TIMEOUT_OPTS = {"-s", "-k", "--signal", "--kill-after"}
MONITOR_WRAPPERS = {
    "sudo": {"-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-U", "-T", "-R", "--user",
             "--group", "--close-from", "--chdir", "--host", "--prompt", "--role",
             "--type", "--other-user", "--command-timeout", "--chroot"},
    "env": {"-u", "-C", "-P", "--unset", "--chdir"},
    "nice": {"-n", "--adjustment"}, "nohup": set(),
    "time": {"-f", "-o", "--format", "--output"},
    "timeout": _TIMEOUT_OPTS, "gtimeout": _TIMEOUT_OPTS,
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "xargs": {"-n", "-L", "-P", "-I", "-d", "-E", "-s", "-a", "-R", "-S", "-J",
              "--max-args", "--max-lines", "--max-procs", "--delimiter", "--eof",
              "--max-chars", "--arg-file", "--process-slot-var"},
    "command": set(), "builtin": set(), "exec": {"-a"}, "noglob": set(),
    "nocorrect": set(), "caffeinate": {"-t", "-w"}, "coproc": set(), "-": set(),
}
_DOCKER_COMPOSE_VALUE = {"-f", "--file", "-p", "--project-name", "--project-directory",
                         "--env-file", "--profile", "--ansi", "--progress", "--parallel"}
_DOCKER_COMPOSE_READS = {"logs", "ps", "config", "ls", "top", "images", "version"}
MONITOR_KEYWORDS = {"do", "then", "else", "elif", "if", "while", "until", "!",
                    "{", "}"}
# Agent and model CLIs. A Monitor command that runs one (`codex exec -s
# danger-full-access ...`, `claude -p ...`) is a worker outside these rules,
# so Monitor refuses each as a command word wherever the scan finds one (by
# path basename, with a Windows .exe/.cmd/.bat/.ps1 suffix dropped), and as the
# package a runner fetches and runs. Bash and PowerShell already refuse them:
# they are not reads.
AGENT_CLIS = frozenset({
    "codex", "claude", "gemini", "aider", "opencode", "cursor-agent", "goose",
    "amp", "qwen", "crush", "copilot", "llm", "ollama",
})
# Runners that fetch and run a package, with the subcommand words that come
# before it. A package is an agent CLI when its last path segment, version
# dropped, is one or starts with one and a dash (@openai/codex,
# @anthropic-ai/claude-code, aider-chat@1).
AGENT_RUNNERS = {"npx": (), "pnpx": (), "bunx": (), "uvx": (), "pnpm": ("dlx",),
                 "yarn": ("dlx",), "bun": ("x",), "pipx": ("run",), "uv": ("tool", "run")}
_RUNNER_PACKAGE_OPTS = {"-p", "--package", "--from", "--spec"}
_RUNNER_VALUE_OPTS = _RUNNER_PACKAGE_OPTS | {
    "--with", "--with-editable", "--with-requirements", "--python", "--index",
    "--index-url", "--default-index", "--extra-index-url", "-c", "--call",
    "--directory", "--project", "--cwd"}


# Programs that run code: interpreters (inline code, a module, a script file
# or code on stdin), shells without -c (a script file or stdin; with -c the
# string is scanned, see inline_code), PowerShell without inline code,
# source/., runners that fetch and run a package (uvx, bunx, pnpx), Windows
# script hosts and launchers, and tools that run commands they are given
# (parallel, hyperfine, watchexec, nodemon, systemd-run, nsenter, wsl,
# editors and debuggers, m4). Monitor refuses each at every command position
# the scan visits, except `NAME --version` where the Bash rule allows that
# form (VERSION_ARGS); so does a command word that is a path outside
# SYSTEM_DIRS (./watch.sh, ~/bin/x) or names a script file (x.sh, x.ps1,
# x.cmd, ...). The Bash path refuses all of these for a master: none is a read.
CODE_RUNNERS = re.compile(
    r"python[0-9.]*|pythonw|py|pyw|pypy[0-9.]*|node|nodejs|deno|bun|tsx|ts-node|perl[0-9.]*"
    r"|ruby[0-9.]*|irb|php[0-9.]*|lua[0-9.]*|luajit|rscript|r|osascript|tclsh[0-9.]*"
    r"|wish[0-9.]*|expect|julia|java|jshell|groovy|kotlin|scala|swift|elixir|iex|erl"
    r"|escript|sh|bash|zsh|dash|ksh|mksh|fish|csh|tcsh|busybox|powershell|pwsh"
    r"|source|\.|uvx|bunx|pnpx|nix-shell|cscript|wscript|mshta|rundll32|forfiles|start"
    r"|parallel|hyperfine|watchexec|nodemon|systemd-run|nsenter|wsl|vim|vi|nvim|rvim"
    r"|view|vimdiff|ex|ed|red|emacs|emacsclient|gdb|lldb|m4")
_SCRIPT_FILE = re.compile(
    r".+\.(sh|bash|zsh|ksh|fish|csh|command|py|pyw|pyz|pyc|js|mjs|cjs|ts|mts|cts|rb|pl|pm"
    r"|php|lua|r|jl|tcl|exp|ps1|psm1|cmd|bat|vbs|vbe|jse|wsf|wsh|hta|scpt|applescript|swift"
    r"|kts|groovy)", re.I)


def code_runs(word: str, args: list, paths: bool = True) -> bool:
    """The command word runs code: a listed interpreter, shell or runner, a
    script file, or a path outside the system directories (paths=False: by
    the program name only)."""
    path = word.lstrip("=")
    if not any(c in path for c in '|"?*<>'):  # characters a Windows path cannot hold
        path = path.replace("\\", "/")
    if paths and "/" in path and path.rsplit("/", 1)[0] not in SYSTEM_DIRS:
        return True
    if paths and _SCRIPT_FILE.fullmatch(path.rsplit("/", 1)[-1]):
        return True
    name = _cli_name(word)
    if name == "r" and path.rsplit("/", 1)[-1] in ("r", "r.exe"):
        return False  # R is the R interpreter; r is zsh's history builtin or a function
    return bool(CODE_RUNNERS.fullmatch(name)) \
        and not (len(args) == 1 and args[0] in VERSION_ARGS.get(name, ()))


def _cli_name(word: str) -> str:
    name = word.replace("\\", "/").rsplit("/", 1)[-1].lstrip("=").lower()
    for ext in (".exe", ".cmd", ".bat", ".ps1"):
        if name.endswith(ext):
            return name[:-len(ext)]
    return name


def _agent_package(word: str) -> bool:
    name = re.split(r"[@=<>!~\[;]", _cli_name(word).lstrip("@"), 1)[0]
    return name in AGENT_CLIS or any(name.startswith(c + "-") for c in AGENT_CLIS)


def agent_cli_runs(word: str, args: list) -> bool:
    """The command word is an agent or model CLI, or a runner of one."""
    name = _cli_name(word)
    if name in AGENT_CLIS:
        return True
    if name not in AGENT_RUNNERS:
        return False
    pos, i = [], 0
    while i < len(args):
        w = args[i]
        if w == "--":
            pos += args[i + 1:]
            break
        if w.startswith("-") and w != "-":
            key, eq, val = w.partition("=")
            if not eq and key in _RUNNER_VALUE_OPTS and i + 1 < len(args):
                val, i = args[i + 1], i + 1
            if key in _RUNNER_PACKAGE_OPTS and _agent_package(val):
                return True
        else:
            pos.append(w)
        i += 1
    subs, k = AGENT_RUNNERS[name], 0
    while k < len(pos) and pos[k] in subs:
        k += 1
    if subs and not k:
        return False
    return k < len(pos) and _agent_package(pos[k])
MAX_RESCAN_DEPTH = 3
MAX_NEST_DEPTH = 8


class _TooDeep(Exception):
    """Nesting past MAX_NEST_DEPTH: the Monitor call is denied, nothing is logged."""

_NAME_ONLY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
MAX_WRAPPER_NESTING = 16
GIT_CHANGING = {
    "add", "commit", "push", "pull", "fetch", "merge", "rebase", "reset",
    "checkout", "switch", "restore", "clean", "cherry-pick", "revert", "apply",
    "am", "submodule", "gc", "init", "clone", "mv", "rm", "update-ref",
    "update-index", "prune", "filter-branch", "bisect", "format-patch", "replace",
    "sparse-checkout", "maintenance", "repack", "checkout-index", "read-tree",
    "lfs", "difftool", "mergetool", "write-tree", "commit-tree", "pack-refs",
    "update-server-info",
}
GIT_GLOBAL_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace",
                    "--config-env", "--exec-path", "--super-prefix"}
GH_CHANGING = {
    "pr": {"create", "merge", "close", "reopen", "edit", "comment", "review",
           "ready", "checkout", "lock", "unlock", "update-branch", "revert"},
    "issue": {"create", "close", "edit", "comment", "delete", "reopen",
              "transfer", "lock", "unlock", "pin", "unpin", "develop"},
    "release": {"create", "delete", "edit", "upload", "delete-asset", "download"},
    "repo": {"create", "delete", "edit", "fork", "rename", "archive",
             "unarchive", "sync", "clone", "set-default"},
    "workflow": {"run", "enable", "disable"},
    "run": {"rerun", "cancel", "delete", "download"},
    "secret": {"set", "delete", "remove"},
    "variable": {"set", "delete"},
    "label": {"create", "edit", "delete", "clone"},
    "gist": {"create", "edit", "delete", "clone"},
    "cache": {"delete"},
    "auth": {"login", "logout", "refresh", "setup-git", "switch"},
    "extension": {"install", "remove", "upgrade", "create", "exec"},
    "config": {"set"},
    "project": {"create", "delete", "edit", "close", "copy", "field-create",
                "field-delete", "item-add", "item-archive", "item-create",
                "item-delete", "item-edit", "link", "unlink", "mark-template"},
    "ssh-key": {"add", "delete"},
    "gpg-key": {"add", "delete"},
    "alias": {"set", "delete", "import"},
    "codespace": {"create", "delete", "edit", "stop", "rebuild", "cp"},
}
KUBECTL_CHANGING = {
    "apply", "delete", "patch", "edit", "create", "replace", "scale",
    "annotate", "label", "exec", "cp", "drain", "cordon", "uncordon", "taint",
    "set", "expose", "run", "autoscale", "debug", "attach", "certificate",
}
KUBECTL_KNOWN = KUBECTL_CHANGING | {
    "get", "describe", "logs", "top", "explain", "version", "api-resources",
    "api-versions", "cluster-info", "wait", "events", "diff", "auth", "config",
    "rollout", "port-forward", "proxy", "plugin", "completion", "kustomize",
    "options", "alpha", "convert",
}
KUBECTL_GLOBAL_VALUE = {
    "-n", "--namespace", "--context", "--kubeconfig", "--cluster", "--user", "-s",
    "--server", "--token", "--as", "--as-group", "--as-uid", "--request-timeout",
    "-v", "--v", "--cache-dir", "--certificate-authority", "--client-certificate",
    "--client-key", "--password", "--username", "--profile", "--profile-output",
    "--tls-server-name", "--log-file", "--log-dir", "--vmodule", "--kuberc",
    "-o", "--output", "-l", "--selector", "--field-selector", "-f", "--filename",
    "-c", "--container", "--since", "--tail", "--timeout", "--for",
}
KUBECTL_CONFIG_CHANGING = {"set", "set-context", "set-cluster", "set-credentials",
                           "use-context", "use", "delete-context", "delete-cluster",
                           "delete-user", "rename-context", "unset"}
CURL_VALUE = set("dFToXHuAebcCmwxrKEUYyzQtPD")
CURL_FILE_OUTPUT = {"--output", "--dump-header", "--cookie-jar", "--trace",
                    "--trace-ascii", "--stderr", "--libcurl", "--etag-save",
                    "--output-dir", "--hsts", "--alt-svc"}
WGET_VALUE = set("OoaPeiBtTwQUlADRIXY")
WGET_FILE_OUTPUT = {"--output-file", "--append-output", "--directory-prefix",
                    "--save-cookies"}
MKTEMP_PATH = "/tmp/mktemp.XXXXXXXX"  # stands for the file $(mktemp) creates
# zsh also assigns to positional parameters: `2=x cmd` runs cmd
_ASSIGN_WORD = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*|[0-9]+)(\+?)=(.*)$", re.S)
# a[i]=v and a[i]+=v are assignments too (bash and zsh)
_ASSIGN_SUBSCRIPT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\[.*\]\+?=", re.S)
_VAR_REF = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")
_SIMPLE_BRACE_REF = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_ARITH_ASSIGN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(\+\+|--|([-+*/%&|^]|<<|>>)?=(?!=))")
_POISONING = {"read", "mapfile", "readarray", "getopts", "vared", "unset", "let"}
_STRING_ASSIGN = re.compile(r"(?:^|[\s;&|(`])([A-Za-z_][A-Za-z0-9_]*)\+?=")
_TARGET_ZSH = re.compile(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?(:[A-Za-z&]|\[)|\$\{?[A-Za-z0-9_]*[^\x00-\x7f]")


def skip_backticks(text: str, i: int) -> int:
    """Index after the backtick that closes the one at i."""
    j, n = i + 1, len(text)
    while j < n and text[j] != "`":
        j += 2 if text[j] == "\\" else 1
    return min(j + 1, n)


def skip_ansi_c(text: str, i: int) -> int:
    """Index after the quote that closes the $'...' string whose $ is at i (a
    backslash escapes any character, \\' included)."""
    j, n = i + 2, len(text)
    while j < n and text[j] != "'":
        j += 2 if text[j] == "\\" else 1
    return min(j + 1, n)


def paren_matches(text: str) -> dict:
    """Index of the matching `)` for each `(` outside quotes (and inside a
    double-quoted $( )): lets the scanner tell (( ... )) arithmetic from two
    nested subshells."""
    match, stack, dq, i, n = {}, [], False, 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if dq:
            if c == '"':
                dq = False
            elif c == "$" and text[i + 1:i + 2] == "(":
                stack.append((i + 1, True))
                dq = False
                i += 2
                continue
        elif c == "$" and text[i + 1:i + 2] == "'":
            i = skip_ansi_c(text, i)
            continue
        elif c == "'":
            j = text.find("'", i + 1)
            i = n if j < 0 else j + 1
            continue
        elif c == "`":
            i = skip_backticks(text, i)
            continue
        elif c == '"':
            dq = True
        elif c == "(":
            stack.append((i, False))
        elif c == ")" and stack:
            opened, in_dq = stack.pop()
            match[opened] = i
            dq = in_dq
        i += 1
    return match


def bracket_matches(text: str) -> dict:
    """Index of the matching } or ] for each { and [ (single quotes and
    backslash escapes skipped), in one pass."""
    match, stacks, i, n = {}, {"{": [], "[": []}, 0, len(text)
    closers = {"}": "{", "]": "["}
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "$" and text[i + 1:i + 2] == "'":
            i = skip_ansi_c(text, i)
            continue
        if c == "'":
            j = text.find("'", i + 1)
            i = n if j < 0 else j + 1
            continue
        if c == "`":
            i = skip_backticks(text, i)
            continue
        if c in stacks:
            stacks[c].append(i)
        elif c in closers and stacks[closers[c]]:
            match[stacks[closers[c]].pop()] = i
        i += 1
    return match


_ARRAY_OPEN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\+?=$")
_FUNC_NAME = re.compile(r"[A-Za-z0-9_.:+@%-]+")
_DOLLAR_NAME = re.compile(r"\$[=~^+]*(?:[A-Za-z_][A-Za-z0-9_]*|[0-9?#@*!$-])")
_FN = "\0fn"  # a scan_lenient pseudo command: (_FN, False), (NAME, unconditional)
_FN_RESET = "\0fn-reset"  # commands after it see no function definitions
# A scan_lenient pseudo command: (_SET, False), (NAME=VALUE, True): a plain
# assignment statement on its own, at the top level, not inside if, case, a
# loop, a group or ( ), not after && || | and not followed by them or &.
_SET = "\0set"
_UNREAD = "\0unreadable"  # in poisoned: text the scan cannot read (the caller declines)
# A pseudo command: (_ARR, False) then one line of an array's elements. They
# are data, but main read them as a command. A line whose first word, after
# any leading keywords (a=(if rm x), a=(! rm x)), is a program main checked,
# a wrapper or an expansion is checked as main read it (see
# array_line_main_refused and command_at's rest); a line of plain program
# names (arr=(python3 node)) stays data. Not every command main refused is
# refused here: the generated ones left are shell syntax errors that no shell
# runs (a case pattern list never closed by `)`), listed in the README.
_ARR = "\0array"
_KW_OPEN = {"if", "case", "while", "until", "for", "select", "{"}
_DECLARE = {(w, True) for w in ("declare", "typeset", "local", "readonly", "export")}
_KW_CLOSE = {"fi", "esac", "done", "}"}


class _X(str):
    """A piece of a word that a shell expansion makes: $x, ${x}, $( ), `...`."""


class _Quoted(str):
    """A word whose { } * ? [ characters are all quoted or escaped: the shell
    neither globs nor brace-expands it."""


class _Ansi(_Quoted):
    """A word holding $'...' text with a backslash escape: its value is not the
    text the scan sees."""


def is_ansi(word) -> bool:
    return isinstance(word, _Ansi) or getattr(word, "ansi", False)


class _Exp(str):
    """A word holding an expansion outside single quotes. .lit is its text with
    each expansion replaced by \\0."""


_AT_CMD_WORDS = MONITOR_KEYWORDS | {"time"}


def scan_lenient(text: str, depth: int = 0, body: bool = False, top: bool = False):
    """Quote-aware scan of a shell command that never raises on normal input.

    Returns (commands, targets, poisoned): the simple commands it finds, as
    lists of (word, plain) pairs, at the top level, after ; | || && & and
    newlines, inside $( ), backticks, ( ), process substitution and function
    bodies, inside double-quoted $( ) and backticks, inside $[ ], ${ } and
    array subscripts, and inside unquoted heredoc bodies; the target word of
    every write redirect (>, >>, >|, >!, &>, >&file, <>); and the names
    assigned inside arithmetic. Single-quoted text, comments, quoted heredoc
    bodies and arithmetic are data. (( )) and $(( )) count as arithmetic only
    when their matching close is really `))`; `>` and `<` inside them, and
    inside a [[ ]] that starts at a command position, are operators. body=True
    scans text the way a heredoc body expands (only $, ` and \\ matter).
    $'...' is ANSI-C quoted data (a backslash escapes any character).
    Unbalanced input is scanned as far as it goes; nesting deeper than
    MAX_NEST_DEPTH raises _TooDeep (the caller denies).

    Words the shell expands outside single quotes come back as _Exp (with
    .lit, each expansion replaced by NUL, and .parts); a $( ), ${ }, $[ ] or
    backtick inside arithmetic adds "0" to the arithmetic text. The elements
    of an array assignment name=( ... ) are data unless the array holds
    ; | & a redirect or ( or never closes (bash then reads them as
    commands, so they are scanned, and _UNREAD goes in poisoned: the caller
    declines). After `case WORD in` or `;;` the single word before `)` is a
    pattern; anything else ends pattern reading. A function definition
    NAME() adds the pseudo command [(_FN, False), (NAME, certain)];
    heredoc-body commands follow a [(_FN_RESET, False)] marker. With
    top=True a plain assignment statement NAME=VALUE, unconditional at the
    top level and ended by ; a newline or the end (not followed by | or &),
    is followed by [(_SET, False), (NAME=VALUE, True)]. Subscripts nested
    deeper than MAX_SUBSCRIPT_NESTING in arithmetic also put _UNREAD in
    poisoned. A word with $'...' escapes is an _Ansi (or an _Exp with .ansi).
    """
    if depth > MAX_NEST_DEPTH:
        raise _TooDeep()
    cmds, targets, stack, heredocs, bodies, poisoned = [], [], [], [], [], set()
    fresh = {"cur": [], "buf": [], "have": False, "plain": True, "dq": False,
             "redir": None, "arith": None, "atext": [], "cond": False, "start": 0,
             "redirected": False, "pat": False, "kw": 0, "sep": True, "case": 0,
             "palt": True, "arrbad": False, "arrcmds": [], "glob": False, "ansi": False,
             "split": False}
    st = dict(fresh, cur=[], buf=[], atext=[], arrcmds=[], dq="body" if body else False,
              kwmemo=None, wsmemo=None)
    n = len(text)
    parens = paren_matches(text)
    brackets = bracket_matches(text)

    def xp(piece):  # an expansion; outside double quotes its value may split
        st["split"] = st["split"] or not st["dq"]
        return _X(piece)

    def at_command_position():
        # Linear: st["cur"] only grows by append until it is replaced, so the
        # leading-keyword check resumes where it stopped for the same list.
        if st["redirected"]:
            return False
        cur, memo = st["cur"], st["kwmemo"]
        k, ok = (memo[1], memo[2]) if memo and memo[0] is cur else (0, True)
        while ok and k < len(cur):
            ok = cur[k][1] and cur[k][0] in _AT_CMD_WORDS
            k += 1
        st["kwmemo"] = (cur, k, ok)
        return ok

    def case_words():
        """The first non-keyword words of st["cur"] (at most 4), resumed the
        same way: `case WORD in` is three of them."""
        cur, memo = st["cur"], st["wsmemo"]
        k, ws = (memo[1], memo[2]) if memo and memo[0] is cur else (0, [])
        while len(ws) < 4 and k < len(cur):
            w, p = cur[k]
            if not (p and w in MONITOR_KEYWORDS):
                ws.append(w)
            k += 1
        st["wsmemo"] = (cur, k, ws)
        return ws

    def end_word():
        if st["have"]:
            word = "".join(st["buf"])
            if any(type(p) is _X for p in st["buf"]):
                lit = "".join("\0" if type(p) is _X else p for p in st["buf"])
                word = _Exp(word)
                word.lit, word.parts = lit, [p for p in st["buf"] if type(p) is _X]
                word.ansi, word.splits = st["ansi"], st["split"]
            elif st["ansi"]:
                word = _Ansi(word)
            elif not st["plain"] and not st["glob"] and any(ch in word for ch in "{}*?["):
                word = _Quoted(word)
            if st["redir"] == ">":
                targets.append(word)
            elif st["redir"] is None:
                plain = st["plain"]
                if st["pat"] and plain and word == "esac" and not st["cur"]:
                    st["pat"] = False  # no pattern: the case ends
                elif st["pat"] and st["cur"] and not st["palt"]:
                    st["pat"] = False  # two words in one pattern: a syntax error, scan on
                elif st["pat"]:
                    st["palt"] = False
                if plain and word == "esac" and not st["pat"] and at_command_position():
                    st["case"] = max(0, st["case"] - 1)
                closing = st["cond"] and plain and word == "]]"
                command_word = at_command_position()
                if plain and word == "[[" and command_word:
                    st["cond"] = True
                elif closing:
                    st["cond"] = False
                if plain and command_word and not st["pat"]:
                    st["kw"] += (word in _KW_OPEN) - (word in _KW_CLOSE)
                st["cur"].append((word, plain))
                if closing:  # zsh `while [[ c ]] cmd`: a command follows
                    cmds.append(st["cur"])
                    st["cur"] = []
                elif plain and word == "in" and not st["pat"]:
                    ws = case_words()
                    if len(ws) == 3 and ws[0] == "case":
                        cmds.append(st["cur"])  # case WORD in: patterns follow
                        st["cur"], st["pat"], st["palt"] = [], True, True
                        st["case"] += 1
            st["redir"] = None
        st["buf"], st["have"], st["plain"], st["glob"], st["ansi"] = [], False, True, False, False
        st["split"] = False

    def end_stmt(after):
        """End a command at ; a newline or the end of the text; a lone plain
        assignment there, unconditional at the top level, gets a _SET mark."""
        end_word()
        mark = None
        cur = st["cur"][1:] if st["cur"][:1] == [("export", True)] else st["cur"]
        if top and not stack and st["kw"] == 0 and st["sep"] and not st["redirected"] \
                and not st["pat"] and len(cur) == 1:
            w = cur[0][0]
            m = _ASSIGN_WORD.match(w)
            if m and not m.group(2) and not m.group(1)[0].isdigit() \
                    and not text[after:].lstrip(" \t\n").startswith(("|", "&")):
                mark = [(_SET, False), (w, True)]
        end_cmd()
        if mark:
            cmds.append(mark)

    def end_cmd():
        end_word()
        if stack and stack[-1][0] == "array":
            if st["cur"]:  # elements on another line: data, unless the array
                st["arrcmds"].append(st["cur"])  # turns out not to be one (pop)
        elif st["cur"] and not (st["dq"] == "body" and not stack):
            cmds.append(st["cur"])  # a heredoc body's own text is not a command
        st["cur"], st["redir"], st["cond"], st["redirected"] = [], None, False, False

    def push(kind, opened=None):
        stack.append((kind, dict(st), opened))
        st.update(fresh, cur=[], buf=[], atext=[], arrcmds=[], start=len(cmds))
        if kind in ("arith", "arith-subst"):
            st["arith"] = 0

    def pop(closed=True):
        array = bool(stack) and stack[-1][0] == "array"
        if st["arith"] is not None:
            atext = "".join(st["atext"])
            for m in _ARITH_ASSIGN.finditer(atext):
                poisoned.add(m.group(1))
            may = arith_may_be_commands(atext)
            if may is None:
                poisoned.add(_UNREAD)  # subscripts nested too deep to read
            elif may:  # zsh then runs the text as commands
                sub_cmds, sub_targets, sub_poisoned = scan_lenient(atext, depth + 1)
                cmds.extend(sub_cmds)
                targets.extend(sub_targets)
                poisoned.update(sub_poisoned)
        end_cmd()
        if array and (st["arrbad"] or not closed):
            # ; | & < > or ( inside, or no closing ): a syntax error, after
            # which bash reads the next line as commands: not read here
            cmds.extend(st["arrcmds"])
            poisoned.add(_UNREAD)
        elif array:
            cmds.extend([(_ARR, False)] + line for line in st["arrcmds"] if line)
        inner = cmds[st["start"]:]
        kind, saved, _ = stack.pop()
        st.update(saved)
        if kind in ("subst", "arith-subst") and st["arith"] is not None:
            st["atext"].append("0")  # in arithmetic its output is a number, not a command
        elif kind == "arith-subst":
            st["buf"].append("0")  # a number
            st["have"], st["plain"] = True, False
        elif kind == "subst":
            st["buf"].append(xp(MKTEMP_PATH if len(inner) == 1 and is_plain_mktemp(inner[0])
                                else "$(...)"))  # opaque output of a substitution
            st["have"], st["plain"] = True, False

    def backticks(i):
        """`...` ends at the next unescaped backtick whatever quotes are inside
        (bash and zsh); its text, unescaped, is scanned as commands."""
        j = i + 1
        while j < n and text[j] != "`":
            j += 2 if text[j] == "\\" else 1
        inner = re.sub(r"\\([\\`$])", r"\1", text[i + 1:min(j, n)])
        sub_cmds, sub_targets, sub_poisoned = scan_lenient(inner, depth + 1)
        cmds.extend(sub_cmds)
        targets.extend(sub_targets)
        poisoned.update(sub_poisoned)
        st["buf"].append(xp(MKTEMP_PATH if len(sub_cmds) == 1 and is_plain_mktemp(sub_cmds[0])
                            else "$(...)"))
        st["have"], st["plain"] = True, False
        return min(j + 1, n)

    def is_arith(o1, o2):
        """(( or $(( whose inner `(` closes right before the outer one."""
        return o2 in parens and parens.get(o1) == parens[o2] + 1

    def region(i, opener, closer, start, keep, mark=str):
        """$[ ], ${ } or name[ ]: scan the inside for commands, keep the text.
        None when it does not close before the enclosing $( ) or ( ) does:
        then the shell ends it there, so the caller scans the text as commands."""
        k = brackets.get(start - 1, n)
        limit = next((parens.get(o, n) for _, _, o in reversed(stack) if o is not None), n)
        if k >= n or k > limit:
            return None
        inner = text[start:k]
        sub_cmds, sub_targets, sub_poisoned = scan_lenient(inner, depth + 1, body=True)
        cmds.extend(sub_cmds)
        targets.extend(sub_targets)
        poisoned.update(sub_poisoned)
        st["buf"].append(mark(keep(inner)))
        st["have"] = True
        st["glob"] = st["glob"] or opener == "["  # name[...]: unquoted brackets
        return min(k + 1, n)

    def dollar_region(i):
        """$( $(( $[ ${ at i; returns the next index, or None if not one."""
        nx = text[i + 1:i + 2]
        if nx == "(":
            if text[i + 2:i + 3] == "(" and is_arith(i + 1, i + 2):
                push("arith-subst", i + 1)
                return i + 3
            push("subst", i + 1)
            return i + 2
        st["plain"] = False
        r = region(i, "[", "]", i + 2, lambda inner: "0", xp) if nx == "[" else \
            region(i, "{", "}", i + 2, lambda inner: "${" + inner + "}", xp)
        if r is None:  # unclosed: keep the $ and scan on
            st["buf"].append(xp("$"))
            st["have"] = True
            return i + 1
        return r

    def dollar_name(i):
        """$NAME, $1, $?, zsh $=NAME ...: an expansion; None for a lone $."""
        m = _DOLLAR_NAME.match(text, i)
        if not m:
            return None
        st["buf"].append(xp(m.group(0)))
        st["have"] = True
        return m.end()

    def in_arith(step):
        """Run step(); text it left in the word buffer (${x}, $[ ], `...`)
        becomes a number in the arithmetic text."""
        before = len(st["buf"])
        j = step()
        if len(st["buf"]) > before:
            del st["buf"][before:]
            st["have"] = bool(st["buf"])
            st["atext"].append("0")
        return j

    def heredoc_delimiter(j):
        dash = text[j:j + 1] == "-"
        j += 1 if dash else 0
        while j < n and text[j] in " \t":
            j += 1
        d, quoted = [], False
        while j < n and text[j] not in " \t\n;|&<>()":
            if text[j] in "'\"\\":
                quoted = True
            else:
                d.append(text[j])
            j += 1
        heredocs.append(("".join(d), dash, quoted))
        return j

    def skip_heredocs(j):
        # bash 3.2 (macOS) ends an open $( or ( at the first ) that matches it,
        # even inside a heredoc body: the body stops there and commands follow
        opened = next((o for _, _, o in reversed(stack) if o is not None), None)
        close = parens.get(opened) if opened is not None else None
        while heredocs:
            delim, dash, quoted = heredocs.pop(0)
            start = j
            while j < n:
                e = text.find("\n", j)
                e = n if e < 0 else e
                if close is not None and j <= close < e:
                    if not quoted:
                        bodies.append(text[start:close])
                    heredocs.clear()
                    return close
                line, j = text[j:e], e + 1
                if (line.lstrip("\t") if dash else line) == delim:
                    if not quoted:
                        bodies.append(text[start:max(start, j - len(line) - 1)])
                    break
            else:
                if not quoted:
                    bodies.append(text[start:])
        return min(j, n)

    i = 0
    while i < n:
        c = text[i]
        nx = text[i + 1:i + 2]
        if st["arith"] is not None:
            if c == "$" and nx in ("(", "[", "{"):
                i = in_arith(lambda: dollar_region(i))
            elif c == "`":
                i = in_arith(lambda: backticks(i))
            elif c == "(":
                st["arith"] += 1
                i += 1
            elif c == ")":
                if st["arith"] > 0:
                    st["arith"] -= 1
                    i += 1
                else:
                    i += 2 if nx == ")" else 1
                    pop()
            else:
                st["atext"].append(c)
                i += 1
            continue
        if st["dq"]:
            if c == '"' and st["dq"] is True:
                st["dq"] = False
                i += 1
            elif c == "\\" and nx and nx in ('$`"\\\n' if st["dq"] is True else "$`\\\n"):
                if nx != "\n":
                    st["buf"].append(nx)
                i += 2
            elif c == "`":
                i = backticks(i)
            elif c == "$" and nx in ("(", "[", "{"):
                i = dollar_region(i)
            elif c == "$" and _DOLLAR_NAME.match(text, i):
                i = dollar_name(i)
            else:
                st["buf"].append(c)
                st["have"] = True
                i += 1
            continue
        if st["pat"] and c == "|":
            end_word()  # a | b) in a case pattern: alternatives, not a pipe
            st["palt"] = True
            i += 1
            continue
        if st["pat"] and c == ")":
            end_word()
            if st["cur"] and not st["palt"]:
                st["cur"] = []  # the pattern is data; commands follow
            else:
                end_cmd()  # an empty pattern: a syntax error; scan on
            st["pat"] = False
            i += 1
            continue
        if st["pat"] and (c in ";&<>" or (c == "\n" and (st["cur"] or st["have"]))):
            st["pat"] = False  # not a pattern: a syntax error; scan the words as a command
        if c in ";|&<>(" and stack and stack[-1][0] == "array" and not (c in "<>" and nx == "("):
            st["arrbad"] = True  # not an array: a syntax error; its lines are commands
        if st["pat"] and c == "(" and not st["have"] and not st["cur"]:
            i += 1  # (a | b) pattern: the opening paren
            continue
        if c == "\\":
            if nx and nx != "\n":
                st["buf"].append(nx)
                st["have"], st["plain"] = True, False
            i += 2
        elif c == "'":
            j = text.find("'", i + 1)
            j = n if j < 0 else j
            st["buf"].append(text[i + 1:j])
            st["have"], st["plain"] = True, False
            i = j + 1
        elif c == '"':
            st["dq"] = st["have"] = True
            st["plain"] = False
            i += 1
        elif c == "`":
            i = backticks(i)
        elif c == "$" and nx == "'":
            j = skip_ansi_c(text, i)
            st["buf"].append(text[i + 2:j - 1])
            st["have"], st["plain"] = True, False
            st["ansi"] = st["ansi"] or "\\" in text[i + 2:j - 1]
            i = j
        elif c == "$" and nx in ("(", "[", "{"):
            i = dollar_region(i)
        elif c == "$" and _DOLLAR_NAME.match(text, i):
            i = dollar_name(i)
        elif c == "(" and nx == "(" and not st["have"] and is_arith(i, i + 1):
            end_cmd()
            push("arith", i)  # (( ... )) arithmetic command
            i += 2
        elif c == "(" and nx == ")" and st["have"] and st["plain"] and st["redir"] is None \
                and _FUNC_NAME.fullmatch("".join(st["buf"])) \
                and all(p and w in MONITOR_KEYWORDS | {"function"} for w, p in st["cur"]):
            # NAME() { ...; }: a definition, not a run of NAME. Calls of NAME
            # later in the text run the body (scanned on its own) when the
            # definition is unconditional: at the top level, not inside if,
            # case, a loop or a group, and not after && || or |.
            name = "".join(st["buf"])
            st["buf"], st["have"], st["cur"] = [], False, []
            cmds.append([(_FN, False), (name, top and not stack and st["kw"] == 0 and st["sep"])])
            i += 2
        elif c == "(":
            arr = st["have"] and _ARRAY_OPEN.match("".join(st["buf"])) and (
                at_command_position() or (st["cur"] and st["cur"][0] in _DECLARE and all(
                    w.startswith("-") or _ASSIGN_WORD.match(w) for w, _ in st["cur"][1:])))
            end_cmd()  # f() { ...; } and ( subshell ): a command follows
            push("array" if arr else "sub", i)  # name=( ... ): elements are data
            i += 1
        elif c == ")":
            if stack and stack[-1][0] in ("subst", "sub", "array"):
                pop()
            else:
                end_cmd()  # e.g. a case pattern: a command follows
            i += 1
        elif c == "[" and st["have"] and st["plain"] and len(st["buf"]) <= 64 \
                and at_command_position() and _NAME_ONLY.match("".join(st["buf"])):
            k = brackets.get(i, n)
            r = None
            if text[k + 1:k + 2] == "=" or text[k + 1:k + 3] == "+=":
                r = region(i, "[", "]", i + 1, lambda inner: "[" + inner + "]")
            if r is None:
                st["buf"].append(c)
                st["glob"] = True
                i += 1
            else:
                i = r
        elif c == "#" and not st["have"]:
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif c in " \t":
            end_word()
            i += 1
        elif c == "\n":
            end_stmt(i + 1)
            st["sep"] = True
            i = skip_heredocs(i + 1)
        elif c == ";" and nx in (";", "&") and st["case"] and not st["pat"]:
            end_cmd()  # ;; ;& ;;& end a case item: a pattern follows
            st["pat"], st["palt"], st["sep"] = True, True, True
            i += 3 if text[i + 1:i + 3] == ";&" else 2
        elif c in ";|":
            end_stmt(i + 1) if c == ";" else end_cmd()
            st["sep"] = c == ";"
            i += 1
        elif c in "<>" and st["cond"]:
            end_word()  # [[ a > b ]] compares strings
            i += 1
        elif c == "&":
            if nx == ">":
                end_word()
                st["redir"], st["redirected"] = ">", True
                i += 3 if text[i + 2:i + 3] == ">" else 2
            else:
                end_cmd()
                st["sep"] = nx != "&" and text[i - 1:i] != "&"
                i += 1
        elif c == ">":
            drop_fd_number(st)
            end_word()
            st["redirected"] = True
            if nx == "(":
                push("sub", i + 1)
                i += 2
            elif nx == "&":
                j = i + 2
                while j < n and text[j].isdigit():
                    j += 1
                if j < n and text[j] == "-":
                    j += 1
                if j > i + 2 and (j >= n or text[j] in " \t\n;|&<>()"):
                    i = j  # fd duplication or close
                else:
                    st["redir"] = ">"
                    i += 2
            elif nx == ">" and text[i + 2:i + 3] == "&":
                st["redir"] = ">"  # zsh >>& FILE appends stdout and stderr to FILE
                i += 3
                if text[i:i + 1] in ("|", "!"):
                    i += 1
            else:
                st["redir"] = ">"
                i += 2 if nx in (">", "|", "!") else 1
        elif c == "<":
            drop_fd_number(st)
            end_word()
            st["redirected"] = True
            if nx == "(":
                push("sub", i + 1)
                i += 2
            elif nx == "<":
                if text[i + 2:i + 3] == "<":
                    st["redir"] = "<"  # here-string: data
                    i += 3
                else:
                    i = heredoc_delimiter(i + 2)
            elif nx == ">":
                st["redir"] = ">"  # <> opens read-write and can create
                i += 2
            else:
                st["redir"] = "<" if nx != "&" else None
                i += 2 if nx == "&" else 1
        else:
            st["buf"].append(c)
            st["have"] = True
            st["glob"] = st["glob"] or c in "{}*?["
            i += 1
    end_stmt(n)
    while stack:
        pop(closed=False)
    end_cmd()  # the outer command around an unclosed $( or `
    if bodies:
        cmds.append([(_FN_RESET, False)])  # bodies run where they appear, not here
    for body_text in bodies:  # an unquoted heredoc body expands $( ) and backticks
        sub_cmds, sub_targets, sub_poisoned = scan_lenient(body_text, depth + 1, body=True)
        cmds += sub_cmds
        targets += sub_targets
        poisoned |= sub_poisoned
    return cmds, targets, poisoned


_SUBSCRIPT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\[[^\[\]]*\]")


MAX_SUBSCRIPT_NESTING = 64


def arith_may_be_commands(atext: str):
    """zsh parses $(( )) or (( )) holding a [ or ] that is not part of a
    name[...] subscript as command substitution or subshells, not arithmetic.
    None when subscripts nest deeper than MAX_SUBSCRIPT_NESTING (not read)."""
    for _ in range(MAX_SUBSCRIPT_NESTING):
        prev, atext = atext, _SUBSCRIPT.sub("0", atext)
        if prev == atext:
            return "[" in atext or "]" in atext
    return None


def drop_fd_number(st):
    if st["have"] and st["plain"] and "".join(st["buf"]).isdigit():
        st["buf"], st["have"] = [], False


def is_plain_mktemp(words: list) -> bool:
    """`mktemp` creating a file in the system temp directory, not under a path."""
    ws = [w for w, _ in words]
    if not ws or ws[0].rsplit("/", 1)[-1] != "mktemp":
        return False
    i = 1
    while i < len(ws):
        w = ws[i]
        if w in ("-d", "-q", "-u", "--tmpdir", "--directory", "--quiet", "--dry-run"):
            i += 1
        elif w == "-t" and i + 1 < len(ws) and "/" not in ws[i + 1]:
            i += 2
        else:
            return False  # a template or -p DIR may put the file anywhere
    return True


def scan_assigns(cmds: list, poisoned: set) -> dict:
    """Literal values given to each NAME in the text. A name that is also set
    some other way (+=, read, arithmetic, ...) maps to None: unknown."""
    out, bad = {}, set(poisoned)
    read_fn = any(words[0] in ((_FN, False), ("function", True))
                  and any("read" in str(w) for w, _ in words[1:]) for words in cmds)
    for words in cmds:
        ws = [w for w, _ in words]
        if len(ws) >= 3 and words[0] == ("for", True) and ws[2] == "in":
            out.setdefault(ws[1], set()).update(ws[3:])
            continue
        k = 0
        while k < len(ws) and (_ASSIGN_WORD.match(ws[k]) or (words[k][1] and ws[k] in MONITOR_KEYWORDS)):
            k += 1  # IFS= read -r S, while read S, ...
        head = ws[k] if k < len(ws) else ""
        if head in _POISONING:
            bad.update(w.split("=", 1)[0] for w in ws[k + 1:])
        if head == "printf" and "-v" in ws[k + 1:-1]:
            bad.add(ws[ws.index("-v", k + 1) + 1])
        if head in ("eval", "trap", "alias", "source", "."):
            bad.update(m.group(1) for m in _STRING_ASSIGN.finditer(" ".join(ws[k + 1:])))
        decl = bool(ws) and ws[0] in ("export", "local", "declare", "typeset", "readonly")
        on_read = head == "read" and type(head) is str and not read_fn  # IFS= read -r l
        for i, w in enumerate(ws[1:] if decl else ws):
            m = _ASSIGN_WORD.match(w)
            if m and on_read and i < k and m.group(1) == "IFS" and not m.group(2):
                continue  # a prefix on read itself: only lasts for that read
            if not m and _ASSIGN_SUBSCRIPT.match(w):
                bad.add(w.split("[", 1)[0])  # NAME[i]=...: an array, not followed
            elif m and m.group(2):
                bad.add(m.group(1))  # NAME+=...
            elif m:
                out.setdefault(m.group(1), set()).add(m.group(3))
            elif not decl:
                break
    for name in bad:
        out[name] = None
    return out


def write_target_ok(target: str, assigns: dict, dev=True, rc=False) -> bool:
    """A write to /dev/null, stdout/stderr, an fd (unless dev is False), or a
    path under /tmp. rc=True (Monitor) also refuses a file curl reads as its
    configuration before its arguments: .curlrc or _curlrc anywhere, and
    curlrc in $CURL_HOME, $HOME or $XDG_CONFIG_HOME."""
    if "{" in _SIMPLE_BRACE_REF.sub("", target) or "}" in _SIMPLE_BRACE_REF.sub("", target):
        return False  # brace expansion or ${...} with an operator
    if _TARGET_ZSH.search(target):
        return False  # zsh $x:s/../../ modifier, $x[..] subscript, or a non-ASCII name
    expanded = "$" in target
    values = [target]
    for _ in range(4):  # resolve $NAME / ${NAME} from literal assignments
        resolved = []
        for v in values:
            m = _VAR_REF.search(v)
            if not m:
                resolved.append(v)
                continue
            choices = assigns.get(m.group(1))
            if not choices or len(resolved) + len(choices) > 64:
                return False  # unknown, set some other way, or too many values
            resolved += [v[:m.start()] + val + v[m.end():] for val in choices]
        values = resolved
    for v in values:
        if "$" in v or "`" in v or not v.startswith("/"):
            return False  # unresolved, relative or ~: could be anywhere
        if expanded and ".." in v.split("/") or re.search(r"(^|/)\.[^/]*[*?[]", v):
            return False  # .. after an expansion; bash may expand .* to ..
        p = os.path.normpath(v)
        if rc and curl_config_file(p):
            return False
        if not (dev and p in ("/dev/null", "/dev/stdout", "/dev/stderr")
                or dev and re.match(r"^/dev/fd/[0-9]+$", p)
                or p.startswith(("/tmp/", "/private/tmp/"))):
            return False
    return True


def curl_config_file(p: str) -> bool:
    base = os.path.basename(p).lower()
    if base in (".curlrc", "_curlrc"):
        return True
    homes = (os.environ.get(k) for k in ("CURL_HOME", "HOME", "XDG_CONFIG_HOME"))
    return base == "curlrc" and any(h and os.path.normpath(h) == os.path.dirname(p)
                                    for h in homes)


def first_positionals(args: list, value_opts, count: int):
    """The first `count` non-option words, skipping options and their values."""
    pos, i = [], 0
    while i < len(args) and len(pos) < count:
        w = args[i]
        if w in value_opts:
            i += 2
            continue
        if not w.startswith("-") or w == "-":
            pos.append(w)
        i += 1
    return pos, args[i:]


def output_ok(value: str, assigns: dict) -> bool:
    return value == "-" or write_target_ok(value, assigns, rc=True)


def git_changes(args: list, assigns: dict, depth: int) -> bool:
    for k, w in enumerate(args):  # options before the subcommand
        if w == "-c" or w.startswith("--config-env") or w.startswith("--exec-path="):
            return runs_code()  # -c core.pager=..., --config-env, --exec-path=DIR run programs
        if not w.startswith("-") or w == "-":
            if k == 0 or args[k - 1] not in GIT_GLOBAL_VALUE:
                break
    pos, rest = first_positionals(args, GIT_GLOBAL_VALUE, 1)
    if not pos:
        return False
    sub = pos[0]
    sub2 = [w for w in rest if not w.startswith("-")][:1]
    for k, w in enumerate(rest):  # --output=FILE on log, diff, show, ...
        if long_hit(w, {"--output"}):
            val = w.split("=", 1)[1] if "=" in w else (rest[k + 1] if k + 1 < len(rest) else "")
            if not output_ok(val, assigns):
                return True
    if sub in GIT_CHANGING:
        return True
    if sub == "stash":
        return sub2 not in (["list"], ["show"])
    if sub == "branch":
        return not git_branch_safe(rest)
    if sub == "tag":
        listing = any(w in ("-l", "--list") or re.match(r"^-n[0-9]*$", w)
                      or w.split("=", 1)[0] in BRANCH_LIST_VALUE for w in rest)
        writing = any(w.split("=", 1)[0] in ("--delete", "--annotate", "--sign",
                                              "--force", "--message", "--file",
                                              "--local-user", "--edit")
                      or any(ch in "dasfmFue" for ch in (short_cluster(w) or ""))
                      for w in rest)
        named = any(not w.startswith("-") for w in rest)
        return writing or (named and not listing)
    if sub in ("worktree", "remote", "notes", "reflog"):
        writes = {"worktree": ("add", "remove", "move", "prune", "repair", "lock", "unlock"),
                  "remote": ("add", "remove", "rm", "rename", "set-url", "set-head",
                             "set-branches", "prune", "update"),
                  "reflog": ("expire", "delete", "drop", "write")}.get(sub)
        if sub == "notes":
            return bool(sub2) and sub2[0] not in ("list", "show")
        return bool(sub2) and sub2[0] in writes
    if sub == "symbolic-ref":
        return any(w in ("-d", "--delete", "-m") for w in rest) or \
            len([w for w in rest if not w.startswith("-")]) >= 2
    if sub == "hash-object":
        return "-w" in rest
    if sub == "archive":
        return any(long_hit(w, {"--output", "--remote"}) or cluster_has(w, "o") for w in rest)
    if sub == "grep":
        return any(long_hit(w, {"--open-files-in-pager"}) or cluster_has(w, "O", "efABCm")
                   for w in rest)
    if sub == "ls-remote":
        return any(long_hit(w, {"--upload-pack", "--exec"}) for w in rest)
    if sub == "config":
        if any(w.split("=", 1)[0] in ("--unset", "--unset-all", "--add", "--replace-all",
                                      "--rename-section", "--remove-section", "--edit")
               or w == "-e" for w in rest):
            return True
        if any(w.startswith(("--get", "--list")) or w == "-l" for w in rest):
            return False
        vals, _ = first_positionals(rest, CONFIG_VALUE, 3)
        if vals and vals[0] in ("set", "unset", "rename-section", "remove-section", "edit"):
            return True
        return len(vals) >= 2 and vals[0] not in ("get", "list")
    return False


def gh_changes(args: list, assigns: dict, depth: int) -> bool:
    pos, rest = first_positionals(args, {"-R", "--repo"}, 1)
    if not pos:
        return False
    if pos[0] == "api":
        return not gh_api_safe(rest)
    sub2, rest2 = first_positionals(rest, {"-R", "--repo"}, 1)
    if pos[0] == "repo" and sub2 == ["deploy-key"]:
        sub3, _ = first_positionals(rest2, {"-R", "--repo"}, 1)
        return sub3 in (["add"], ["delete"])
    return bool(sub2) and sub2[0] in GH_CHANGING.get(pos[0], ())


def kubectl_changes(args: list, assigns: dict, depth: int) -> bool:
    pos, _ = first_positionals(args, KUBECTL_GLOBAL_VALUE, 5)
    for _ in range(3):  # unknown options may have taken values: look further
        if len(pos) > 1 and pos[0] not in KUBECTL_KNOWN:
            pos = pos[1:]
    if not pos:
        return False
    if pos[0] in KUBECTL_CHANGING:
        return True
    sub2 = pos[1:2]
    if pos[0] == "rollout":
        return bool(sub2) and sub2[0] in ("restart", "undo", "pause", "resume")
    if pos[0] == "config":
        return bool(sub2) and sub2[0] in KUBECTL_CONFIG_CHANGING
    if pos[0] == "auth":
        return sub2 == ["reconcile"]
    return False


def sed_changes(args: list, assigns: dict, depth: int) -> bool:
    """-i, a script file (-f), or a script with a w/W write or an e command or
    s///e or s///w flag (GNU sed runs e as a shell command)."""
    if any(long_hit(w, {"--in-place"}) or cluster_has(w, "iI", "efl") for w in args):
        return True
    scripts, i, have_e = [], 0, False
    while i < len(args):
        w, nxt = args[i], (args[i + 1] if i + 1 < len(args) else "")
        if w == "--":
            i += 1
            break
        if w.startswith("--"):
            key, eq, val = w.partition("=")
            if long_hit(key, {"--file"}):
                return runs_code()  # the script is in a file: cannot be read here
            if long_hit(key, {"--expression"}):
                scripts.append(val if eq else nxt)
                have_e = True
            i += 1 if eq or not long_hit(key, {"--expression", "--line-length"}) else 2
            continue
        if len(w) > 1 and w[0] == "-":
            for k, ch in enumerate(w[1:], 1):
                if ch == "f":
                    return runs_code()
                if ch in "el":
                    val = w[k + 1:] or nxt
                    if ch == "e":
                        scripts.append(val)
                        have_e = True
                    i += 0 if w[k + 1:] else 1
                    break
            i += 1
            continue
        break
    if not have_e and i < len(args):
        scripts.append(args[i])
    for word in scripts:
        if len(word) > MAX_PROGRAM:
            return runs_code()  # too long to read here
        # a ${NAME} the scan left open (a quote in an earlier heredoc body) is one expansion
        lit = _OPEN_BRACE_REF.sub("\0", word.lit) if isinstance(word, _Exp) else None
        if is_ansi(word) or lit is not None and not _SED_ADDRESS_SCRIPT.fullmatch(lit):
            return runs_code()  # an expansion other than a line address of p, d or q
        if lit is not None and not sed_address_values_ok(word, assigns):
            return runs_code()  # a known value that is not a line number or $
        texts = [lit.replace("\0", "0")] if lit is not None else [word]
        for s in texts:
            if len(s) > MAX_PROGRAM:
                return runs_code()  # too long to read here
            if sed_script_runs(s):
                return True
    return False


def program_texts(word, assigns: dict, strict: bool = False):
    """The texts a sed or awk program word may be: each $NAME or ${NAME} whose
    literal values the scan knows becomes each value, any other expansion
    (${a:-1}, $(...), an unknown name) the number 0, so "${start},${end}p"
    reads as 0,0p. None when the program is only expansions, none known and
    not positional parameters, when the word holds $'...' escapes, and, with
    strict=True (awk), when any expansion is not a known value."""
    if is_ansi(word):
        return None  # $'...' escapes: the program is not the text seen here
    if not isinstance(word, _Exp):
        return [word]
    pieces, texts, known = word.lit.split("\0"), [word.lit.split("\0")[0]], False
    for part, piece in zip(word.parts, pieces[1:]):
        brace = re.match(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", piece) if part == "$" else None
        if brace:  # a ${NAME} the scan left open (a quote in an earlier heredoc body)
            part, piece = "${" + brace.group(1) + "}", piece[brace.end():]
        m = _LONE_VAR.fullmatch(part)
        values = assigns.get(m.group(1) or m.group(2)) if m else None
        if values and len(texts) * len(values) <= 16 \
                and not any(set(v) & set("$`") for v in values):
            choices, known = sorted(values), True
        elif strict:
            return None  # an expansion whose value is not known here
        else:
            choices = ["0"]
        texts = [t + c + piece for t in texts for c in choices]
    if not known and not word.lit.replace("\0", "").strip() \
            and not all(re.fullmatch(r"\$\{?[0-9]\}?", p) for p in word.parts):
        return None  # a positional parameter ($2 in a function) is an argument in this text
    return texts


def sed_address_values_ok(word, assigns: dict) -> bool:
    """Each expansion in a sed address script whose values the text sets
    (n=5; sed -n "${n}p") is a line number or $ in every value. Expansions
    the text does not set ($((n+1)), $(grep -n ...), a read value) are read as
    numbers (README limit), as are values the text computes (end=$(grep ...))."""
    pieces = word.lit.split("\0")
    for part, piece in zip(word.parts, pieces[1:]):
        brace = re.match(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", piece) if part == "$" else None
        if brace:
            part = "${" + brace.group(1) + "}"
        m = _LONE_VAR.fullmatch(part)
        values = assigns.get(m.group(1) or m.group(2)) if m else None
        if values and not all(re.fullmatch(r"[0-9]+|\$", v) for v in values
                              if v == "$" or not set(v) & set("$`")):
            return False  # a literal value that is not a line number (computed ones are read as numbers)
    return True


# A sed script whose expansions (\0 in the word's .lit) are all line
# addresses of p, d, q or = commands: "${n}p", "${a},${b}p", "$(grep -n x f |
# cut -d: -f1),+20p", "$((n+1)),\$d".
_OPEN_BRACE_REF = re.compile(r"\x00\{[A-Za-z_][A-Za-z0-9_]*\}")
_SED_ADDR = r"(?:\x00|[0-9]+|\$)"
_SED_ADDR2 = r"(?:\x00|[0-9]+|\$|\+(?:[0-9]+|\x00)|~(?:[0-9]+|\x00))"
# (each space run is matched once: no two \s* meet, so a long run cannot backtrack)
_SED_ADDRESS_ITEM = r"\s*(?:%s(?:\s*,\s*%s)?\s*)?(?:!\s*)?[pdqQ=]\s*" % (_SED_ADDR, _SED_ADDR2)
_SED_ADDRESS_SCRIPT = re.compile(r"%s(?:;%s)*;?\s*" % (_SED_ADDRESS_ITEM, _SED_ADDRESS_ITEM))
MAX_PROGRAM = 4096  # an awk or sed program longer than this is not read: refused


def runs_code() -> bool:
    """Mark the refusal as running code (MONITOR_CODE_RULE); returns True."""
    if not _MONITOR_RUNS_CODE[0]:
        _MONITOR_RUNS_CODE[0] = True
    return True


def sets_env() -> bool:
    """Mark the refusal as setting a variable that changes which program runs
    (MONITOR_ENV_RULE); returns True."""
    if not _MONITOR_RUNS_CODE[0]:
        _MONITOR_RUNS_CODE[0] = "env"
    return True


def sed_script_runs(s: str) -> bool:
    """A sed script holds a w/W or e command, an s flag e or w, or text this
    reader does not know (refused, as it cannot be read)."""
    n, i = len(s), 0

    def delimited(j, regex=True):  # s[j] is the delimiter: the index after the closing one
        d, j = s[j:j + 1], j + 1
        if not d or d in "\\\n":
            return None
        while j < n and s[j] != d:
            if regex and s[j] == "[":  # a bracket expression may hold the delimiter
                k = j + 1 + (s[j + 1:j + 2] == "^")
                k += s[k:k + 1] == "]"
                while k < n and s[k] != "]":
                    if s[k:k + 2] in ("[:", "[.", "[="):
                        e = s.find(s[k + 1] + "]", k + 2)
                        k = e + 2 if e >= 0 else n
                    else:
                        k += 1
                if k >= n:
                    return None  # unterminated: sed refuses it too
                j = k + 1
                continue
            j += 2 if s[j] == "\\" else 1
        return j + 1 if j < n else None

    def to_eol(j):
        while j < n and s[j] != "\n":
            j += 2 if s[j] == "\\" else 1
        return j

    while i < n:
        c = s[i]
        if c in " \t\n;{}!,0123456789$~+":
            i += 1
        elif c == "#":
            i = to_eol(i)
        elif c in "/\\":
            j = delimited(i + (c == "\\"))
            if j is None:
                return runs_code()
            i = j
            while i < n and s[i] in "IM":
                i += 1  # GNU address regex flags
        elif c in "sy":
            j = delimited(i + 1, c == "s")
            j = j and delimited(j - 1, False)  # the replacement shares the closing delimiter
            if j is None:
                return runs_code()
            k = j
            while k < n and s[k] not in ";\n} \t":
                if c == "s" and s[k] == "e":
                    return runs_code()  # s///e runs the pattern space as a command
                if c == "s" and s[k] == "w":
                    return True  # s///w writes a file
                k += 1
            i = k
        elif c in "aicrR":
            i = to_eol(i + 1)  # text, or a file to read
        elif c in "btT:":
            while i < n and s[i] not in ";\n":
                i += 1
        elif c in "wW":
            return True  # w/W write a file
        elif c == "e":
            return runs_code()  # e runs a command
        elif c in "pPdDnNgGhHxlqQ=Fzv":
            i += 1
        else:
            return runs_code()  # not read here: may run anything
    return False


def awk_changes(args: list, assigns: dict, depth: int) -> bool:
    """A program from a file (-f, -E, -i, -l, -W), or one that runs a command
    (system(), a pipe), writes a file (print > or >>) or loads code (@)."""
    progs, i = [], 0
    while i < len(args):
        w = args[i]
        if w == "--":
            i += 1
            break
        if w.startswith("-") and w != "-":
            key, eq, val = w.partition("=")
            if key.startswith("--"):
                if long_hit(key, {"--file", "--exec", "--include", "--load"}):
                    return runs_code()
                if long_hit(key, {"--pretty-print", "--profile", "--dump-variables"}):
                    return True  # writes a file
                if long_hit(key, {"--source"}):
                    progs.append(val if eq else (args[i + 1] if i + 1 < len(args) else ""))
                i += 1 if eq or not long_hit(key, {"--source", "--assign", "--field-separator"}) else 2
                continue
            if w[1] in "fEilW":
                return runs_code()
            if w[1] in "opd":
                return True  # gawk --pretty-print, --profile, --dump-variables write files
            if w[1] == "e":
                progs.append(w[2:] or (args[i + 1] if i + 1 < len(args) else ""))
            i += 2 if w in ("-F", "-v", "-e") else 1
            continue
        break
    if not progs and i < len(args):
        progs.append(args[i])
    for word in progs:
        texts = program_texts(word, assigns, strict=True)
        if texts is None:
            return runs_code()  # an expansion in the program whose value is not known here
        for p in texts:
            if len(p) > MAX_PROGRAM:
                return runs_code()  # too long to read here
            verdict = awk_program_changes(p)
            if verdict:
                return runs_code() if verdict == "code" else True
    return False


# system(); |& (a coprocess); a pipe into getline or from or into a string
# command; @include, @load and @name() indirect calls.
_AWK_RUNS = re.compile(r"\bsystem\s*\(|\|\s*&|\|\s*getline\b|\x01\s*\||\|\s*\x01|@")
_AWK_STD_OUT = re.compile(r">>?\s*\x03")


_AWK_REGEX_AFTER_WORD = {"print", "printf", "return", "in", "getline", "case"}


def awk_strip(p: str):
    """The program with each string literal as \x01 ("/dev/stdout" and
    "/dev/stderr" as \x03), each regex literal as \x02 and comments gone, in
    one pass. A / starts a regex unless it follows an operand (a name or
    number other than print, printf, return, in, getline, a closing ) or ],
    a string or a regex), where it divides. None when the reading is not sure:
    a string or regex that does not close on its line."""
    out, i, n, prev, word = [], 0, len(p), "", ""
    while i < n:
        c = p[i]
        if c == '"':
            j = i + 1
            while j < n and p[j] not in '"\n':
                j += 2 if p[j] == "\\" else 1
            if j >= n or p[j] != '"':
                return None  # a string that does not close on its line
            out.append("\x03" if p[i + 1:j] in ("/dev/stdout", "/dev/stderr") else "\x01")
            i, prev, word = j + 1, "x", ""
            continue
        if c == "/" and not (prev and (prev.isalnum() or prev in "_.)]$x")
                             and word not in _AWK_REGEX_AFTER_WORD):
            eol = p.find("\n", i)
            eol = n if eol < 0 else eol
            j = i + 1
            while j < eol and p[j] != "/":
                if p[j] == "[":  # a bracket expression may hold a /
                    k = p.find("]", j + 2, eol)
                    if k < 0:
                        return None  # a bracket that does not close on its line
                    j = k + 1
                else:
                    j += 2 if p[j] == "\\" else 1
            if j >= eol:
                return None  # a regex that does not close on its line
            out.append("\x02")
            i, prev, word = j + 1, "x", ""
            continue
        if c == "#":
            j = p.find("\n", i)
            i = n if j < 0 else j
            continue
        out.append(c)
        if c.isalnum() or c == "_":
            word = word + c if word and (p[i - 1].isalnum() or p[i - 1] == "_") else c
        elif c not in " \t":
            word = ""
        if c not in " \t":
            prev = c
        i += 1
    return "".join(out)


def awk_program_changes(p: str):
    """"code" when the program runs a command or loads code, "write" when it
    writes a file (print > or >>, other than to /dev/stdout or /dev/stderr),
    else None. Strings, regexes and comments are data. Linear in the length."""
    p = awk_strip(p)
    if p is None:
        return "code"  # not sure how to read it
    # a print statement goes on after a line ending in , \ && or ||
    p = re.sub(r"(,|\\|&&|\|\|)[ \t]*\n", r"\1 ", p)
    p = _AWK_STD_OUT.sub(" ", p).replace("||", " ")
    if _AWK_RUNS.search(p):
        return "code"
    if ">>" in p:
        return "write"
    for seg in re.split(r"[;{}\n]", p):
        m = re.search(r"\bprintf?\b", seg)
        if not m:
            continue
        rest, level = seg[m.end():], 0
        if "|" in rest:
            return "code"  # print ... | cmd
        for ch in rest:  # a > outside parentheses redirects print to a file
            level += (ch == "(") - (ch == ")")
            if ch == ">" and level <= 0:
                return "write"
    return None


def curl_changes(args: list, assigns: dict, depth: int) -> bool:
    i = 0
    while i < len(args):
        w = args[i]
        nxt = args[i + 1] if i + 1 < len(args) else ""
        if w.startswith("--"):
            name, eq, val = w.partition("=")
            if name in CURL_FILE_OUTPUT or name in ("--request", "--write-out"):
                if not eq:
                    val, i = nxt, i + 1
            if name == "--request" and val.upper() not in ("GET", "HEAD"):
                return True
            if name in CURL_FILE_OUTPUT and not output_ok(val, assigns):
                return True
            if name == "--write-out" and "%output{" in val:
                return True
            if name.startswith(("--data", "--form", "--expand-")) or name in (
                    "--json", "--upload-file", "--remote-name", "--remote-name-all",
                    "--config", "--quote"):
                return True
        elif len(w) > 1 and w[0] == "-":
            for k, ch in enumerate(w[1:]):
                if ch in "dFTOKQ":
                    return True  # data, form, upload, remote name, config, ftp quote
                if ch in CURL_VALUE:
                    val = w[k + 2:]
                    if not val:
                        val, i = nxt, i + 1
                    if ch == "X" and val.upper() not in ("GET", "HEAD"):
                        return True
                    if ch in "oDc" and not output_ok(val, assigns):
                        return True  # output, dump header, cookie jar
                    if ch == "w" and "%output{" in val:
                        return True
                    break
        i += 1
    return False


def wget_changes(args: list, assigns: dict, depth: int) -> bool:
    """wget saves a file unless output goes to stdout, /dev/null or /tmp."""
    out_ok, spider, i = None, False, 0
    while i < len(args):
        w = args[i]
        nxt = args[i + 1] if i + 1 < len(args) else ""
        if w.startswith("--"):
            name, eq, val = w.partition("=")
            if long_hit(name, WGET_FILE_OUTPUT | {"--method", "--output-document"}) and not eq:
                val, i = nxt, i + 1
            if long_hit(name, {"--post-data", "--post-file", "--body-data", "--body-file"}):
                return True
            if long_hit(name, {"--method"}) and val.upper() not in ("GET", "HEAD"):
                return True
            if name == "--spider":
                spider = True
            if long_hit(name, {"--output-document"}):
                out_ok = output_ok(val, assigns)
            if long_hit(name, WGET_FILE_OUTPUT) and not output_ok(val, assigns):
                return True
        elif len(w) > 1 and w[0] == "-":
            for k, ch in enumerate(w[1:]):
                if ch in WGET_VALUE:
                    val = w[k + 2:]
                    if not val:
                        val, i = nxt, i + 1
                    if ch == "O":
                        out_ok = output_ok(val, assigns)
                    elif ch in "oaP" and not output_ok(val, assigns):
                        return True
                    break
        i += 1
    return not spider and out_ok is not True


def find_changes(args: list, assigns: dict, depth: int) -> bool:
    """-delete, -fprint/-fls, or an -exec/-ok command that changes things. One
    pass: a nested find's own -exec starts the next inner command."""
    inner = None
    for w in args + [";"]:
        if inner is not None:
            nested = bool(inner) and inner[0][0].rsplit("/", 1)[-1].lower() == "find"
            if w in (";", "+") or (nested and w in ("-exec", "-execdir", "-ok", "-okdir")):
                if inner and monitor_cmd_changes(inner, assigns, depth):
                    return True
                inner = [] if w not in (";", "+") else None
            else:
                inner.append((w, False))
        elif w == "-delete" or w.startswith(("-fprint", "-fls")):
            return True
        elif w in ("-exec", "-execdir", "-ok", "-okdir"):
            inner = []
    return False


def kill_changes(args: list, assigns: dict, depth: int) -> bool:
    return not (args[:1] == ["-0"] or args[:2] in (["-s", "0"], ["-n", "0"]))


def tool_changes(cmd: str, args: list) -> bool:
    """docker, helm, npm, ...: deny unless a read-only subcommand or a version flag."""
    if not args or (len(args) == 1 and args[0] in VERSION_FLAGS):
        return False
    if cmd == "docker":
        pos, rest = first_positionals(args, MONITOR_TOOL_VALUE["docker"], 1)
        if pos == ["compose"]:
            sub, _ = first_positionals(rest, _DOCKER_COMPOSE_VALUE, 1)
            return not (sub and sub[0] in _DOCKER_COMPOSE_READS)
    pos, _ = first_positionals(args, MONITOR_TOOL_VALUE.get(cmd, set()), 2)
    if not pos:
        return True
    reads = MONITOR_READ_SUBS[cmd]
    if pos[0] in reads or " ".join(pos[:2]) in reads:
        return cmd == "go" and pos[0] == "env" and any(w in ("-w", "-u") for w in args)
    return True


def rescan(text: str, assigns: dict, depth: int) -> bool:
    if depth >= MAX_RESCAN_DEPTH:
        return True  # nested too deep to follow: deny
    if is_ansi(text):
        return runs_code()  # $'...' escapes: the code is not the text seen here
    return monitor_changes(text, depth + 1, assigns)


# Inline code: `sh|bash|zsh|dash|ksh -c STRING` (other flags may come first:
# -lc, -ec, -o pipefail -c), `eval STRING`, `cmd /c STRING` and
# `powershell|pwsh -Command STRING` get the same Monitor scan on STRING, in
# strict mode: a command word holding a $ expansion is refused. STRING is
# refused outright when it cannot be read as literal code: the outer shell
# expands something in it ($x, ${x}, $( ) or backticks outside single
# quotes), it holds a {} placeholder (xargs -I, find -exec), the shell reads
# a start-up file first (-i, --rcfile, --init-file), for cmd a %, ^ or !
# (expansions and escapes), for PowerShell a $, a backtick or
# -EncodedCommand, and for cmd and PowerShell a word that names an agent CLI
# or a launcher (start, Start-Process, iex, ...). cmd and PowerShell text is
# scanned with each \ read as / and without the @ that hides a command's echo.
_STRICT = "\0inline"  # an assigns key no shell variable can have
_POSIX_SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
_SHELL_RC_OPTS = {"--rcfile", "--init-file"}
_WIN_LAUNCHERS = {"start", "call", "iex", "invoke-expression", "start-process", "saps",
                  "invoke-command", "icm", "invoke-item", "ii", "start-job", "sajb"}
_UNREADABLE = ("", "unreadable")
_WIN_SWITCH = re.compile(r"(//|/|-)[ck]", re.I)


def join_words(words: list) -> str:
    """The words joined by spaces; an _Exp when any of them is one."""
    text = " ".join(words)
    if any(isinstance(w, _Exp) for w in words):
        text = _Exp(text)
        text.lit, text.parts = "", []
    elif any(is_ansi(w) for w in words):
        text = _Ansi(text)
    return text


def inline_code(name: str, args: list):
    """(STRING, kind) when this command runs inline code, _UNREADABLE when it
    runs code that cannot be read, None when it runs none (a script path)."""
    if name in _POSIX_SHELLS:
        c, i = False, 0
        while i < len(args):
            w = args[i]
            if w in ("-", "--"):
                i += 1
                break
            if len(w) > 1 and w[0] in "-+":
                if w.startswith("--"):
                    if w.split("=", 1)[0] in _SHELL_RC_OPTS:
                        return _UNREADABLE  # reads that start-up file first
                    i += 1
                    continue
                if w[0] == "-" and "i" in w[1:]:
                    return _UNREADABLE  # interactive: reads ~/.bashrc or ~/.zshrc first
                c = c or "c" in w[1:]
                if "o" in w[1:] or "O" in w[1:]:
                    if i + 1 < len(args) and args[i + 1].lower() == "interactive":
                        return _UNREADABLE
                    i += 1  # the option name
                i += 1
                continue
            break
        return (args[i], "sh") if c and i < len(args) else None
    if name == "cmd":
        for k, w in enumerate(args):
            m = _WIN_SWITCH.match(w)
            if m:
                rest = ([w[m.end():]] if w[m.end():] else []) + args[k + 1:]
                return join_words(rest), "cmd"
        return None
    if name in ("powershell", "pwsh"):
        for k, w in enumerate(args):
            key = w.lower().lstrip("-/").split(":", 1)[0]
            if not w[:1] in "-/" or not key:
                continue
            if "command".startswith(key):
                return join_words(args[k + 1:]), "ps"
            if key in ("e", "ec") or (key.startswith("en") and "encodedcommand".startswith(key)):
                return _UNREADABLE
            if "file".startswith(key):
                return None  # a script: refused as one
        return (join_words(args), "ps") if args else None
    return None


def inline_unreadable(text: str, kind: str) -> bool:
    if isinstance(text, _Exp) or is_ansi(text) or "{}" in text:
        return True  # the outer shell or xargs/find puts text in it
    if kind == "cmd" and any(ch in text for ch in "%^!"):
        return True
    if kind == "ps" and ("$" in text or "`" in text):
        return True
    if kind in ("cmd", "ps"):
        words = re.split(r"[\s\"'&|;(){}<>,]+", text)
        return any(_cli_name(w.lstrip("@")) in AGENT_CLIS
                   or _cli_name(w.lstrip("@")) in _WIN_LAUNCHERS for w in words if w)
    return False


def inline_changes(text: str, kind: str, assigns: dict, depth: int) -> bool:
    if kind == "unreadable" or inline_unreadable(text, kind):
        return runs_code()
    if kind in ("cmd", "ps"):
        text = re.sub(r"(^|[\s&|;(])@+", r"\1", text.replace("\\", "/"))
    return rescan(text, dict(assigns, **{_STRICT: set()}), depth)


# Tools that run code through a subcommand (`uv run`, `bundle exec`, ...):
# refused when any of their words is one of these.
CODE_SUBCOMMANDS = {
    "uv": {"run"}, "pipx": {"run"}, "poetry": {"run", "shell"}, "pdm": {"run"},
    "hatch": {"run", "shell"}, "conda": {"run"}, "mamba": {"run"}, "micromamba": {"run"},
    "pipenv": {"run", "shell"}, "pyenv": {"exec"}, "mise": {"exec", "x", "run", "r"},
    "asdf": {"exec"}, "rbenv": {"exec"}, "bundle": {"exec"}, "bundler": {"exec"},
    "direnv": {"exec"}, "nix": {"run", "shell", "develop"},
}
# Wrappers whose options the scan knows in full; any other option is refused.
# (flags, options with a value, options whose value is inline shell code,
# what the first word after the options is: "file" a file it writes, "lock"
# a lock file it creates or an fd, None the command). Flags None: any other
# -WORD is a flag (arch's -x86_64, -arm64, ...).
STRICT_WRAPPERS = {
    "script": ({"-a", "-d", "-e", "-F", "-k", "-p", "-q", "-r", "-f", "--append",
                "--return", "--flush", "--force", "--quiet"},
               {"-t", "-E", "--echo", "-I", "--log-in", "-O", "--log-out", "-B", "--log-io",
                "-T", "--log-timing", "-m", "--logging-format", "-o", "--output-limit"},
               {"-c", "--command"}, "file"),
    "flock": ({"-s", "--shared", "-x", "-e", "--exclusive", "-u", "--unlock", "-n", "--nb",
               "--nonblock", "-o", "--close", "-F", "--no-fork", "--verbose", "--fcntl"},
              {"-w", "--wait", "--timeout", "-E", "--conflict-exit-code"},
              {"-c", "--command"}, "lock"),
    "setsid": ({"-c", "--ctty", "-f", "--fork", "-w", "--wait"}, set(), set(), None),
    "unbuffer": ({"-p"}, set(), set(), None),
    "entr": ({"-a", "-c", "-d", "-n", "-p", "-r", "-s", "-z"}, set(), set(), None),
    "arch": (None, {"-arch", "-d", "-e"}, set(), None),
    "xcrun": (None, {"-sdk", "--sdk", "-toolchain", "--toolchain"}, set(), None),
    # doas -s (a shell), chpst -e (variables from files) and -/ (chroot),
    # strace/ltrace -o (a file, or |command), -E, -F, -l: not known, refused
    "doas": ({"-n", "-L"}, {"-u", "-C"}, set(), None),
    "chpst": ({"-v", "-P", "-0", "-1", "-2"},
              {"-u", "-U", "-b", "-n", "-l", "-L", "-m", "-d", "-o", "-p", "-f", "-c"},
              set(), None),
    "sandbox-exec": (set(), {"-f", "-n", "-p", "-D"}, set(), None),
    "strace": ({"-c", "-C", "-d", "-D", "-f", "-ff", "-F", "-h", "-i", "-k", "-q", "-qq", "-r",
                "-t", "-tt", "-ttt", "-T", "-v", "-V", "-x", "-xx", "-y", "-yy", "-z", "-Z",
                "-w", "-n", "-Y"},
               {"-e", "-p", "-s", "-u", "-a", "-b", "-I", "-O", "-P", "-S", "-X", "-U"},
               set(), None),
    "ltrace": ({"-b", "-c", "-C", "-f", "-h", "-i", "-r", "-S", "-t", "-tt", "-ttt", "-T",
                "-V", "-L"},
               {"-a", "-A", "-D", "-e", "-n", "-p", "-s", "-u", "-x", "-w"}, set(), None),
}
# GNU coreutils names (Homebrew's g prefix) of MONITOR_WRAPPERS.
_GNU_WRAPPERS = {"genv": "env", "gnice": "nice", "gnohup": "nohup", "gstdbuf": "stdbuf",
                 "gtimeout": "timeout", "gxargs": "xargs"}
# Programs whose subcommand runs the command after it: (subcommand, flags,
# options with a value, operands before the command, "--" required). With
# "--" required, the command is what follows "--" and an option whose name
# holds file, command, cmd, shell or exec is refused; otherwise any option
# not listed is refused. No command after them: they start a shell, refused.
SUB_WRAPPERS = {
    "limactl": ("shell", {"--debug", "--tty", "--reconnect", "--start", "--preserve-env"},
                {"--workdir", "--log-level"}, 1, False),
    "aws-vault": ("exec", {"-n", "--no-session", "-j", "--json", "--lazy", "--stdout",
                           "--debug", "--ec2-server", "--ecs-server", "-s", "--server"},
                  {"-d", "--duration", "--region", "-t", "--mfa-token", "--prompt",
                   "--backend", "--keychain", "--pass-prefix", "--file-dir"}, 1, False),
    "op": ("run", None, None, 0, True),
    "doppler": ("run", None, None, 0, True),
    "infisical": ("run", None, None, 0, True),
}
_SUB_WRAPPER_RUNS = re.compile(r"file|command|cmd|shell|exec", re.I)
_SOPS_EXEC = ({"--background", "--no-fifo", "--pristine", "--same-process"},
              {"--user", "--input-type", "--output-type", "--filename"})


def sub_wrapper(name: str, words: list, i: int, assigns: dict, depth: int):
    """For a SUB_WRAPPERS, su or sops word at i: -1 when this use runs no
    command (not the subcommand), True to refuse, None when it runs only
    inline code that passed, else the index of the command it runs."""
    if name in SUB_WRAPPERS:
        sub = SUB_WRAPPERS[name][0]
        if i + 1 >= len(words) or words[i + 1][0] != sub:
            if i + 1 < len(words) and words[i + 1][0].startswith("-") \
                    and any(w == sub for w, _ in words[i + 2:]):
                return runs_code()  # global options before the subcommand: not read here
            return -1
    rest = [w for w, _ in words[i + 1:]] if name in ("su", "sops") else []
    if name == "su":
        if any(w in ("-", "-l", "--login", "-s") or w.startswith(("--shell", "-s"))
               and not w.startswith("--session") for w in rest):
            return runs_code()  # a login shell's start-up files, or a chosen shell
        codes = [rest[k + 1] if k + 1 < len(rest) else "" for k, w in enumerate(rest)
                 if w in ("-c", "--command", "--session-command")]
        codes += [w.split("=", 1)[1] for w in rest if w.startswith(("--command=",
                                                                     "--session-command="))]
        codes += [w[2:] for w in rest if w.startswith("-c") and len(w) > 2]
        if not codes:
            return runs_code()  # su alone starts the user's shell
        return True if any(inline_changes(c, "sh", assigns, depth) for c in codes) else None
    if name == "sops":
        if not rest or rest[0] not in ("exec-env", "exec-file"):
            return runs_code() if any(w in ("exec-env", "exec-file") for w in rest) else -1
        flags, values = _SOPS_EXEC
        j, ops = 1, []
        while j < len(rest):
            w = rest[j]
            key = w.split("=", 1)[0]
            if w.startswith("-") and not ops:
                if key in values and "=" not in w:
                    j += 2
                    continue
                if key not in flags and key not in values:
                    return runs_code()
            else:
                ops.append(w)
            j += 1
        if len(ops) < 2:
            return runs_code()
        return True if any(inline_changes(c, "sh", assigns, depth) for c in ops[1:]) else None
    sub, flags, values, operands, dd = SUB_WRAPPERS[name]
    j = i + 2
    if dd:
        while j < len(words) and words[j][0] != "--":
            if words[j][0].startswith("-") and _SUB_WRAPPER_RUNS.search(words[j][0]):
                return runs_code()  # an option that runs a command or reads a file
            j += 1
        j += 1
    else:
        while j < len(words):
            w = words[j][0]
            if w == "--":
                # options end; a profile or instance still due comes next,
                # whatever it looks like, and the command after it
                j += 1 + operands
                if operands and j < len(words) and words[j][0] == "--":
                    j += 1  # limactl shell -- NAME -- CMD
                break
            if not w.startswith("-") or w == "-":
                if operands == 0:
                    break
                operands -= 1
                j += 1
                if operands == 0 and j < len(words) and words[j][0] == "--":
                    j += 1
                if operands == 0:
                    break
                continue
            key = w.split("=", 1)[0]
            if key in values and "=" not in w:
                j += 2
            elif key in flags or key in values:
                j += 1
            else:
                return runs_code()  # an option this scan does not know
    if j >= len(words):
        return runs_code()  # no command: it starts a shell
    return j
_SCRIPT_LOGS = {"-I", "--log-in", "-O", "--log-out", "-B", "--log-io", "-T", "--log-timing"}


def strict_wrapper(name: str, words: list, i: int, assigns: dict, depth: int):
    """For a STRICT_WRAPPERS word at i: True to refuse, None when it runs no
    command (or only inline code that passed), else the index of the command."""
    flags, values, inline_opts, first = STRICT_WRAPPERS[name]
    j, inline, seen = i + 1, None, set()
    while j < len(words):
        w = words[j][0]
        if w == "--":
            j += 1
            break
        if not w.startswith("-") or w == "-":
            break
        if w.startswith("--"):
            opts = [w.split("=", 1)]
        elif w in (flags or set()) | values | inline_opts or len(w) == 2 or flags is None:
            opts = [[w]]
        else:  # a cluster such as -qa or -xn
            opts = [["-" + ch] for ch in w[1:]]
        for k, opt in enumerate(opts):
            key = opt[0]
            if key in values or key in inline_opts:
                if len(opt) == 2:
                    val = opt[1]
                elif len(opts) > 1 and k + 1 < len(opts):
                    val = w[k + 2:]  # -tVALUE in a cluster: the rest of the word
                else:
                    j += 1
                    val = words[j][0] if j < len(words) else ""
                if key in inline_opts:
                    inline = val
                elif key in _SCRIPT_LOGS and not write_target_ok(val, assigns, rc=True):
                    return True  # a log file outside /tmp
                break
            if flags is not None and key not in flags:
                return runs_code()  # an option this scan does not know
            seen.add(key)
        j += 1
    if first and j < len(words):
        target = words[j][0]
        if not (first == "lock" and target.isdigit()) \
                and not write_target_ok(target, assigns, rc=True):
            return True  # the file it writes or creates is outside /tmp
        j += 1
        if j < len(words) and words[j][0] in inline_opts:  # flock FILE -c COMMAND
            inline = words[j + 1][0] if j + 1 < len(words) else ""
            j = len(words)
    if name == "entr" and "-s" in seen and j < len(words):
        inline = words[j][0]  # entr -s runs its utility as a shell command
    if inline is not None:
        return inline_changes(inline, "sh", assigns, depth) or None
    if j >= len(words):
        return runs_code() if name == "script" else None  # script alone starts a shell
    return j


def sqlite_changes(args: list, assigns: dict, depth: int) -> bool:
    """sqlite3 dot commands and functions that run programs, load code or
    write files, an -init file, or SQL from stdin (no SQL argument)."""
    text = "\n".join(args)
    if re.search(r"(?m)^\s*\.(shell|system|load|output|once|excel|save|backup|restore|import"
                 r"|read|open|cd|log|trace)\b", text) \
            or re.search(r"\b(load_extension|writefile|edit)\s*\(", text) or "-init" in args:
        return runs_code()
    value = {"-cmd", "-separator", "-newline", "-nullvalue", "-vfs", "-mmap", "-lookaside",
             "-pagecache", "-heap", "-maxsize", "-escape"}
    pos, _ = first_positionals(args, value, 2)
    if len(pos) < 2 and not any(a in ("-version", "--version", "-help", "--help") for a in args):
        return runs_code()  # SQL and dot commands come from stdin
    return False


_TMUX_RUNS = {"new", "new-session", "new-window", "neww", "split-window", "splitw",
              "run-shell", "run", "send-keys", "send", "respawn-pane", "respawnp",
              "respawn-window", "respawnw", "display-popup", "popup", "pipe-pane", "pipep",
              "if-shell", "if", "source-file", "source"}


def tmux_changes(args: list, assigns: dict, depth: int) -> bool:
    if any(a in _TMUX_RUNS or a in ("-c", "-f") for a in args):
        return runs_code()  # starts or sends a command, or reads a config file
    return False


def screen_changes(args: list, assigns: dict, depth: int) -> bool:
    if args and all(a in ("-ls", "-list", "-v", "-version", "--version") for a in args):
        return False
    return runs_code()  # screen -dm CMD, -X, a new session: runs a command


def declares_danger(args: list, assigns: dict, depth: int) -> bool:
    return any(danger_env(w) for w in args) and sets_env()


def hash_changes(args: list, assigns: dict, depth: int) -> bool:
    """hash -p PATH NAME and zsh hash NAME=PATH set which program a name runs."""
    return any(a.startswith("-") and "p" in a[1:] or "=" in a for a in args) and runs_code()


def enable_changes(args: list, assigns: dict, depth: int) -> bool:
    """enable -f FILE NAME loads a builtin from a shared library."""
    return any(a.startswith("-") and "f" in a[1:] for a in args) and runs_code()


# Variables that make a later shell or program run other code: start-up files
# (BASH_ENV, ENV, ZDOTDIR), PS4 under -x, exported functions, the program
# search path, the homes curl reads its configuration from, the loader's
# preload and library paths, interpreter start-up options and paths, and the
# programs git, pagers, editors, browsers and diff tools start (any *PAGER,
# *EDITOR, *ASKPASS, *BROWSER, *EXTERNAL_DIFF, *_COMMAND), less's options and
# input filters, git configuration given in the environment (GIT_CONFIG_COUNT/
# KEY_n/VALUE_n, GIT_CONFIG_PARAMETERS, the other GIT_CONFIG_* files) and a
# repository chosen by GIT_DIR. Only assignments written
# in the command text count: values the session inherits are not read here.
_DANGER_ENV = re.compile(r"(BASH_ENV|ENV|ZDOTDIR|PS4|BASH_FUNC_[^=]*|PATH|path|CURL_HOME"
                         r"|HOME|XDG_CONFIG_HOME|LD_PRELOAD|LD_LIBRARY_PATH"
                         r"|DYLD_INSERT_LIBRARIES|DYLD_LIBRARY_PATH|NODE_OPTIONS|PYTHONPATH"
                         r"|PYTHONSTARTUP|PERL5OPT|PERL5LIB|RUBYOPT|GIT_SSH_COMMAND|GIT_SSH"
                         r"|[A-Za-z0-9_]*(?:PAGER|EDITOR|ASKPASS|BROWSER|EXTERNAL_DIFF|_COMMAND)"
                         r"|VISUAL|LESS|MANOPT|GIT_DIR"
                         r"|GIT_CONFIG[A-Za-z0-9_]*|GIT_EXEC_PATH|LESSOPEN|LESSCLOSE)\+?=")

def danger_env(w: str) -> bool:
    """NAME=VALUE that changes which program runs (_DANGER_ENV); a pager set
    to nothing or to cat (GH_PAGER= , PAGER=cat) runs no other program, and
    GIT_CONFIG_NOSYSTEM only drops a file."""
    if not _DANGER_ENV.match(w):
        return False
    name, _, value = w.partition("=")
    if name == "GIT_CONFIG_NOSYSTEM":
        return False  # only stops git reading the system file
    return not (name.endswith("PAGER") and value in ("", "cat"))


MONITOR_SPECIAL = {"git": git_changes, "gh": gh_changes, "kubectl": kubectl_changes,
                   "sed": sed_changes, "gsed": sed_changes,
                   "curl": curl_changes, "wget": wget_changes, "find": find_changes,
                   "kill": kill_changes, "awk": awk_changes, "gawk": awk_changes,
                   "mawk": awk_changes, "nawk": awk_changes,
                   "sqlite3": sqlite_changes, "tmux": tmux_changes, "screen": screen_changes,
                   "export": declares_danger, "declare": declares_danger,
                   "typeset": declares_danger, "local": declares_danger,
                   "readonly": declares_danger, "hash": hash_changes, "enable": enable_changes,
                   "eval": lambda a, s, d: inline_changes(join_words(a), "sh", s, d),
                   "alias": lambda a, s, d: any(rescan(w.split("=", 1)[1], s, d)
                                                for w in a if "=" in w),
                   "trap": lambda a, s, d: bool(a) and a[0] != "-" and rescan(a[0], s, d)}
_LONE_VAR = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
_SETS = "\0sets"  # assigns key: plain assignment statements seen so far
_TEXT = "\0text"  # assigns key: the text being scanned
_NAMED = "\0named"  # assigns key: how the text names each word (see below)
_SETTERS = "\0setters"  # assigns key: the text runs a builtin that sets a named variable
_VALUE_CACHE = "\0values"  # assigns key: set_value_words per name
# Read programs the Monitor rule knows a variable's value may start with
# (KC="kubectl --kubeconfig $HOME/.kube/x"; $KC get pods).
VALUE_PROGRAMS = {"kubectl", "gh", "git", "docker", "argocd", "curl", "aws", "jq", "yq",
                  "helm", "doctl", "stern", "flux", "tail", "head", "cat", "grep", "egrep",
                  "fgrep", "rg", "ls", "ps", "date", "wc", "sort", "uniq", "cut", "tr",
                  "echo", "du", "df", "stat", "pgrep", "lsof", "dig", "host", "nslookup",
                  "ping", "uptime", "vm_stat", "log", "journalctl", "tailscale"}
# Variables the shell itself sets (a command's last word, read, getopts,
# select, [[ =~ ]], mapfile, coproc, cd, zsh's own): never read as a value.
_SHELL_SET = {"_", "REPLY", "reply", "OPTARG", "OPTIND", "MATCH", "MBEGIN", "MEND", "match",
              "mbegin", "mend", "MAPFILE", "COPROC", "FUNCNAME", "PWD", "OLDPWD", "IFS",
              "LINENO", "SECONDS", "RANDOM", "SRANDOM", "HISTCMD", "PIPESTATUS", "pipestatus",
              "status", "argv", "ERRNO", "funcstack", "EPOCHSECONDS", "EPOCHREALTIME"}
_SHELL_SET_PREFIX = ("BASH_", "ZSH_", "COMP_", "READLINE_")
# Builtins that set or unset a variable named in a word, or run text in this
# shell: where one is the command word (after quotes and backslashes are
# removed), $NAME is not read by its value when the builtin may set NAME.
# NAME_ARG_SETTERS name it in an argument: they count for the names they
# give, or for every name when one of them cannot be read literally.
# printf/print count only with -v, wait only with -p, set only with -A, --
# or a non-option argument. The rest count for every name. The
# `export NAME=VALUE` statement that sets the variable is not counted.
NAME_SETTERS = {"read", "printf", "print", "declare", "typeset", "local", "readonly",
                "export", "unset", "getopts", "mapfile", "readarray", "vared", "zparseopts",
                "set", "integer", "float", "eval", "source", "alias", "let",
                "wait", "sysread", "zstat", "compgen", "zstyle", "zformat", "strftime",
                "zregexparse", "pcre_match", "regexp-replace", "zsocket", "ztcp", "getln",
                "zle", "fc", "coproc", "select", "unhash", "enable", "emulate", "zmodload"}
NAME_ARG_SETTERS = {"read", "declare", "typeset", "local", "readonly", "export", "unset",
                    "getopts", "mapfile", "readarray", "integer", "float", "vared"}
# Options of those that take a value which is not a name.
_SETTER_VALUE_OPTS = {"read": set("dinNptu"), "mapfile": set("dnOsuCc"),
                      "readarray": set("dnOsuCc")}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_COMPUTED = ("computed",)  # setter_names: a name argument not read literally
_ANY_NAME = ("any",)  # setter_names: a nameref, which may set any variable
_ANY_VALUE = "\0value"  # in setter_names' set: a quoted option value, read -t "$T"
_SUBSCRIPT_ASSIGN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\[")
# `.` sources a file only as a command word, after these at most.
_DOT_PREFIXES = {"command", "builtin", "exec", "noglob", "nocorrect", "-", "time"}
MAX_VALUE_WORDS = 32
MAX_VALUE_CHARS = 512
# A parameter expansion that assigns or names a variable indirectly:
# ${K=x}, ${K:=x}, ${K::=x}, ${(P)N}, ${!N}.
_INDIRECT = re.compile(r"\$\{[^{}]*?(?:=|\()|\$\{!")
_IFS_SET = re.compile(r"(?<![A-Za-z0-9_$])IFS(?:\[[^]]*\])?\+?=(?!\S*[ \t]+read\b)|\b(?:for|select)\s+IFS\b")
_BRACED_NAME = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_VALUE_EXP = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}|\$[A-Za-z_][A-Za-z0-9_]*")


def value_word(x: str):
    """A word of a variable's value as the shell gives it to the program: a
    $NAME or ${NAME} in it is an expansion, as the checkers see one."""
    if "$" not in x:
        return x
    w = _Exp(x)
    w.parts = [_X(m.group(0)) for m in _VALUE_EXP.finditer(x)]
    w.lit = _VALUE_EXP.sub("\0", x)
    w.ansi = False
    return w


def set_value_words(word, assigns: dict):
    """A command word that is one variable ($K, ${K}, "$K") stands for its
    value, split into words, only when all of these hold: K is set exactly
    once in the text, by a plain assignment statement at the top level, not
    in a condition or loop, before this command (_SET); the text names K
    nowhere else than that assignment and $K or ${K} (no read, for, select,
    unset, declare -n, ${K=}, K+=, K[...], a prefix assignment); K is not a
    variable the shell sets itself; no builtin that sets a named variable
    (NAME_SETTERS) and no indirect or assigning expansion appears in the
    text; IFS is not set; the value has at most MAX_VALUE_WORDS words and
    MAX_VALUE_CHARS characters, no $( ) or backtick, no glob or brace
    character, and its first word is one of VALUE_PROGRAMS. None otherwise.
    The caller also judges the words after $K as a command (K empty)."""
    if not isinstance(word, _Exp) or word.lit != "\0" or _STRICT in assigns \
            or "IFS" in assigns:
        return None
    m = _LONE_VAR.fullmatch(word.parts[0]) if len(word.parts) == 1 else None
    name = m and (m.group(1) or m.group(2))
    if not name or name in _SHELL_SET or name.startswith(_SHELL_SET_PREFIX):
        return None
    setters = assigns.get(_SETTERS) or (True, ())
    if setters[0] or name in setters[1]:
        return None  # a builtin command may set it
    value = assigns.get(_SETS, {}).get(name)
    if not value:
        return None
    cache = assigns.setdefault(_VALUE_CACHE, {})
    key = (name, value)
    if key not in cache:
        cache[key] = value_ok(name, value, assigns)
    return [value_word(x) for x in value.split()] if cache[key] else None


def value_ok(name: str, value: str, assigns: dict) -> bool:
    ws = value.split()
    bare = _BRACED_NAME.sub("", value)  # ${NAME} is $NAME; ${NAME:-x}, ${!N} keep a brace
    if not ws or len(ws) > MAX_VALUE_WORDS or len(value) > MAX_VALUE_CHARS \
            or "$(" in value or "`" in value or any(ch in bare for ch in "*?[]{}\\"):
        return False
    if ws[0] not in VALUE_PROGRAMS:
        return False
    if "$" in value and ("$" in _LONE_VAR.sub("", value) or not all(
            inner_value_ok(m.group(1) or m.group(2), assigns) for m in _LONE_VAR.finditer(value))):
        return False  # $1, $*, $?: not a plain name
    text = assigns.get(_TEXT, "")
    if "${" in text and _INDIRECT.search(text):
        return False
    return named_only_as_set_and_use(name, assigns)


def inner_value_ok(name: str, assigns: dict, inherited: bool = True) -> bool:
    """A $NAME inside a variable's value: NAME is not set in the text (an
    inherited value such as $HOME), or is set once, before, to a literal
    with no whitespace, glob or expansion (NS=prod)."""
    named_only_as_set_and_use(name, assigns)  # fills the table
    sets, bad = assigns[_NAMED].get(name, (0, False))
    if bad or name in _SHELL_SET or name.startswith(_SHELL_SET_PREFIX):
        return False
    if sets == 0:
        return name not in assigns.get(_SETS, {})
    v = assigns.get(_SETS, {}).get(name)
    if inherited and isinstance(v, str) and "$" in v:  # KC=$HOME/.kube/x: one more level
        v = _LONE_VAR.sub(lambda m: "" if inner_value_ok(m.group(1) or m.group(2), assigns,
                                                         False) else "$", v) or "x"
    return sets == 1 and bool(v) and isinstance(v, str) and not any(
        ch in v for ch in " \t\n*?[]{}$`\\'\"\0")


def named_only_as_set_and_use(name: str, assigns: dict) -> bool:
    """The text names NAME only as $NAME, ${NAME} and one NAME=. One pass over
    the text for every name, kept in assigns."""
    table = assigns.get(_NAMED)
    if table is None:
        text, table = assigns.get(_TEXT, ""), {}
        for m in re.finditer(r"[A-Za-z0-9_]+", text):
            a, b = m.start(), m.end()
            sets, bad = table.get(m.group(0), (0, False))
            if text[a - 1:a] == "$" or (text[a - 2:a] == "${" and text[b:b + 1] == "}"):
                pass  # $K or ${K}
            elif text[a - 1:a] == "-" and text[a - 2:a - 1] in ("", " ", "\t", "\n", "'", '"') \
                    and b - a == 1:
                pass  # an option letter: gh -R
            elif text[b:b + 1] == "=":
                sets += 1
            else:
                bad = True
            table[m.group(0)] = (sets, bad)
        assigns[_NAMED] = table
    sets, bad = table.get(name, (0, True))
    return sets == 1 and not bad


def monitor_cmd_changes(words: list, assigns: dict, depth: int = 0, rest: bool = False) -> bool:
    """True if this simple command (list of (word, plain)) clearly changes
    things or runs code. rest: read its first word as main did (_ARR)."""
    starts, seen = [(0, 0, rest)], set()
    while starts:
        i, nest, rest = starts.pop()
        if (i, rest) in seen:
            continue
        seen.add((i, rest))
        if command_at(words, i, nest, assigns, depth, starts, rest):
            return True
    return False


def command_at(words, i, nest, assigns, depth, starts, rest=False) -> bool:
    """rest: the words after a $K command word, read as main read them when K
    is empty: their first word is not refused for being a path, a script
    name, a glob or an expansion (main allowed those); every other check
    applies."""
    replace = set()  # xargs -I/-J/--replace strings: input text goes into the command
    first = rest
    while True:
        while i < len(words):
            w, plain = words[i]
            if _ASSIGN_WORD.match(w) or _ASSIGN_SUBSCRIPT.match(w) \
                    or (plain and w in MONITOR_KEYWORDS):
                if danger_env(w):
                    return sets_env()
                i += 1
            elif plain and w == "function":
                i += 2  # function NAME { ... }
            else:
                break
        if i >= len(words):
            return False
        word = words[i][0]
        if is_ansi(word):
            return runs_code()  # $'...' escapes: the program is not the text seen here
        if "$" in word and first:
            starts.append((i + 1, nest, True))  # main's reading: the expansion may be empty
            if isinstance(word, _Exp) and not word.lit.replace("\0", "").strip():
                return False
            return runs_code()  # part expansion, part text: the program is not known here
        if "$" in word:
            # The words after it are judged as a command (the variable may be
            # empty, as main reads it), and the variable by its value: both
            # must pass.
            starts.append((i + 1, nest, True))
            value = set_value_words(word, assigns)
            if value is None:
                return runs_code()  # an expansion names the program: it can run anything
            # checked once as the command it stands for; its first word is a
            # read program, so this does not come back here
            words, i = [(x, "$" not in x) for x in value] + words[i + 1:], 0
            continue
        if any(ch in word for ch in "{}*?[") and word not in ("[", "[[") \
                and not isinstance(word, _Quoted) and not first:
            return runs_code()  # a brace or glob pattern: the program is not known here
        if word == "{}" or any(r in word for r in replace):
            return runs_code()  # find -exec '{}', xargs -I % %: the input names the program
        name = word.rsplit("/", 1)[-1].lstrip("=").lower()  # zsh =cmd is cmd's path
        name = _GNU_WRAPPERS.get(name, name)
        if name in SUB_WRAPPERS or name in ("su", "sops"):
            r = sub_wrapper(name, words, i, assigns, depth)
            if r != -1:
                nest += 1
                first = False
                if r is True or r is None:
                    return bool(r)
                i = r
                continue
        if name in STRICT_WRAPPERS:
            nest += 1
            first = False
            r = strict_wrapper(name, words, i, assigns, depth)
            if r is True or r is None:
                return bool(r)
            i = r
            continue
        if name not in MONITOR_WRAPPERS:
            break
        nest += 1
        first = False
        if nest > MAX_WRAPPER_NESTING:
            return True  # wrappers nested this deep: deny
        opts, j = MONITOR_WRAPPERS[name], i + 1
        if name == "command" and words[j:j + 1] and words[j][0] in ("-v", "-V"):
            return False  # only looks a name up
        while j < len(words):
            w = words[j][0]
            if name == "env" and (_ASSIGN_WORD.match(w) or "=" in w[1:] and w[0] != "-"):
                if danger_env(w):  # env takes any NAME=VALUE, BASH_FUNC_x%%= too
                    return sets_env()
                j += 1
            elif w == "--":
                j += 1
                break
            elif w.startswith("-") and w != "-":
                if name == "xargs" and (w[:2] in ("-I", "-i", "-J") or w.startswith("--replace")):
                    val = w.split("=", 1)[1] if "=" in w else w[2:] if w[:2] != "--" else ""
                    if not val and w[:2] in ("-I", "-J"):
                        val = words[j + 1][0] if j + 1 < len(words) else ""
                    replace.add(val or "{}")
                if name == "env" and (w in ("-S", "--split-string") or w.startswith(("--split-string=", "-S"))):
                    if is_ansi(w) or (w in ("-S", "--split-string") and j + 1 < len(words)
                                      and is_ansi(words[j + 1][0])):
                        return runs_code()  # $'...' escapes: not the text seen here
                    val = w.split("=", 1)[1] if "=" in w else (
                        w[2:] if len(w) > 2 and not w.startswith("--") else
                        (words[j + 1][0] if j + 1 < len(words) else ""))
                    if rescan(val, assigns, depth):
                        return True  # env -S runs its string as a command
                    j += 1 if (len(w) > 2 and not w.startswith("--split-string")) or "=" in w else 2
                else:
                    j += 2 if w in opts else 1
            else:
                break
        if name in ("timeout", "gtimeout") and j < len(words):
            j += 1  # the duration
        i = j
    args = [w for w, _ in words[i + 1:]]
    # A function of the same name may be defined in the text; the name is
    # checked as the program all the same (the body is scanned on its own).
    inline = inline_code(_cli_name(word), args)
    if agent_cli_runs(word, args) or (inline is None and code_runs(word, args, paths=not first)) \
            or (name in CODE_SUBCOMMANDS and any(a in CODE_SUBCOMMANDS[name] for a in args)) \
            or (inline is not None and replace):
        return runs_code()  # an agent CLI, an interpreter, a script, xargs into code
    if inline is not None:
        return inline_changes(inline[0], inline[1], assigns, depth)
    if name == "watch":
        rest, k = args, 0
        while k < len(rest) and rest[k].startswith("-"):
            k += 2 if rest[k] in ("-n", "--interval", "-q", "--equexit") else 1
        return rescan(join_words(rest[k:]), assigns, depth)
    if name in MONITOR_SPECIAL:
        return bool(MONITOR_SPECIAL[name](args, assigns, depth))
    if name in TMP_OPERAND_CMDS:
        return not tmp_operands_only(name, args, assigns, rc=True)
    if name in MONITOR_READ_SUBS:
        return tool_changes(name, args)
    return name in MONITOR_CHANGING


def tmp_operands_only(cmd: str, args: list, assigns: dict, rc=False) -> bool:
    """rm, mv, cp, touch, mkdir whose every path operand is under /tmp."""
    opts, operands, i, ended = TMP_OPERAND_CMDS[cmd], [], 0, False
    while i < len(args):
        w = args[i]
        if ended or not w.startswith("-") or w == "-":
            operands.append(w)
        elif w == "--":
            ended = True
        elif cmd in ("cp", "mv") and ("t" in w and w[1] != "-" or long_hit(w, {"--target-directory"})):
            v = w.partition("=")[2] if w[1] == "-" else w[w.index("t") + 1:]  # -vt/etc
            if v:
                operands.append(v)
            elif i + 1 < len(args):
                operands.append(args[i + 1])
                i += 1
        elif w in opts:
            i += 1  # that option's value
        i += 1
    if cmd != "mkdir" and any(o.endswith(("/", "/.")) for o in operands):
        return False  # a trailing slash follows a symlink out of /tmp
    return bool(operands) and all(write_target_ok(o, assigns, False, rc) for o in operands)  # no /dev/stdin copy


def monitor_changes(command: str, depth: int = 0, outer: dict = None) -> bool:
    """True if the Monitor command clearly runs something that changes things."""
    cmds, targets, poisoned = scan_lenient(command, depth, top=True)
    assigns = scan_assigns(cmds, poisoned)
    for name, values in (outer or {}).items():
        if name in (_SETS, _TEXT, _NAMED, _SETTERS, _VALUE_CACHE):
            continue  # a new shell, or text run elsewhere: not this text's statements
        if name not in assigns:
            assigns[name] = values
        elif assigns[name] is not None and values is not None:
            assigns[name] = assigns[name] | values
        else:
            assigns[name] = None
    if _UNREAD in poisoned or arith_from_literal(command):
        return runs_code()  # text the scan cannot read, or arithmetic that may run one
    if not all(write_target_ok(t, assigns, rc=True) for t in set(targets)):
        return True
    # Plain assignment statements seen so far, in scan order (see command_at).
    sets = assigns[_SETS] = {}
    assigns[_TEXT] = command
    assigns.pop(_NAMED, None)
    assigns.pop(_VALUE_CACHE, None)
    assigns[_SETTERS] = names_set_by_builtins(cmds, 0, assigns)
    if "IFS" in assigns[_SETTERS][1] or "IFS" in command and _IFS_SET.search(command):
        assigns[_SETTERS] = (True, assigns[_SETTERS][1])  # IFS set any way: no value is read
    danger = sets_danger_names(cmds, assigns)
    if danger:
        return sets_env() if danger == "env" else runs_code()
    for words in cmds:
        if words[0][0] == _SET:
            name, _, value = words[1][0].partition("=")
            sets[name] = None if name in sets else value  # a second one: not known
        elif words[0][0] == _FN_RESET:
            sets.clear()  # heredoc bodies expand where they appear, not here
        elif words[0][0] == _FN:
            continue  # a definition; its body is scanned as commands
        elif words[0][0] == _ARR:
            if array_line_main_refused(words[1:]) \
                    and monitor_cmd_changes(words[1:], assigns, depth, rest=True):
                return True  # array elements, read as main read them
        elif monitor_cmd_changes(words, assigns, depth):
            return True
    return False


def array_line_main_refused(words: list) -> bool:
    """A line of array elements main may have refused, reading it as a
    command: its first word holds an expansion or is a program main checked
    (a change, a checked tool, a wrapper). Program names as data
    (arr=(python3 node)) are not checked."""
    k = 0  # leading keywords (a=(if rm -rf y), a=(! rm), a=(function f rm)): main read past them
    while k < len(words) and words[k][1] and (words[k][0] in _AT_CMD_WORDS
                                              or words[k][0] == "function"):
        k += 2 if words[k][0] == "function" else 1
    w = words[k][0] if k < len(words) else ""
    if "$" in w or "`" in w:
        return True
    name = _GNU_WRAPPERS.get(w.rsplit("/", 1)[-1].lstrip("=").lower(),
                             w.rsplit("/", 1)[-1].lstrip("=").lower())
    return name in MONITOR_CHANGING or name in MONITOR_SPECIAL or name in TMP_OPERAND_CMDS \
        or name in MONITOR_READ_SUBS or name in MONITOR_WRAPPERS or name in STRICT_WRAPPERS \
        or name in SUB_WRAPPERS or name in ("su", "sops", "watch") or _ASSIGN_WORD.match(w) is not None


def setter_names(words: list, k: int, nums=()):
    """For the setter command word at k: None when it sets no variable, True
    when it may set any, else the set of names it sets. nums: names set once
    before, unconditionally, to a literal number."""
    head, args = words[k][0], words[k + 1:]
    texts = [w.lit if isinstance(w, _Exp) else (None if isinstance(w, _Ansi) else str(w))
             for w, _ in args]
    if head in ("printf", "print", "wait"):
        flag = "p" if head == "wait" else "v"
        for j, t in enumerate(texts):
            if t is None or "\0" in t:
                if t and t.startswith("-") and flag in t.split("\0", 1)[0][1:]:
                    return _COMPUTED  # -v"$n": an explicit -v with a computed name
                if head != "wait" and (t is None or t.startswith("\0")) and j + 1 < len(texts):
                    return True  # o=-v; printf $o "$n": may be an option and a name
                return None  # a format, message or process id: not an option read here
            if t == "--" or not t.startswith("-") or t == "-":
                return None
            if flag in t[1:]:
                if not t.endswith(flag) or j + 1 >= len(texts):
                    return _COMPUTED
                n = texts[j + 1]
                return {n} if n and _IDENT.fullmatch(n) else _COMPUTED  # -v "$n"
        return None
    if head == "set":
        skip = False
        for t in texts:
            if t is None or "\0" in t:
                return True
            if skip:
                skip = False
                continue
            if t in ("-", "--") or not t.startswith(("-", "+")) or "A" in t:
                return True  # positional parameters or a zsh array set
            skip = t.endswith("o")  # -o NAME, -euo NAME: an option name follows
        return None
    if head not in NAME_ARG_SETTERS:
        return True
    names, opts, operands, options = set(), _SETTER_VALUE_OPTS.get(head, set()), 0, True
    j = 0
    while j < len(texts):
        t = texts[j]
        j += 1
        if t is None:
            return _COMPUTED
        if options and t == "--":
            options = False
            continue
        if options and t.startswith(("-", "+")) and len(t) > 1 and "\0" not in t:
            letters = t[1:]
            if t[0] == "-" and "n" in letters and head in ("declare", "typeset", "local"):
                return _ANY_NAME  # a nameref: assigning it sets whatever it names
            for x, ch in enumerate(letters):
                if ch in opts:  # its value: the rest of the word, or the next word
                    if x == len(letters) - 1 and head == "read" and ch in "tnNp" and j < len(texts):
                        w, v = args[j][0], texts[j]  # zsh: -t takes a value only if it starts
                        m = isinstance(w, _Exp) and w.lit == "\0" and _LONE_VAR.fullmatch(w)  # with a digit
                        if v is None or "\0" in v:
                            if not (m and (m.group(1) or m.group(2)) in nums):
                                return _COMPUTED  # zsh: read -t "$t" may name PATH
                        elif not v[:1].isdigit():
                            break  # zsh: read -t PATH: a name
                        j += 1
                    elif x == len(letters) - 1:
                        if j < len(texts) and (texts[j] is None or "\0" in texts[j]):
                            if getattr(args[j][0], "splits", texts[j] is not None) or any(
                                    "@" in x for x in getattr(args[j][0], "parts", ())):
                                return _COMPUTED  # read -n $b, "${b[@]}": may split into names
                            names.add(_ANY_VALUE)  # read -n "$b": no $K is read by value
                        j += 1
                    break
            continue
        options = head in ("declare", "typeset", "local", "readonly", "export",
                           "integer", "float", "unset")  # options may follow names there
        operands += 1
        if head == "getopts" and operands == 1:
            continue  # the option string, not a name
        n = t.split("=", 1)[0] if head in ("declare", "typeset", "local", "readonly", "export",
                                            "integer", "float") else t
        if head == "unset" and "\0" not in n and _ASSIGN_SUBSCRIPT.match(n + "="):
            n = n.split("[", 1)[0]  # unset 'arr[0]': an element of arr
        if not _IDENT.fullmatch(n):
            return _COMPUTED  # a computed, pieced or subscripted name
        names.add(n)
        if head == "getopts":
            break  # the arguments after the name are data
    return names


def names_set_by_builtins(cmds: list, depth: int = 0, assigns=None):
    """(any, names): whether a setter command word may set any variable, and
    the names setter command words set (see NAME_SETTERS)."""
    names, nums = set(), set()
    for k, words in enumerate(cmds):
        number_set(words, assigns, nums)
        if words[0][0] in (_SET, _FN, _FN_RESET):
            continue
        if words[0][0] == _ARR:
            continue  # array elements are data
        if len(words) == 2 and words[0] == ("export", True) and k + 1 < len(cmds) \
                and cmds[k + 1][0][0] == _SET and cmds[k + 1][1][0] == words[1][0]:
            continue
        k0 = command_word_index(words)
        if k0 >= len(words):
            continue
        head = words[k0][0]
        if head == "." or (head == "trap" and trap_sets(words[k0 + 1:], depth)):
            return True, names
        if head in NAME_SETTERS:
            got = setter_names(words, k0, nums)
            if got is True or got is _COMPUTED or got is _ANY_NAME or got and _ANY_VALUE in got:
                return True, names
            if got:
                names |= got
    return False, names


def command_word_index(words: list) -> int:
    """The command word: after assignments, keywords and prefixes (time -p:
    its option too)."""
    k0, opts = 0, False
    while k0 < len(words) and (_ASSIGN_WORD.match(str(words[k0][0]))
                               or _ASSIGN_SUBSCRIPT.match(str(words[k0][0]))
                               or words[k0][1] and words[k0][0] in MONITOR_KEYWORDS
                               or words[k0][0] in _DOT_PREFIXES
                               or opts and str(words[k0][0]).startswith("-")):
        # time -p, command -p, builtin --: their options too
        opts = words[k0][0] in ("time", "command", "builtin") \
            or opts and str(words[k0][0]).startswith("-") and words[k0][0] != "--"
        k0 += 1
    return k0


def danger_name(name: str) -> bool:
    """A variable the Monitor rule refuses to see set (_DANGER_ENV)."""
    return danger_env(name + "=\0")


def number_set(words: list, assigns, nums: set) -> None:
    """A _SET mark NAME=<number> for a NAME the text sets only there: nums."""
    m = words[0][0] == _SET and assigns is not None and re.fullmatch(
        r"([A-Za-z_][A-Za-z0-9_]*)=[0-9]+(?:\.[0-9]*)?", str(words[1][0]))
    if m and m.group(1) not in _SHELL_SET and named_only_as_set_and_use(m.group(1), assigns):
        nums.add(m.group(1))


def sets_danger_names(cmds: list, assigns=None):
    """A refused variable set another way than NAME=VALUE: NAME[i]=, for or
    select NAME, a builtin naming it (read PATH, printf -v PATH, getopts,
    mapfile, ...): "env"; a builtin naming a variable it cannot read
    literally (read "$n", declare "$n=x"): "code"; else None."""
    nums = set()
    for words in cmds:
        number_set(words, assigns, nums)
        if words[0][0] in (_SET, _FN, _FN_RESET, _ARR):
            continue
        k0 = command_word_index(words)
        head = words[k0][0] if k0 < len(words) else ""
        decl = head in ("declare", "typeset", "local", "readonly", "export", "integer", "float")
        for k, (w, _) in enumerate(words):
            if k == k0 and not decl or k > k0 and not decl:
                break  # past the assignments (a declare's arguments are names too)
            m = _ASSIGN_SUBSCRIPT.match(str(w)) and _SUBSCRIPT_ASSIGN.match(str(w))
            if m and danger_name(m.group(1)):
                return "env"  # PATH[0]=..., declare path[1]=...
        if head in ("for", "select") and k0 + 1 < len(words) \
                and danger_name(str(words[k0 + 1][0])):
            return "env"
        if head in ("mapfile", "readarray") and any(
                str(w).startswith("-") and "C" in str(w) for w, _ in words[k0 + 1:]):
            return "code"  # -C: a callback run as code
        if zsh_word_options(head, words[k0 + 1:]):
            return "code"  # globbing or splitting every expansion's value
        if head in NAME_SETTERS:
            got = setter_names(words, k0, nums)
            if got is _ANY_NAME or got is _COMPUTED and head == "unset":
                return "env"
            if got is _COMPUTED:
                return "code"
            if not decl and isinstance(got, set) and any(map(danger_name, got)):
                return "env"  # (declare NAME=VALUE: declares_danger reads the value)
    return None


_ZSH_WORD_OPTIONS = ("globsubst", "shwordsplit")


def zsh_word_options(head: str, args: list) -> bool:
    """emulate, or setopt/unsetopt/set -o/+o naming glob_subst or
    sh_word_split in any spelling (case, underscores, a no prefix) or by a
    pattern."""
    if head == "emulate":
        return True
    if head not in ("setopt", "unsetopt", "set"):
        return False
    named = head != "set"
    for w, _ in args:
        t = str(w.lit if isinstance(w, _Exp) else w)
        if head == "set" and t.startswith(("-", "+")):
            named = t.endswith("o")  # -o NAME, +o NAME, -euo NAME
            continue
        if named:
            o = t.lower().replace("_", "").replace("-", "")
            if o.startswith("no"):
                o = o[2:]
            if o in _ZSH_WORD_OPTIONS or any(ch in t for ch in "*?[\0"):
                return True
        named = head != "set"
    return False


def trap_sets(args: list, depth: int) -> bool:
    """A trap action runs in this shell: True when it may set a variable."""
    if not args or args[0][0] == "-":
        return False
    action = args[0][0]
    if isinstance(action, (_Exp, _Ansi)) or depth >= MAX_RESCAN_DEPTH:
        return True
    found, names = names_set_by_builtins(scan_lenient(str(action), depth + 1)[0], depth + 1)
    return found or bool(names)


# A literal holding NAME[ with $( or a backtick, in text that also does
# arithmetic: bash evaluates a variable's text as an expression there, and a
# subscript in it runs the command (x='a[$(cmd)]'; (( x > 1 ))). The literal
# is single-quoted text, or any \$( or \` (escaped, so literal) in the text.
# Every pattern here is linear: substring tests and searches with no nested
# repetition.
_QUOTED_LIT = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"|\\.|[^'\"\\]+", re.S)
_NAME_BRACKET = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\[")
# Arithmetic contexts: (( )), $(( )), for (( )), let, declare/typeset/local/
# integer -i, [[ ... -eq ... ]], $[ ], an array subscript (arr[x]=, ${arr[x]}),
# a substring offset (${s:x}, ${@:x}).
_ARITH_USE = re.compile(r"\(\(|\blet\b|\b(?:declare|typeset|local|integer)\s+-\w*i|\$\[|\]\+?="
                        r"|\$\{[#!]?(?:[A-Za-z_][A-Za-z0-9_]*|[@*0-9])(?:\[|:(?![-=?+]))")
_ARITH_DECLARE = re.compile(r"\b(?:declare|typeset|local|integer)\s+(?:-\w*\s+)*-\w*i")
_TEST_ARITH = re.compile(r"-(?:eq|ne|lt|le|gt|ge)\b")


def arith_use(command: str) -> bool:
    if _ARITH_USE.search(command) or ("integer" in command and re.search(r"\binteger\b", command)):
        return True
    if ("declare" in command or "typeset" in command or "local" in command) \
            and _ARITH_DECLARE.search(command):
        return True
    return "[[" in command and bool(_TEST_ARITH.search(command))


def subscript_runs(text: str, marks: tuple) -> bool:
    """Some NAME[ in text has one of marks ($( or a backtick, or their
    escaped forms) before the next ]: a subscript that runs a command when
    the text is evaluated as arithmetic. Linear: the next ] and a running
    count of marks are computed once."""
    n = len(text)
    count, c = [0] * (n + 1), 0
    for k in range(n):
        count[k] = c
        if any(text.startswith(m, k) for m in marks):
            c += 1
    count[n] = c
    close, nxt = [n] * (n + 1), n
    for k in range(n - 1, -1, -1):
        if text[k] == "]":
            nxt = k
        close[k] = nxt
    for m in _NAME_BRACKET.finditer(text):
        if count[close[m.end()]] > count[m.end()]:
            return True
    return False


def arith_from_literal(command: str) -> bool:
    if "[" not in command or not ("$(" in command or "`" in command) \
            or not _NAME_BRACKET.search(command) or not arith_use(command):
        return False
    if ("\\$(" in command or "\\`" in command) and subscript_runs(command, ("\\$(", "\\`")):
        return True  # an escaped $( or ` is literal text a subscript may run
    for m in _QUOTED_LIT.finditer(command):
        lit = m.group(0)
        if lit[0] == "'" and "[" in lit and ("$(" in lit or "`" in lit) \
                and subscript_runs(lit, ("$(", "`")):
            return True
    return False


# zsh expansion flags and forms: ${(e)x} evaluates the value, ${(P)x} names
# a variable indirectly, ${~x} and $~x glob the value (a glob qualifier can
# run code), ${=x} and $=x split it into words. Only flag groups of read-only
# letters seen in real use pass ((kv): an associative array's keys and values;
# no main-session Monitor command in 30 days used any).
_ZSH_FLAGS = re.compile(r"\$\{((?:[\^=~#+!-]|\([^)]{0,64}\))*)(\(?)|\$([\^=~]+)[A-Za-z_{(0-9@*]")
_ZSH_GROUP = re.compile(r"\(([^)]*)\)")
_ZSH_READ_FLAGS = re.compile(r"[kv]+")


_ZSH_HASH_ASSIGN = re.compile(r"(?<![A-Za-z0-9_$])(?:(?:options|commands|functions|aliases|galiases"
                              r"|saliases)\[[^]]*\]\+?=|options\+?=\()")


def zsh_flags_run(text: str) -> bool:
    if ("]" in text or "options" in text) and _ZSH_HASH_ASSIGN.search(text):
        return True  # zsh's options, commands, functions, aliases hashes
    if "$" not in text:
        return False
    for m in _ZSH_FLAGS.finditer(text):
        if m.group(2) or m.group(3):
            return True  # an unclosed or long flag group, or $~x, $=x, $^x
        pre = m.group(1)
        if pre and (any(ch in "^=~" for ch in _ZSH_GROUP.sub("", pre)) or not all(
                _ZSH_READ_FLAGS.fullmatch(g) for g in _ZSH_GROUP.findall(pre))):
            return True  # ${~x}, ${=x}, ${^x}, ${(kv)~x}, ${(e)x}
    return False


def monitor_denied(command, tool="Monitor") -> bool:
    """Scans the command as written and, when it has backslash-newline pairs,
    also as the shell joins them and with every pair joined: any view that
    finds a change denies."""
    if not isinstance(command, str):
        return True
    try:
        views = [command]
        if "\\\n" in command:
            views += [join_continuations(command), join_everywhere(command)]
        if any(zsh_flags_run(v) for v in views):
            return runs_code()
        return any(monitor_changes(v) for v in dict.fromkeys(views))
    except _TooDeep:
        return True  # deeper than any real command: deny, nothing to log
    except Exception as exc:  # a scanner bug: log it and deny, as for Bash
        log_error(exc, tool)
        return True


# PowerShell tool (on by default on Windows; opt-in on macOS and Linux). Its
# own tokenizer, never the Bash one: quoting, escapes, variables and operators
# differ. A master may run ONE read command per call, written in plain literal
# words that this tokenizer fully understands; anything else is delegated.
# No local changes: what a native program receives from PowerShell depends on
# the edition (5.1 or 7) and its argument-passing mode, so the Bash
# local-change rules, which read the exact argv, are not reused here.
PS_NOTE = (
    " In PowerShell the master runs one plain read per call (git, gh and "
    "kubectl reads, `TOOL --version`, Get-ChildItem, Get-Content, "
    "Select-String, ...) in literal words: no variables, pipes, `;`, "
    "redirection, scripts or local changes (use Bash for those where Git Bash "
    "is installed, or delegate)."
)
PS_RULE = DELEGATE_RULE + PS_NOTE
PS_WINDOWS = os.name == "nt" or sys.platform.startswith(("win", "cygwin", "msys"))
# The whole command: printable ASCII, spaces and tabs. No newline, no control
# character, nothing outside ASCII (PowerShell reads the dash and quote
# look-alikes U+2013-2015 and U+2018-201E as dashes and quotes).
_PS_TEXT = re.compile(r"[\x20-\x7e\t]*")
# An unquoted word: none of $ ` ' " ; | & < > ( ) { } @ , # [ ] ! and no space.
_PS_BARE = re.compile(r"[A-Za-z0-9_./\\:=+%^~*?-]+")
# Inside quotes ('...' or "..."): no quote, $ or backtick, so nothing expands.
# Arguments for a native program also keep out cmd.exe's metacharacters, in
# case the program is a .cmd shim that cmd.exe parses again.
_PS_QUOTED_BAD = set("'\"$`\t")
_PS_NATIVE_QUOTED_BAD = _PS_QUOTED_BAD | set("&|<>()^%!?")
# An unquoted word that starts with `-`: letters, digits and inner dashes only.
# PowerShell splits `-foo.bar` into `-foo` and `.bar` (and `-a=b.c` too) when
# it passes them to a native program, so `.`, `=`, `:` and `/` are refused.
_PS_OPTION = re.compile(r"--?[A-Za-z][A-Za-z0-9-]*|-[1-9][0-9]{0,17}")
# PowerShell reads an unquoted word that starts like a number as a number
# (0x10, 1kb, 1e3, 12d, 0b11, .5, 007), which an edition may pass on as
# another text: only plain decimals and hex words that cannot be numbers.
_PS_NUMBER_START = re.compile(r"[+-]?\.?[0-9]")
_PS_PLAIN_NUMBER = re.compile(r"0|[1-9][0-9]{0,17}")
_PS_HEX_WORD = re.compile(r"(?=.*[acfACF])[0-9a-fA-F]{4,64}")
# Two slashes in a row (either kind), or the NT prefix \??\: UNC and device
# paths (\\server\share, //server/share, \\?\..., \\.\pipe\...,
# \??\UNC\server\share) reach the network or a device. Only a URL scheme may
# precede `//` in a native program's argument.
_PS_UNC = re.compile(r"[/\\]{2}|[/\\]\?\?[/\\]")
# Windows reserved device names (CON, NUL, COM1, ...), as the last part of a
# path, with or without an extension, any case: reading one waits on a device
# or a serial port. The part is what follows the last / \ : or =, cut at its
# first `.`, with trailing spaces removed (Windows ignores them).
_PS_DEVICE = re.compile(r"(con|prn|aux|nul|com[0-9]|lpt[0-9]|conin\$|conout\$)", re.I)


def ps_device(v: str) -> bool:
    """True if the last part of the word names a Windows device."""
    last = re.split(r"[/\\:=]", v)[-1]
    return bool(_PS_DEVICE.fullmatch(last.split(".", 1)[0].rstrip(" ")))
_PS_URL = re.compile(r"(https?|ssh|git)://")

# Cmdlets the master may run: {parameter: kind} and the positional parameters
# in position order ("rest": every positional word is text). Kinds: "path" (a
# file-system path, wildcards allowed), "text", "int", "switch", or a set of
# values. Parameter names are matched whole, case-insensitively: abbreviations,
# aliases not listed, common parameters (-OutVariable, ...) and the
# `-Name:value` form are refused.
_PS_ENCODINGS = {"utf8", "utf8bom", "utf8nobom", "ascii", "unicode", "bigendianunicode",
                 "utf32", "oem", "default", "ansi"}
_PS_P = {"path": "path", "literalpath": "path"}
_PS_PI = dict(_PS_P, filter="path", include="path", exclude="path")
PS_CMDLETS = {
    "get-childitem": (dict(_PS_PI, recurse="switch", depth="int", force="switch",
                           name="switch", file="switch", directory="switch",
                           hidden="switch", readonly="switch", system="switch"),
                      ["path", "filter"]),
    "get-content": (dict(_PS_P, totalcount="int", head="int", first="int", tail="int",
                         last="int", raw="switch", encoding=_PS_ENCODINGS), ["path"]),
    "get-item": (dict(_PS_PI, force="switch"), ["path"]),
    "test-path": (dict(_PS_PI, pathtype={"leaf", "container", "any"}, isvalid="switch"),
                  ["path"]),
    "select-string": (dict(_PS_P, pattern="text", include="path", exclude="path",
                           simplematch="switch", casesensitive="switch",
                           notmatch="switch", list="switch", quiet="switch",
                           allmatches="switch", context="int", encoding=_PS_ENCODINGS),
                      ["pattern", "path"]),
    "resolve-path": (dict(_PS_P, relative="switch"), ["path"]),
    "split-path": (dict(_PS_P, leaf="switch", parent="switch", qualifier="switch",
                        noqualifier="switch", isabsolute="switch"), ["path"]),
    "get-filehash": (dict(_PS_P, algorithm={"sha1", "sha256", "sha384", "sha512", "md5"}),
                     ["path"]),
    "get-location": ({}, []),
    "write-output": ({"noenumerate": "switch"}, "rest"),
    "start-sleep": ({"seconds": "int", "milliseconds": "int"}, ["seconds"]),
    "get-date": ({"format": "text"}, []),
}
# Aliases, by our own table (never guessed). The second set exists only in
# Windows PowerShell and PowerShell on Windows; elsewhere those names run
# programs (/bin/ls, /bin/cat), which are refused.
PS_ALIASES = {"gci": "get-childitem", "dir": "get-childitem", "gc": "get-content",
              "type": "get-content", "gi": "get-item", "gl": "get-location",
              "pwd": "get-location", "sls": "select-string", "rvpa": "resolve-path",
              "echo": "write-output"}
PS_ALIASES_WINDOWS = dict(PS_ALIASES, ls="get-childitem", cat="get-content",
                          write="write-output", sleep="start-sleep")
# Native programs, by bare name only (not git.exe, git.cmd or a path): reads
# with the Bash classifier's own argument checks, and `TOOL --version`.
PS_NATIVE_READS = {"git", "gh", "kubectl"}
# The Bash list, nothing more (no `py`: the Windows Python install manager may
# install a runtime on any launch).
PS_VERSION_ARGS = VERSION_ARGS


def ps_words(command: str) -> list:
    """[(text, quoted)] for a command of plain words: unquoted words of safe
    characters, and whole '...' or "..." strings. Raises _Unsafe otherwise."""
    if not _PS_TEXT.fullmatch(command):
        raise _Unsafe("not plain ASCII on one line")
    words, i, n = [], 0, len(command)
    while i < n:
        c = command[i]
        if c in " \t":
            i += 1
        elif c in "'\"":
            j = command.find(c, i + 1)
            if j < 0 or (j + 1 < n and command[j + 1] not in " \t"):
                raise _Unsafe("unclosed quote, or a quote joined to other text")
            words.append((command[i + 1:j], True))
            i = j + 1
        else:
            j = i
            while j < n and command[j] not in " \t":
                j += 1
            if not _PS_BARE.fullmatch(command[i:j]):
                raise _Unsafe("an unquoted character PowerShell treats specially")
            words.append((command[i:j], False))
            i = j
    return words


def ps_word_ok(v: str, quoted: bool, native: bool) -> bool:
    """A word PowerShell passes on as exactly this text."""
    if quoted:
        bad = _PS_NATIVE_QUOTED_BAD if native else _PS_QUOTED_BAD
        return bool(v) and v[-1] != "\\" and not (set(v) & bad)  # '' vanishes in 5.1; \" escapes
    if v[0] in "+:=":
        return False
    if v[0] == "-":
        return bool(_PS_OPTION.fullmatch(v))  # also refuses `--` and `--%`
    if _PS_NUMBER_START.match(v) and not (_PS_PLAIN_NUMBER.fullmatch(v) or _PS_HEX_WORD.fullmatch(v)):
        return False
    # PowerShell 7 expands ~ and wildcards in a native program's arguments (not
    # on Windows); cmd.exe would expand %VAR% and ^ if the program is a .cmd shim.
    return not (native and (v[0] == "~" or set(v) & set("*?%^")))


def ps_path_ok(v: str) -> bool:
    """A file-system path: no UNC or device path, no reserved device name, and
    no `:` except a drive letter (Env:, HKLM:, Function:, Variable:, Cert:,
    FileSystem::, a stream)."""
    c = v.find(":")
    return not _PS_UNC.search(v) and not ps_device(v) \
        and (c < 0 or (c == 1 and v[0].isalpha() and ":" not in v[2:]))


def ps_value_ok(kind, v: str) -> bool:
    if kind == "path":
        return ps_path_ok(v)
    if kind == "int":
        return bool(re.fullmatch(r"[0-9]{1,9}", v))
    if isinstance(kind, set):
        return v.lower() in kind
    return True  # text


def ps_cmdlet_ok(name: str, args: list) -> bool:
    params, positional = PS_CMDLETS[name]
    seen, pos, i = set(), [], 0
    while i < len(args):
        v, q = args[i]
        i += 1
        if not ps_word_ok(v, q, False):
            return False
        if q or v[0] != "-":
            pos.append(v)
            continue
        p = v[1:].lower()
        if p not in params or p in seen:
            return False  # unknown, abbreviated, aliased or repeated parameter
        seen.add(p)
        if params[p] == "switch":
            continue
        if i == len(args):
            return False
        val, vq = args[i]
        i += 1
        if not ps_word_ok(val, vq, False) or (not vq and val[0] == "-") \
                or not ps_value_ok(params[p], val):
            return False
    if positional == "rest":
        return True
    free = [p for p in positional if p not in seen]
    # Every positional value is also held to the path rule: a wrong guess about
    # which parameter it binds to can then never let a UNC or provider path in.
    return len(pos) <= len(free) and all(
        ps_path_ok(v) and ps_value_ok(params[p], v) for v, p in zip(pos, free))


def ps_native_ok(name: str, args: list) -> bool:
    if not all(ps_word_ok(v, q, True) for v, q in args):
        return False
    words = [v for v, _ in args]
    if any(_PS_UNC.search(_PS_URL.sub("", w)) or ps_device(w) for w in words):
        return False  # a UNC or device path (\\server, file://server, \??\x, NUL)
    if len(words) == 1 and words[0] in PS_VERSION_ARGS.get(name, ()):
        return True
    return name in PS_NATIVE_READS and sub_is_safe(name, words)


def ps_class(command: str, windows: bool = PS_WINDOWS) -> bool:
    """True if the PowerShell command is one read the master may run itself:
    a listed cmdlet (or alias) with listed parameters, or a read of git, gh or
    kubectl, or `TOOL --version`. Raises _Unsafe for text it cannot read."""
    words = ps_words(command)
    if not words or words[0][1]:
        return False  # empty, or a quoted command name (an expression, not a command)
    if words[0][0] in PS_NATIVE_READS or words[0][0] in PS_VERSION_ARGS:
        return ps_native_ok(words[0][0], words[1:])  # exact lower case, as in Bash
    name = words[0][0].lower()
    name = (PS_ALIASES_WINDOWS if windows else PS_ALIASES).get(name, name)
    if name in PS_CMDLETS:
        return ps_cmdlet_ok(name, words[1:])
    return False  # GIT, Git, Python: refused (Bash would not find them on Linux)


def powershell_read(command, tool="PowerShell") -> bool:
    if not isinstance(command, str):
        return False
    try:
        return ps_class(command)
    except _Unsafe:
        return False  # fail closed: the master delegates
    except Exception as exc:  # a classifier bug: log it, still fail closed
        log_error(exc, tool)
        return False


def tool_words(name: str) -> list:
    """'notion-update-view' -> [notion, update, view]; 'getDiagnostics' -> [get, diagnostics]."""
    out = []
    for chunk in re.split(r"[^A-Za-z0-9]+", name):
        out += [p.lower() for p in _NAME_PART.findall(chunk)]
    return out


def mcp_is_read_only(tool: str) -> bool:
    """The first verb in the tool's own name decides: get_weekly_update reads,
    notion-update-view writes. A write verb after `or`/`and` (get_or_create,
    find_and_replace) makes it a write; a name with no verb is not a read."""
    parts = tool.split("__")
    if len(parts) < 3:
        return False
    if parts[1] in MASTER_MCP_SERVERS or tool in MASTER_MCP_TOOLS:
        return True
    words = tool_words("__".join(parts[2:]))
    if any(a in ("or", "and") and b in WRITE_VERBS for a, b in zip(words, words[1:])):
        return False
    verbs = [w for w in words if w in READ_VERBS or w in WRITE_VERBS]
    if not verbs:
        return False
    return verbs[0] in READ_VERBS


def budget_wait(event: dict, *, charge=True) -> int:
    """0 when the master may make this file-tool call (counted unless previewing),
    else the minutes until the change budget frees up. State: one file per
    session under BUDGET_DIR, one unix time per line (never the tool input).
    No session_id, or state that cannot be read or written, allows the call."""
    try:
        d = os.path.expanduser(BUDGET_DIR)
        if charge:
            os.makedirs(d, exist_ok=True)
        path = os.path.join(d, re.sub(r"[^A-Za-z0-9_-]", "_", event.get("session_id"))[:128])
        now = int(time.time())
        with open(path, "a+" if charge else "r") as f:  # appends use O_APPEND: safe with parallel calls
            f.seek(0)
            stamps = [int(x) for x in f.read().split() if x.isascii() and x.isdigit()]
            recent = sorted(t for t in stamps if now - t < BUDGET_WINDOW)
            if len(recent) >= BUDGET_MAX:
                return max(1, -(-(recent[-BUDGET_MAX] + BUDGET_WINDOW - now) // 60))
            if not charge:
                return 0  # no append or pruning on a preview
            f.write("%d\n" % now)
        if len(stamps) > len(recent) + BUDGET_MAX:  # prune old lines
            tmp = "%s.%d" % (path, os.getpid())
            with open(tmp, "w") as f:
                f.write("".join("%d\n" % t for t in recent + [now]))
            os.replace(tmp, path)
        if charge:
            _prune_stale_budgets(d, path, now)
    except Exception:
        pass  # fail open
    return 0


def _prune_stale_budgets(directory: str, current: str, now: int) -> None:
    """Remove per-session budget files untouched for > BUDGET_TTL seconds."""
    try:
        for name in os.listdir(directory):
            p = os.path.join(directory, name)
            if p == current or name.endswith(".tmp"):
                continue
            try:
                st = os.lstat(p)
                if stat.S_ISREG(st.st_mode) and now - st.st_mtime > BUDGET_TTL:
                    os.unlink(p)
            except OSError:
                pass
    except OSError:
        pass


# --- Worker providers (12 Dec 2026, README "Worker providers"). Claude
# subagents always; Codex workers (and later providers) only where three
# things agree: the member's pick (plugin option `workers`, set in /config,
# stored in the member's settings, which a master may not write), the
# organisation's ceiling (option `allowed_workers`, set in managed
# pluginConfigs) and the registry shipped in this plugin (providers.json:
# models, tiers, efforts, sandboxes, platforms and, per provider, the
# machines it may run on). Claude Code exports set options to hooks as
# CLAUDE_PLUGIN_OPTION_<NAME> (an option nobody set is not exported, so the
# defaults live here). Unset, empty or unreadable means `claude`: today's
# behaviour, with no registry read. The registry is read only on launches
# (Agent, Task, Conductor CreateSession/CreateWorkspace), inside the worker
# shim, and at session start; a missing or malformed registry means `claude`
# and one error-log line.
SHIM_AGENT = "model-guard:worker"  # agents/worker.md in this plugin
REGISTRY_PATH = None  # tests point it elsewhere; else providers.json beside this file
REGISTRY_MAX = 64 << 10
_PROVIDER_NAME = re.compile(r"[a-z][a-z0-9-]{0,31}")
_WORKER_HEADER = re.compile(r"WORKER ([a-z][a-z0-9-]{0,31}) ([A-Za-z0-9][A-Za-z0-9._-]{0,63}) "
                            r"([a-z]{1,16}) ([a-z][a-z-]{0,31})( fast)?")
_FORBIDDEN_SANDBOX = re.compile(r"danger|full|bypass|yolo", re.I)
CONDUCTOR_LAUNCH = {
    "mcp__%s__%s" % (server, name): key
    for server in CONDUCTOR_SERVERS
    for name, key in (("CreateSession", None), ("CreateWorkspace", "firstSession"))
}
# A Conductor model id that names a Claude model when `agent` is left out.
_CLAUDE_MODEL = re.compile(r"(claude-)?(fable|opus|sonnet|haiku)([-\[][-.0-9a-z\[\]]*)?", re.I)
_worker_cache = {}


class RegistryError(Exception):
    """providers.json is missing, too large or malformed (logged; mode claude)."""


def _registry_ok(reg) -> bool:
    """The registry's shape: every value the guard and the runner rely on."""
    tiers, ladder, provs = reg.get("tiers"), reg.get("efforts"), reg.get("providers")
    if reg.get("version") != 1 or not isinstance(tiers, dict) or not isinstance(ladder, list) \
            or not isinstance(provs, dict) or not tiers or not ladder:
        return False
    if not all(isinstance(k, str) and isinstance(v, int) for k, v in tiers.items()) \
            or not all(isinstance(e, str) for e in ladder):
        return False
    for name, p in provs.items():
        if not isinstance(name, str) or not _PROVIDER_NAME.fullmatch(name) or not isinstance(p, dict):
            return False
        models = p.get("models")
        if not isinstance(models, dict) or not models:
            return False
        for mid, m in models.items():
            if not isinstance(mid, str) or not mid or not isinstance(m, dict) or m.get("tier") not in tiers \
                    or not _strings(m.get("efforts")) or not set(m["efforts"]) <= set(ladder):
                return False
        if name == "claude":
            continue
        shim, cond, sb = p.get("shim"), p.get("conductor"), p.get("sandboxes")
        if not isinstance(shim, dict) or not isinstance(shim.get("model"), str) or not shim["model"] \
                or not _strings(shim.get("efforts")) or not _strings(sb) \
                or any(_FORBIDDEN_SANDBOX.search(s) for s in sb) \
                or p.get("network") is not False or not isinstance(p.get("binary"), str) or not p["binary"] \
                or not _strings(p.get("argv")) or not _strings(p.get("platforms")) \
                or not _strings(p.get("versions")) or len(p["versions"]) != 2:
            return False
        if cond is not None and (not isinstance(cond, dict) or not isinstance(cond.get("agent"), str)
                                 or not cond["agent"]
                                 or ("extra_efforts" in cond and not _strings(cond["extra_efforts"]))):
            return False
        if "machines" in p and not _strings(p["machines"]):
            return False
    only = reg.get("conductor_only", {})  # agents with no shim: Conductor launches of these models only
    return isinstance(only, dict) and all(
        isinstance(p, dict) and isinstance(p.get("models"), dict) and p["models"]
        and all(isinstance(m, dict) and _strings(m.get("efforts")) and set(m["efforts"]) <= set(ladder)
                for m in p["models"].values()) for p in only.values())


def _strings(v) -> bool:
    """A non-empty list of non-empty strings (an empty list is a registry error, never 'none allowed')."""
    return isinstance(v, list) and bool(v) and all(isinstance(x, str) and x for x in v)


def load_registry():
    """The registry dict, or None (missing, larger than REGISTRY_MAX, not
    JSON, wrong shape: one error-log line). Read once per hook run."""
    if "registry" in _worker_cache:
        return _worker_cache["registry"]
    reg = None
    try:
        path = REGISTRY_PATH or os.path.join(os.path.dirname(os.path.abspath(__file__)), "providers.json")
        with open(path, "rb") as f:
            raw = f.read(REGISTRY_MAX + 1)
        if len(raw) > REGISTRY_MAX:
            raise RegistryError("too large")
        reg = json.loads(raw.decode("utf-8"))
        if not isinstance(reg, dict) or not _registry_ok(reg):
            raise RegistryError("shape")
    except Exception as exc:
        log_error(RegistryError(type(exc).__name__), "providers.json")
        reg = None
    _worker_cache["registry"] = reg
    return reg


def machine_hash():
    """sha256('dr-no-machine-v1:' + this machine's id)[:24], or '' when the
    id cannot be read. macOS: IOPlatformUUID (ioreg, about 20 ms); Linux:
    /etc/machine-id; Windows: MachineGuid. Called only when a provider with
    a `machines` list is asked for."""
    if "machine" in _worker_cache:
        return _worker_cache["machine"]
    mid = ""
    try:
        if sys.platform == "darwin":
            import subprocess
            out = subprocess.run(["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                                 capture_output=True, timeout=3).stdout.decode("ascii", "replace")
            m = re.search(r'"IOPlatformUUID" = "([0-9A-Fa-f-]{16,64})"', out)
            mid = m.group(1) if m else ""
        elif os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                                winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0)) as k:
                mid = str(winreg.QueryValueEx(k, "MachineGuid")[0])
        else:
            for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
                try:
                    with open(p) as f:
                        mid = f.read(128).strip()
                    if mid:
                        break
                except OSError:
                    pass
    except Exception:
        mid = ""
    h = ""
    if mid:
        import hashlib
        h = hashlib.sha256(("dr-no-machine-v1:" + mid.strip().lower()).encode("utf-8")).hexdigest()[:24]
    _worker_cache["machine"] = h
    return h


def platform_name() -> str:
    return "win32" if os.name == "nt" else ("darwin" if sys.platform == "darwin" else "linux")


def provider_here(reg, name) -> str:
    """'' when provider `name` may run on this machine, else the reason."""
    p = reg["providers"].get(name)
    if p is None:
        return "not in the registry"
    if name == "claude":
        return ""
    if platform_name() not in p.get("platforms", []):
        return "not offered on " + platform_name()
    if "machines" in p and machine_hash() not in p["machines"]:
        return "not allowed on this machine yet"
    return ""


def _worker_pick(value: str) -> str:
    return "claude,codex" if value == "both" else value


def _option_list(name: str):
    """A plugin option as a tuple of provider names, or None when it is
    unset, empty or not a plain comma list."""
    v = os.environ.get("CLAUDE_PLUGIN_OPTION_" + name)
    if not isinstance(v, str) or not v.strip() or len(v) > 200:
        return None
    value = v.strip().lower()
    if name == "WORKERS":
        value = _worker_pick(value)
    parts = [x.strip() for x in value.split(",")]
    if not all(_PROVIDER_NAME.fullmatch(x) for x in parts):
        return None
    return tuple(dict.fromkeys(parts))


def worker_mode():
    """(providers, note): the providers this session may launch, in registry
    order, and why a requested one is missing ('' when nothing was refused)."""
    if "mode" in _worker_cache:
        return _worker_cache["mode"]
    want = _option_list("WORKERS") or ("claude",)
    if want == ("claude",):
        res = (("claude",), "")  # the default: no registry read
    else:
        ceiling = _option_list("ALLOWED_WORKERS") or ("claude",)
        reg = load_registry()
        if reg is None:
            res = (("claude",), "the provider registry could not be read")
        else:
            out, why = [], []
            for name in reg["providers"]:
                if name not in want:
                    continue
                if name not in ceiling:
                    why.append("%s is not allowed by your organisation" % name)
                    continue
                r = provider_here(reg, name)
                if r:
                    why.append("%s is %s" % (name, r))
                    continue
                out.append(name)
            why += ["%s is not a provider" % w for w in want if w not in reg["providers"]]
            res = (tuple(out) or ("claude",), "; ".join(why))
    _worker_cache["mode"] = res
    return res


def _fast_setting(name: str) -> str:
    value = os.environ.get("CLAUDE_PLUGIN_OPTION_" + name, "").strip().lower() or "off"
    return value if value in ("off", "codex") else "unknown"


def fast_worker_allowed(provider: str) -> bool:
    """Speed permission is independent of provider eligibility."""
    return (provider == "codex" and _fast_setting("ALLOWED_FAST_WORKERS") == "codex"
            and _fast_setting("FAST_WORKERS") == "codex")


def mode_text(mode) -> str:
    return ",".join(mode)


def parse_worker_header(reg, line: str):
    """(provider, model, effort, sandbox, fast) from a `WORKER ...` first line, or
    a string saying what is wrong with it. The registry decides every value."""
    m = _WORKER_HEADER.fullmatch(line)
    if not m:
        return "the brief's first line must be exactly `WORKER <provider> <model> <effort> <sandbox> [fast]`"
    prov, model, effort, sandbox, fast = m.groups()
    p = reg["providers"].get(prov)
    if p is None or prov == "claude" or not isinstance(p.get("shim"), dict):
        return "`%s` is not a worker provider" % prov
    if model not in p["models"]:
        return "%s model must be one of %s" % (prov, ", ".join(p["models"]))
    if effort not in p["models"][model]["efforts"]:
        return "%s effort must be one of %s" % (model, ", ".join(p["models"][model]["efforts"]))
    if sandbox not in p["sandboxes"]:
        return "sandbox must be one of %s" % ", ".join(p["sandboxes"])
    return prov, model, effort, sandbox, bool(fast)


def tier_rank(reg, provider: str, model: str) -> int:
    """The capability rank of a model (0 when unknown): tiers compare across providers."""
    try:
        return reg["tiers"][reg["providers"][provider]["models"][model]["tier"]]
    except (KeyError, TypeError):
        return 0


def checker_ok(reg, checker, checked) -> bool:
    """A checker (provider, model) is never on a weaker tier than what it checks."""
    a, b = tier_rank(reg, *checker), tier_rank(reg, *checked)
    return a > 0 and b > 0 and a >= b


def tier_guide(reg) -> str:
    """'judgement = fable / gpt-6.3-astra; hard = opus / ...' from the registry."""
    out = []
    for tier, _ in sorted(reg["tiers"].items(), key=lambda kv: -kv[1]):
        names = [mid for p in reg["providers"].values() for mid, m in p["models"].items()
                 if m["tier"] == tier]
        if names:
            out.append("%s = %s" % (tier, " / ".join(names)))
    return "; ".join(out)


def worker_guide(reg, mode) -> str:
    """How to launch each provider in `mode`: shown at session start and in refusals."""
    parts = []
    if "claude" in mode:
        parts.append("Claude: Agent tool with `model` and `effort`.")
    else:
        parts.append("Claude subagents: `haiku` only (lookups).")
    for name in mode:
        p = reg["providers"].get(name) if reg else None
        if name == "claude" or not p:
            continue
        models = "; ".join("%s (%s: %s)" % (mid, m["tier"], "/".join(m["efforts"]))
                           for mid, m in p["models"].items())
        s = ("%s: Agent tool with subagent_type `%s`, model `%s`, effort `%s`, and a brief whose "
             "first line is `WORKER %s <model> <effort> <sandbox>` (models: %s; sandbox: %s). These "
             "shim workers have no network, so pushes, pull requests and cluster work stay with Claude."
             % (p.get("label", name), SHIM_AGENT, p["shim"]["model"], p["shim"]["efforts"][0], name,
                models, " or ".join(p["sandboxes"])))
        if fast_worker_allowed(name):
            s += " Append ` fast` to the WORKER line only when fast mode is requested."
        if isinstance(p.get("conductor"), dict):
            s += (" In Conductor also CreateSession with agent `%s`, `model` and `effort`: an accepted limit "
                  "(owner decision, 13 Dec 2026), outside these rules, with Conductor's own settings (full "
                  "access, network on); only shim workers are network-off." % p["conductor"]["agent"])
        parts.append(s)
    for agent, p in (reg or {}).get("conductor_only", {}).items():
        parts.append("Conductor only: CreateSession with agent `%s`, `model` and `effort` (%s)." % (
            agent, "; ".join("%s: %s" % (mid, "/".join(m["efforts"])) for mid, m in p["models"].items())))
    if reg and len(reg["providers"]) > 1:
        parts.append("Tiers across providers: %s. A checker's tier is never below what it checks."
                     % tier_guide(reg))
        if isinstance(reg.get("advice"), str):
            parts.append(reg["advice"][:400])
    return " ".join(parts)


def session_line() -> str:
    """The SessionStart line: the worker mode and how to use it."""
    mode, note = worker_mode()
    head = "DR NO workers: %s." % mode_text(mode)
    if note:
        head += " (Not available: %s.)" % note
    if mode == ("claude",):
        return head + " Delegate with the Agent tool, setting `model` and `effort`."
    return head + " " + worker_guide(load_registry(), mode)


def worker_refusal(what: str, mode=None) -> str:
    mode = mode or worker_mode()[0]
    reg = load_registry() if mode != ("claude",) else None
    guide = worker_guide(reg, mode) if reg else "Delegate with the Agent tool, setting `model` and `effort`."
    return "[model-guard] %s DR NO workers for this session: %s. %s %s" % (
        what, mode_text(mode), guide, POLICY_NOTE)


def is_haiku(model) -> bool:
    m = str(model or "").strip().lower()
    return m == "haiku" or m.startswith("claude-haiku-")


def worker_launch(tool_input: dict, event=None):
    """An Agent/Task launch that already names `model` and `effort`: the
    worker rules. None to allow. With mode `claude` (no pick, or a pick the
    ceiling, registry or machine does not allow) only a shim launch is
    refused; everything else is as before worker providers existed."""
    st = tool_input.get("subagent_type")
    prompt = tool_input.get("prompt")
    first = prompt.split("\n", 1)[0].rstrip("\r") if isinstance(prompt, str) else ""
    mode = worker_mode()[0]
    if st != SHIM_AGENT:
        if mode == ("claude",):
            return None
        if first.split(" ", 1)[0] == "WORKER":  # exact: a brief that opens "Worker 2: ..." is ordinary
            return worker_refusal("A `WORKER` brief goes to subagent_type `%s`, not `%s`."
                                  % (SHIM_AGENT, str(st)[:40]), mode)
        if "claude" not in mode and not is_haiku(tool_input.get("model")):
            return worker_refusal("Claude subagents other than `haiku` are off in this mode.", mode)
        return None
    if mode == ("claude",):
        return worker_refusal("Non-Claude workers are off for this session.", mode)
    reg = load_registry()
    parsed = parse_worker_header(reg, first) if reg else "the provider registry could not be read"
    if isinstance(parsed, str):
        return worker_refusal("Worker launch refused: %s." % parsed, mode)
    prov = parsed[0]
    if prov not in mode:
        return worker_refusal("Provider `%s` is not in this session's workers." % prov, mode)
    if parsed[4] and not fast_worker_allowed(prov):
        return worker_refusal("Fast mode is off for %s workers. Remove the trailing `fast` "
                              "from the WORKER line." % prov, mode)
    shim = reg["providers"][prov]["shim"]
    if str(tool_input.get("model")).strip().lower() != shim["model"] \
            or str(tool_input.get("effort")).strip().lower() not in shim["efforts"]:
        return worker_refusal("The worker shim runs on model `%s` with effort %s."
                              % (shim["model"], " or ".join("`%s`" % e for e in shim["efforts"])), mode)
    if not prompt.split("\n", 1)[1:] or not prompt.split("\n", 1)[1].strip():
        return worker_refusal("Worker launch refused: the brief after the WORKER line is empty.", mode)
    record_brief(event or {}, prompt)
    return None


BRIEF_DIR = "worker-briefs"  # under BUDGET_DIR: one file per session, one record per allowed shim launch
BRIEF_MAX_AGE = 24 * 3600  # an unused launch record expires after a day
CLAIM_MAX_AGE = 600  # the runner must claim a used record within 10 minutes
_RUN_ID_NEW = "%Y%m%dT%H%M%SZ"


def brief_hash(text: str) -> str:
    """sha256 of a brief with line endings and trailing blanks normalised."""
    import hashlib
    norm = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").split("\n")).strip("\n")
    return hashlib.sha256(norm.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def _brief_dir() -> str:
    return os.path.join(os.path.expanduser(BUDGET_DIR), BRIEF_DIR)


def _brief_file(event) -> str:
    sid = re.sub(r"[^A-Za-z0-9-]", "_", str(event.get("session_id") or "no-session"))[:80]
    return os.path.join(_brief_dir(), sid + ".jsonl")


class _Locked:
    """An exclusive lock beside `path` (a directory made with mkdir, which is
    atomic on every OS). Waits up to 3 s; a lock older than 30 s is stale.
    Raises TimeoutError when it cannot get the lock."""

    def __init__(self, path):
        self.lock = path + ".lock"

    def __enter__(self):
        end = time.time() + 3
        while True:
            try:
                os.mkdir(self.lock, 0o700)
                return self
            except FileExistsError:
                try:
                    st = os.lstat(self.lock)
                    if time.time() - st.st_mtime > 30:  # stale: a folder (with anything in it), a file or a link
                        if stat.S_ISDIR(st.st_mode):
                            import shutil
                            shutil.rmtree(self.lock)
                        else:
                            os.remove(self.lock)
                        continue
                except OSError:
                    pass
                if time.time() > end:
                    raise TimeoutError("lock")
                time.sleep(0.02)

    def __exit__(self, *exc):
        try:
            os.rmdir(self.lock)
        except OSError:
            pass
        return False


def _read_records(path):
    """The records in a launch file (bad lines and records with a non-numeric time dropped)."""
    try:
        with open(path, "rb") as f:
            raw = f.read(1 << 20)
    except FileNotFoundError:
        return []
    out = []
    for line in raw.decode("utf-8", "replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and isinstance(r.get("h"), str) and isinstance(r.get("t"), (int, float)) \
                and not isinstance(r.get("t"), bool) and r.get("s") in ("open", "used", "run"):
            out.append(r)
    return out


def _write_records(path, records) -> None:
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records[-500:]:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def record_brief(event, prompt: str) -> None:
    """After an allowed shim launch: one record for this launch (the brief's
    hash, state `open`). The shim may start that brief once. Best effort: an
    unrecorded brief is refused in the shim, never the reverse."""
    try:
        path = _brief_file(event)
        d = os.path.dirname(path)
        os.makedirs(d, mode=0o700, exist_ok=True)
        now = time.time()
        with _Locked(path):
            recs = [r for r in _read_records(path) if now - r["t"] < BRIEF_MAX_AGE]
            recs.append({"t": int(now), "h": brief_hash(prompt), "s": "open"})
            _write_records(path, recs)
        for name in os.listdir(d):
            q = os.path.join(d, name)
            try:
                if name.endswith(".jsonl") and now - os.lstat(q).st_mtime > BRIEF_MAX_AGE:
                    os.remove(q)
            except OSError:
                pass
    except Exception as exc:
        log_error(exc, "worker-briefs")


def consume_brief(event, brief: str):
    """The shim's `start`: use up this session's oldest open launch record
    for this brief and give it a run id. The run id, or None (no such
    launch, already used, or any error: the start is refused)."""
    try:
        path = _brief_file(event)
        h, now = brief_hash(brief), time.time()
        with _Locked(path):
            recs = _read_records(path)
            for r in recs:
                if r["s"] == "open" and r["h"] == h and now - r["t"] < BRIEF_MAX_AGE:
                    r["s"], r["u"] = "used", int(now)
                    r["run"] = time.strftime(_RUN_ID_NEW, time.gmtime(now)) + "-" + os.urandom(4).hex()
                    _write_records(path, recs)
                    return r["run"]
        return None
    except Exception:
        return None


def claim_brief(brief: str):
    """The runner: the run id the hook gave a used launch record for this
    brief in the last CLAIM_MAX_AGE seconds (newest first), marked `run`
    so it is claimed once. None when there is none."""
    try:
        d, h, now = _brief_dir(), brief_hash(brief), time.time()
        best = None
        for name in os.listdir(d):
            q = os.path.join(d, name)
            if not name.endswith(".jsonl") or now - os.lstat(q).st_mtime > CLAIM_MAX_AGE:
                continue
            for r in _read_records(q):
                if r["s"] == "used" and r["h"] == h and isinstance(r.get("u"), int) and now - r["u"] < CLAIM_MAX_AGE \
                        and isinstance(r.get("run"), str) and (best is None or r["u"] > best[0]):
                    best = (r["u"], q, r["run"])
        if best is None:
            return None
        with _Locked(best[1]):
            recs = _read_records(best[1])
            for r in recs:
                if r.get("run") == best[2] and r["s"] == "used":
                    r["s"] = "run"
                    _write_records(best[1], recs)
                    return best[2]
        return None
    except Exception:
        return None


def run_bound(event, run: str) -> bool:
    """`wait` and `cancel`: only for a run id this session's shim started."""
    try:
        return any(r.get("run") == run and r["s"] in ("used", "run") for r in _read_records(_brief_file(event)))
    except Exception:
        return False


def conductor_launch(tool: str, tool_input: dict):
    """Conductor CreateSession / CreateWorkspace.firstSession with a
    non-Claude agent (or, with no agent, a non-Claude model): the provider
    must be in this session's workers (or the agent in the registry's
    `conductor_only`) and `model` and `effort` valid for it.
    Claude, or no agent and no model: unchanged. None to allow."""
    key = CONDUCTOR_LAUNCH[tool]
    spec = tool_input.get(key) if key else tool_input
    if not isinstance(spec, dict):
        return None  # Conductor refuses a malformed call itself
    agent, model, effort = spec.get("agent"), spec.get("model"), spec.get("effort")
    if agent == "claude" or (agent is None and (model is None or (isinstance(model, str)
                                                                  and _CLAUDE_MODEL.fullmatch(model.strip())))):
        return None
    mode = worker_mode()[0]
    reg = load_registry()
    if reg is None:
        return worker_refusal("The provider registry could not be read.", mode)
    only = reg.get("conductor_only", {})
    prov = agent if isinstance(agent, str) and agent in only else None
    for name, p in reg["providers"].items():
        cond = p.get("conductor")
        if not isinstance(cond, dict):
            continue
        if (agent is not None and agent == cond["agent"]) or (agent is None and model in p["models"]):
            prov = name
            break
    if prov is None:
        return worker_refusal("Conductor agent `%s` is not a DR NO worker provider."
                              % str(agent if agent is not None else model)[:40], mode)
    if prov not in mode and prov not in only:
        return worker_refusal("Provider `%s` is not in this session's workers." % prov, mode)
    p = only.get(prov) or reg["providers"][prov]
    if not isinstance(model, str) or model not in p["models"]:
        return worker_refusal("A %s session needs `model`, one of %s." % (prov, ", ".join(p["models"])), mode)
    efforts = p["models"][model]["efforts"] + p.get("conductor", {}).get("extra_efforts", [])
    if not isinstance(effort, str) or effort not in efforts:
        return worker_refusal("A %s session on %s needs `effort`, one of %s."
                              % (prov, model, ", ".join(efforts)), mode)
    return None


SHIM_RULE = (
    "[model-guard] The worker shim only runs the runner: `python3 -I \"<plugin>/scripts/worker_run.py\" "
    "start <<'DRNO_<hex>'` with the master's brief copied exactly, `... worker_run.py wait <run>` or "
    "`... worker_run.py cancel <run>`. Do not do the task yourself; reply with the runner's output. " + POLICY_NOTE
)
_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}")


def _plugin_path(path: str) -> str:
    """A path as compared with CLAUDE_PLUGIN_ROOT: backslashes and case fold
    only on Windows; '' unless absolute."""
    if WINDOWS:
        path = path.replace("\\", "/")
        return path.rstrip("/").lower() if re.match(r"[A-Za-z]:/", path) else ""
    return path.rstrip("/") if path.startswith("/") else ""


def runner_command(command):
    """The shim's command shapes, exactly: ('start', brief) with the brief in
    a quoted here-document (no line of it may end the document early),
    ('wait', run) or ('cancel', run); None for anything else."""
    root = os.environ.get("CLAUDE_PLUGIN_ROOT") or ""
    if not isinstance(command, str) or not root or "\x00" in command or re.search(r'["$`\n\r]', root):
        return None
    first, _, rest = command.partition("\n")
    m = re.fullmatch(r'(python3|python) -I "([^"$`]+)/scripts/worker_run\.py" '
                     r'(start <<\'(DRNO_[0-9a-f]{8,32})\'|(wait|cancel) (\S+))', first)
    if not m:
        return None
    got, want = _plugin_path(m.group(2)), _plugin_path(root)
    if not got or got != want:
        return None
    if m.group(5) is not None:
        return (m.group(5), m.group(6)) if not rest and _RUN_ID.fullmatch(m.group(6)) else None
    term = m.group(4)
    lines = rest.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # one trailing newline after the terminator
    if len(lines) < 2 or lines[-1] != term or term in lines[:-1] or not lines[0].startswith("WORKER "):
        return None
    return ("start", "\n".join(lines[:-1]))


def runner_command_ok(command) -> bool:
    return runner_command(command) is not None


SHIM_BRIEF_RULE = (
    "[model-guard] The worker shim may start only the brief the master launched it with, copied "
    "exactly, WORKER line included (its provider, model, effort and sandbox are the master's), and "
    "only once per launch. " + POLICY_NOTE
)


SHIM_RUN_RULE = (
    "[model-guard] The worker shim may wait for or cancel only a run it started in this session. "
    + POLICY_NOTE
)


def shim_call(tool: str, tool_input: dict, event=None):
    """Inside the worker shim (agent_type model-guard:worker), with a pick
    in force: only the runner, and `start` only for a brief the master
    launched in this session."""
    cmd = runner_command(tool_input.get("command")) if tool == "Bash" else None
    if cmd is None:
        return SHIM_RULE
    if cmd[0] == "start":
        return None if consume_brief(event or {}, cmd[1]) else SHIM_BRIEF_RULE
    return None if run_bound(event or {}, cmd[1]) else SHIM_RUN_RULE


def decide(event: dict, *, edit_paths=None, charge_edit=True):
    """The deny reason for this PreToolUse event, or None to allow it."""
    _config_cache.clear()  # config_concrete is read once per call
    _worker_cache.clear()  # the registry, the machine id and the mode: once per call
    tool = event.get("tool_name")
    tool_input = event.get("tool_input")
    if tool_input is None:
        tool_input = {}
    if not isinstance(tool, str) or not isinstance(tool_input, dict):
        return None  # malformed input: allow

    # An inline mention can override disable-model-invocation in the client.
    # Directly typed commands expand without a Skill call.
    target = tool_input.get("skill")
    if tool == "Skill" and isinstance(target, str) and USER_COMMAND.fullmatch(target.strip()):
        return COMMAND_RULE

    shim = event.get("agent_type") == SHIM_AGENT and bool(event.get("agent_id"))
    if tool in ("Agent", "Task"):
        if shim and worker_mode()[0] != ("claude",):
            return SHIM_RULE  # the shim launches nothing
        if tool_input.get("subagent_type") == "fork":
            return None
        if not str(tool_input.get("model") or "").strip() \
                or not str(tool_input.get("effort") or "").strip():
            return LAUNCH_RULE
        return worker_launch(tool_input, event)
    if shim and worker_mode()[0] != ("claude",):
        return shim_call(tool, tool_input, event)
    if tool in CONDUCTOR_LAUNCH:
        reason = conductor_launch(tool, tool_input)
        if reason:
            return reason  # in a master and in a subagent alike, as the Agent launch rule

    if event.get("agent_id"):
        return None  # inside a subagent: the worker may act

    command = tool_input.get("command")
    if tool in ("Bash", "Monitor", "PowerShell") and isinstance(command, str) \
            and len(command) > MAX_COMMAND_CHARS:
        return DELEGATE_RULE  # too long to check inside the hook timeout
    if tool == "Monitor":
        _MONITOR_RUNS_CODE[0] = False
        if isinstance(command, str) and len(command) > MAX_MONITOR_CHARS:
            return MONITOR_LONG_RULE  # too long to read: delegate
        if command is None or not monitor_denied(command, tool):
            return None  # no command (e.g. a WebSocket monitor), or no clear change
        if _MONITOR_RUNS_CODE[0] == "env":
            return MONITOR_ENV_RULE
        return MONITOR_CODE_RULE if _MONITOR_RUNS_CODE[0] else DELEGATE_RULE
    if tool in MASTER_TOOLS:
        return None
    if tool in CHANGE_TOOLS:
        # A patch can touch several paths. Check them all before charging the call once.
        paths = edit_paths if edit_paths is not None else (tool_input.get("file_path"),
                                                           tool_input.get("notebook_path"))
        for p in paths:
            if p is not None and (real(p).startswith(real(BUDGET_DIR)) or git_dir_in(p)
                                  or git_dir_in(real(p))):
                return DELEGATE_RULE  # the budget's own state, or git's (HEAD, refs, config)
        cwd = event.get("cwd") if isinstance(event.get("cwd"), str) else None
        for p in paths:
            if p is not None and config_file(p, cwd):
                return CONFIG_RULE  # git configuration, Claude Code settings, hooks, plugins, MCP
        wait = budget_wait(event, charge=charge_edit)
        return BUDGET_RULE % (BUDGET_MAX, BUDGET_WINDOW // 60, wait) if wait else None
    if tool == "Bash":
        hints = []
        if shell_class(command, tool, event.get("cwd"), hints=hints):
            return None
        if hints:
            return "[model-guard] " + hints[0]
        if release_shape(command, event.get("cwd")):
            return RELEASE_RULE
        hint = shell_hint(command, event.get("cwd"))
        return HINT_RULE % hint if hint else DELEGATE_RULE
    if tool in NOT_AVAILABLE:
        return NOT_AVAILABLE_RULE % ((tool,) + NOT_AVAILABLE[tool])
    if tool == "PowerShell":  # one plain read; no local changes (see ps_class)
        return None if powershell_read(command, tool) else PS_RULE
    if tool.startswith("mcp__") and mcp_is_read_only(tool):
        return None
    return DELEGATE_RULE


class UnreadableSkillPayload(Exception):
    """A PreSkillShellCommand input without a Bash or PowerShell command (logged)."""


def decide_skill(event: dict):
    """PreSkillShellCommand (client 2.1.332 and later): a skill's load-time
    `!`command`` line, which never reaches PreToolUse. It gets the rules of the
    tool that would run it (`tool_name` Bash or PowerShell, `tool_input.command`):
    in a master session the Bash or PowerShell rules, in a subagent (agent_id
    set) nothing. A payload of any other shape is allowed and logged: a guard
    that cannot read it must not stop skills from loading."""
    tool_input = event.get("tool_input")
    if event.get("tool_name") not in ("Bash", "PowerShell") or not isinstance(tool_input, dict) \
            or not isinstance(tool_input.get("command"), str):
        log_error(UnreadableSkillPayload(), "PreSkillShellCommand")
        return None
    # decide() returns None in a subagent (agent_id set), so only a master
    # session ever sees this message
    return SKILL_RULE if decide(event) else None


# UserPromptExpansion supplies read-only context. No prompt text, command
# argument or log text is ever executed or used to construct a file name.
def session_tag(event):
    import hashlib
    sid = event.get("session_id")
    if not isinstance(sid, str) or not sid:
        return ""
    return hashlib.sha256(("dr-no-log-v1:" + sid).encode()).hexdigest()[:24]


def report_file(path, limit=REFUSAL_LOG_MAX):
    """Bounded snapshot. Missing is empty, unsafe or unreadable is unknown."""
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return None
            data = f.read(limit + 1)
            return data.decode("utf-8") if len(data) <= limit else None
    except FileNotFoundError:
        return ""
    except (OSError, ValueError):
        return None


def edit_count(event):
    sid = event.get("session_id")
    if not isinstance(sid, str) or not sid:
        return "unknown"
    path = os.path.join(os.path.expanduser(BUDGET_DIR), re.sub(r"[^A-Za-z0-9_-]", "_", sid)[:128])
    data = report_file(path)
    if data is None or not re.fullmatch(r"(?:[0-9]{1,16}\s+)*", data):
        return "unknown"
    now = int(time.time())
    return str(sum(now - int(t) < BUDGET_WINDOW for t in data.split()))


def worker_report(args):
    providers = ("claude", "codex")

    def canonical(value):
        return "claude,codex" if value == "codex,claude" else value

    lines = []
    for prefix, default in (("", "claude"), ("FAST_", "off")):
        option = prefix + "WORKERS"
        choices = ("off", "codex") if prefix else (*providers, "claude,codex")

        def setting(key):
            if prefix:
                return _fast_setting(key)
            value = canonical(mode_text(_option_list(key) or (default,)))
            return value if value in choices else "unknown"

        ceiling, pick = setting("ALLOWED_" + option), setting(option)
        if prefix:
            active = [p for p in providers if fast_worker_allowed(p)]
        else:
            active = [p for p in worker_mode()[0] if p in providers]
        shown = "ceiling " + ceiling
        if not os.environ.get("CLAUDE_PLUGIN_OPTION_ALLOWED_" + option, "").strip():
            shown = "ceiling: not set by the organisation (default %s)" % default
        label = "permission to request speed" if prefix else "effective"
        lines.append("%s %s, pick %s, %s %s." % (
            option.lower(), shown, pick, label, canonical(mode_text(active)) or "off"))
        if prefix:
            lines.append("Provider eligibility is separate.")
            if "unknown" in (ceiling, pick):
                lines.append("Unknown fast setting treated as off. Only off or codex is valid.")
        if args and args.startswith("fast ") == bool(prefix):
            proposed = canonical(args[5:] if prefix else _worker_pick(args))
            if prefix and proposed not in choices:
                lines.append("Unknown fast pick. Choose off or codex. Claude workers cannot request fast mode.")
            elif proposed not in choices:
                lines.append("Invalid pick. Choose " + " or ".join((*choices, "both")) + ".")
            elif proposed != "off" and not set(proposed.split(",")) <= set(ceiling.split(",")):
                lines.append("Refused. That pick exceeds the organisation ceiling or it is unknown.")
            else:
                lines.append("Permitted by ceiling for %s. Machine restrictions still apply." % option.lower())
    return " ".join(lines)


def status_report(event):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    version = os.path.basename(root)
    if (os.path.basename(os.path.dirname(root)) != "model-guard"
            or not re.fullmatch(r"[a-f0-9]{7,64}|[0-9]+(?:\.[0-9]+){1,3}", version)):
        import hashlib
        with open(__file__, "rb") as f:
            version = "unversioned, guard sha256 " + hashlib.sha256(f.read()).hexdigest()[:12]
    return ("Loaded version %s. Role %s. Guard active. "
            "%s Edits %s/%d in %d minutes. PreToolUse timeout 10s, onFailure continue." % (
                version, "worker" if event.get("agent_id") else "master", worker_report(""),
                edit_count(event), BUDGET_MAX, BUDGET_WINDOW // 60))


def refusal_report(event, why):
    help_text = {
        "user-only": "Ask the user to type the slash command directly.",
        "launch": "Incomplete launch. Specify both model and effort.",
        "skill": "Skill setup was blocked. Use plain reads or delegate the task.",
        "release": "Release or approval requires delegation.",
        "config": "Protected settings. Ask the user to manage them.",
        "powershell": "PowerShell outside the permitted list. Use Read or delegate.",
        "monitor": "Monitor runs code or uses an unsafe environment. Delegate the check.",
        "too-long": "Command exceeds the inspection limit. Shorten it or delegate.",
        "delegate": "Outside the master small-job rules. Delegate the task.",
        "budget": "Edit budget exhausted. Wait for edits to expire or delegate.",
        "hint": "Shell form blocked. Use the suggested spelling in the original refusal or delegate.",
        "shim": "Only the worker runner protocol is permitted. Send a valid worker brief.",
        "worker": "Worker policy mismatch. Check /model-guard:workers before retrying.",
        "not-available": "Unavailable in the master. Follow the original refusal.",
        "other": "See the original refusal for details.",
    }
    tag = session_tag(event)
    if why and not tag:
        return "Session unavailable."
    base = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude")
    path = os.path.join(base, REFUSAL_LOG)
    rows = []
    for file in (path, path + ".1"):
        data = report_file(file, REFUSAL_LOG_MAX * 2)
        if data is None:
            return "Refusal log unavailable."
        for line in reversed(data.splitlines()):
            match = re.fullmatch(
                r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z) "
                r"(?:frontend=(claude|codex|opencode) )?kind=(main|subagent) event=(tool|skill) tool=[A-Za-z0-9_.:?-]{1,120} "
                r"class=([a-z-]+)(?: cmd=[A-Za-z0-9_.+?-]+)?(?: sid=([a-f0-9]{24}))?", line)
            if not match:
                continue
            stamp, frontend, kind, source, rule, sid = match.groups()
            if rule not in help_text or (why and sid != tag):
                continue
            rows.append("%s %s %s %s %s. %s" % (
                stamp, frontend or "claude", kind, source, rule, help_text[rule]))
            if why:
                if frontend == "codex":
                    return rows[0] + " Use spawn_agent with model and reasoning_effort if enabled."
                if frontend == "opencode":
                    return rows[0] + " Use a Task subagent or a Conductor worker."
                route = ("Agent with model and effort" if "claude" in worker_mode()[0]
                         else "model-guard:worker with an explicit WORKER brief")
                return rows[0] + " Delegation route when appropriate: " + route + "."
            if len(rows) == 5:
                return "\n".join(rows)
    return "\n".join(rows) or ("No tagged refusal retained for this session." if why else "No retained refusals.")


def command_report(event):
    if event.get("expansion_type") != "slash_command" or event.get("command_source") != "plugin":
        return ""
    name = event.get("command_name")
    args = event.get("command_args", "")
    if not isinstance(args, str):
        return ""
    if name == "model-guard:workers":
        return "DR NO workers. " + worker_report(args.strip())
    if args.strip():
        return ""
    if name == "model-guard:status":
        return "DR NO status. " + status_report(event)
    if name in ("model-guard:log", "model-guard:why"):
        return "DR NO %s. %s" % (name.split(":")[1], refusal_report(event, name.endswith(":why")))
    return ""


# One row only for a Claude chat that a Conductor started and still owns. A
# Conductor's own chat and a workspace in the MASTERS section never match.
CONDUCTOR_WORKER_SQL = """
    SELECT s.title FROM sessions s
    JOIN local_conductors c ON c.session_id = s.created_by_session_id AND c.id = s.conductor_id
    WHERE s.id = ? AND s.claude_session_id = ? AND s.agent_type = 'claude'
      AND NOT EXISTS (SELECT 1 FROM local_conductors o WHERE o.session_id = s.id)
      AND NOT EXISTS (SELECT 1 FROM navigation_section_memberships m
                      JOIN navigation_sections n ON n.id = m.section_id
                      WHERE m.workspace_id = s.workspace_id AND upper(trim(n.name)) = 'MASTERS')
"""


def conductor_worker(event: dict) -> bool:
    """Whether the Conductor app's own records show that a Conductor started
    this chat as a worker. Anything missing, late or unclear means master."""
    host, thread = os.environ.get("CONDUCTOR_SESSION_ID"), event.get("session_id")
    path = os.path.expanduser("~/Library/Application Support/com.conductor.app/conductor.db")
    if not host or not isinstance(thread, str) or not os.path.isfile(path):
        return False
    try:
        import sqlite3
        from urllib.parse import quote
        deadline = time.monotonic() + 1
        db = sqlite3.connect("file:" + quote(path) + "?mode=ro", uri=True, timeout=0.5)
        try:
            db.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
            rows = db.execute(CONDUCTOR_WORKER_SQL, (host, thread)).fetchall()
        finally:
            db.close()
        title = rows[0][0] if len(rows) == 1 and isinstance(rows[0][0], str) else ""
        return bool(title.strip()) and not re.search(r"master|merge notifier|^untitled$", title, re.I)
    except Exception:
        return False


def main(state: dict) -> None:
    raw = sys.stdin.buffer.read()
    try:
        event = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return  # not JSON: allow
    if not isinstance(event, dict):
        return
    state["tool"] = event.get("tool_name")
    if event.get("hook_event_name") == "UserPromptExpansion":
        report = command_report(event)
        if report:
            sys.stdout.buffer.write(json.dumps({"hookSpecificOutput": {
                "hookEventName": "UserPromptExpansion", "additionalContext": report}}).encode("ascii"))
            sys.stdout.buffer.flush()
        return
    if event.get("hook_event_name") == "SessionStart":
        line = session_line()
        sys.stdout.buffer.write(json.dumps({"hookSpecificOutput": {
            "hookEventName": "SessionStart", "additionalContext": line}}).encode("ascii"))
        sys.stdout.buffer.flush()
        return
    check = decide_skill if event.get("hook_event_name") == "PreSkillShellCommand" else decide
    reason = check(event)
    if reason and not event.get("agent_id") and conductor_worker(event):
        event["agent_id"] = "conductor-worker"  # the rules of a subagent, launch checks included
        reason = check(event)
    if reason:
        sys.stdout.buffer.write(deny(reason).encode("ascii"))
        sys.stdout.buffer.flush()
        log_refusal_bounded(event, reason, "claude")


def run() -> None:
    """Never raises: any unexpected exception allows the call and is logged."""
    state = {"tool": "?"}
    try:
        main(state)
    except BaseException as exc:
        log_error(exc, state["tool"])


if __name__ == "__main__":
    run()
    try:
        sys.stdout.flush()
    except BaseException:
        pass
    os._exit(0)
