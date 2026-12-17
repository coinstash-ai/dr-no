"""DR NO worker runner: runs one brief on a non-Claude worker CLI (Codex first).

The worker shim (agents/worker.md) runs it, and DR NO lets the shim run
nothing else:

  python3 -I ".../scripts/worker_run.py" start <<'DRNO_<hex>'    the brief on stdin
  WORKER <provider> <model> <effort> <sandbox> [fast]
  ...brief...
  DRNO_<hex>
  python3 -I ".../scripts/worker_run.py" wait RUN
  python3 -I ".../scripts/worker_run.py" cancel RUN

It never trusts the shim: the WORKER line is checked again against the
registry (providers.json), with the same code the guard uses, and the
provider must be offered on this platform and this machine, in the CLI
version range the registry names. Provider, model, effort, sandbox and speed come
from that WORKER line, which the guard binds to the brief the master
launched the shim with. The command line comes from the registry's argv
template, never from the brief; the brief reaches the worker on stdin only
(never in argv). The worker gets a fixed allowlist of environment variables
(no Conductor, Claude, Anthropic, OpenAI, cloud or token variables), ignores
the member's own worker config, hooks and rules, runs in a read-only or
workspace-write sandbox with the network off and /tmp and $TMPDIR not
writable, and is stopped (with every process it started) after the
registry's max_seconds. Each master launch of the shim permits one run.
For a workspace-write run only one run may use a working folder at a time,
and the files that steer Claude Code or the worker there (.claude settings,
hooks, agents, skills and commands, .mcp.json, CLAUDE.md, AGENTS.md) are
saved before the run; any that changed during the run (by the worker or
anyone else) are moved into the run folder's replaced/ and the saved version
is put back. That restore is best effort (see the README).

`start` creates a run folder under ~/.local/state/model-guard/runs/ (the
master may not write there; folders older than 14 days are removed), starts
a detached supervisor that runs the worker and records its exit, and waits
up to WAIT_SECONDS (under the Bash tool's default 2-minute limit). A run
still going prints DRNO-WORKER-PENDING; `wait` waits again, and ends the run
as failed when its supervisor is gone or it is past max_seconds. `cancel`
stops the worker. A finished run prints the worker's final message between
DRNO-WORKER-RESULT and DRNO-WORKER-END.
Exit status: 0 when it printed a result or a pending line, 1 on a refusal.
"""
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GUARD = os.path.join(HERE, "model_guard.py")
RUNS = os.path.join(os.path.expanduser("~"), ".local", "state", "model-guard", "runs")
WAIT_SECONDS = 100
GRACE_SECONDS = 120  # past max_seconds plus this, a run whose supervisor never ended it fails
KEEP_DAYS = 14
BRIEF_MAX = 1 << 20
RESULT_MAX = 200 << 10
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}")
# Variables the worker keeps; everything else (CONDUCTOR_*, CLAUDE*, ANTHROPIC_*,
# OPENAI_API_KEY, CODEX_API_KEY, AWS_*, GH_TOKEN, SSH_AUTH_SOCK, proxies, ...) is dropped.
ENV_KEEP = {"PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "TEMP", "TMP", "LANG", "TERM",
            "TZ", "CODEX_HOME", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "USERPROFILE",
            "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "HOMEDRIVE", "HOMEPATH", "SYSTEMDRIVE",
            "USERNAME", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS"}
# Never in a worker's argv, whatever the registry says (defence in depth).
FORBIDDEN_ARGV = re.compile(r"danger|bypass|yolo|--full-auto|--add-dir|--remote|--oss|--trust\b|"
                            r"--profile|^-p$|network_access=true|--enable|--cloud|exclude_slash_tmp=false|"
                            r"exclude_tmpdir_env_var=false", re.I)
# Each must be in the argv: network off, and /tmp and $TMPDIR not writable.
REQUIRED_ARGV = ("sandbox_workspace_write.network_access=false",
                 "sandbox_workspace_write.exclude_slash_tmp=true",
                 "sandbox_workspace_write.exclude_tmpdir_env_var=true")
# Folders a worker may never use as its working root, or be inside.
_PRIVATE = (".git", ".claude", ".codex", ".ssh", ".gnupg", ".aws", ".kube", ".config", ".docker")
_HOME_PRIVATE = ("Library", ".local", "AppData")
# Paths in the working folder the worker may not change (put back after the run).
PROTECTED_FILES = (".claude/settings.json", ".claude/settings.local.json", ".mcp.json", "CLAUDE.md",
                   "CLAUDE.local.md", ".claude/CLAUDE.md", "AGENTS.md", "AGENTS.override.md")
PROTECTED_DIRS = (".claude/hooks", ".claude/agents", ".claude/skills", ".claude/commands")
SNAPSHOT_MAX_BYTES = 16 << 20
SNAPSHOT_MAX_ENTRIES = 5000


def guard():
    """The guard's own registry and header code (one source of truth)."""
    ns = {"__name__": "drno_worker_runner", "__file__": GUARD}
    with open(GUARD, "rb") as f:
        exec(compile(f.read(), GUARD, "exec"), ns)
    return ns


def refuse(msg: str) -> int:
    sys.stdout.write("DRNO-WORKER-REFUSED: %s\n" % msg)
    sys.stdout.flush()
    return 1


def _norm(p: str) -> str:
    return os.path.normcase(p.rstrip("\\/") or p)


def _inside(path: str, folder: str) -> bool:
    a, b = _norm(path), _norm(folder)
    return a == b or a.startswith(b + os.sep)


def cwd_problem(cwd: str) -> str:
    """'' when the worker may use cwd as its working root."""
    real = os.path.realpath(cwd)
    home = os.path.realpath(os.path.expanduser("~"))
    if _norm(real) == _norm(os.path.dirname(real)):
        return "the working folder is a file-system root"
    if _inside(home, real):
        return "the working folder is your home folder or above it"
    parts = [x.lower() for x in re.split(r"[\\/]", real)]
    if any(p in _PRIVATE for p in parts):
        return "the working folder is inside a private or configuration folder"
    private = [os.path.join(home, x) for x in _HOME_PRIVATE]
    private += [os.environ[k] for k in ("APPDATA", "LOCALAPPDATA") if os.environ.get(k)]
    if any(_inside(real, os.path.realpath(p)) for p in private):
        return "the working folder is inside an application or state folder (Library, .local, AppData)"
    if os.name == "nt" and re.search(r'[%"&|<>^!]', real):
        return "the working folder's path has characters Windows command files would read"
    return ""


def build_argv(p: dict, binary: str, model: str, effort: str, sandbox: str, cwd: str, out: str, fast: bool):
    """The worker's argv from the registry template, or a string saying why not."""
    values = {"bin": binary, "model": model, "effort": effort, "sandbox": sandbox, "cwd": cwd, "out": out,
              "tier": "fast" if fast else "default"}
    argv = []
    for item in p["argv"]:
        if not isinstance(item, str):
            return "the registry's argv template is malformed"
        names = re.findall(r"\{([a-z]+)\}", item)
        if any(n not in values for n in names) or re.sub(r"\{[a-z]+\}", "", item).count("{"):
            return "the registry's argv template is malformed"
        argv.append(item.format(**values) if names else item)
    fixed = [a for a, t in zip(argv, p["argv"]) if "{" not in t]
    if any(FORBIDDEN_ARGV.search(a) for a in fixed) or any(r not in argv for r in REQUIRED_ARGV) \
            or "-" != argv[-1] or argv[0] != binary or "{sandbox}" not in p["argv"]:
        return ("the registry's argv template is not allowed (it must keep the network off, /tmp and "
                "$TMPDIR out of the sandbox, and read the brief from stdin)")
    return argv


def _version(text: str):
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text or "")
    return tuple(int(x) for x in m.groups()) if m else None


def version_problem(p: dict, binary: str):
    """(version text, '' or why the installed CLI may not run). The registry's
    `versions` is [lowest tested, first untested]: outside it, fail closed."""
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, timeout=20, env=worker_env(),
                             stdin=subprocess.DEVNULL).stdout.decode("utf-8", "replace").strip()[:80]
    except Exception as exc:
        return "", "`%s --version` failed (%s)" % (p["binary"], type(exc).__name__)
    have, lo, hi = _version(out), _version(p["versions"][0]), _version(p["versions"][1])
    if have is None or lo is None or hi is None or not lo <= have < hi:
        return out, ("%s reports version %r; this DR NO release is tested with %s up to, not including, %s. "
                     "Install a tested version, or update providers.json after testing the new one"
                     % (p["binary"], out or "?", p["versions"][0], p["versions"][1]))
    return out, ""


def worker_env() -> dict:
    env = {}
    for k, v in os.environ.items():
        up = k.upper()
        if up in ENV_KEEP or up.startswith("LC_"):
            env[k] = v
    return env


def write_json(path: str, data: dict) -> None:
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


# --- protected paths (workspace-write runs only): saved before the run, put back after it
#
# Simple and fail-closed: one workspace-write run per working folder at a time
# (a lock); every protected file is copied into the run folder before the run;
# after it, every protected path that differs is first moved into the run
# folder (replaced/), so nothing is ever lost, then the saved version is
# written back, never through a link. Folders are never moved (a link or file
# where a folder was is); a folder is removed only when the run created it and
# it is empty, and `.claude` never.

FILE_CAP = 8 << 20  # a protected file larger than this is not hashed: treated as changed
DIRFD = os.open in getattr(os, "supports_dir_fd", set()) and hasattr(os, "O_DIRECTORY")
O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
RECHECK_SECONDS = 5


def _sha_file(path: str, size: int):
    """(sha256 hex) of a regular file, 'over-cap' or 'unreadable'; streamed."""
    if size > FILE_CAP:
        return "over-cap"
    import hashlib
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                h.update(chunk)
    except OSError:
        return "unreadable"
    return h.hexdigest()


def _state(path: str):
    """What is at path, without following a link: None, or a dict."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError:
        return {"t": "unreadable"}
    if stat.S_ISLNK(st.st_mode):
        try:
            return {"t": "link", "to": os.readlink(path)}
        except OSError:
            return {"t": "unreadable"}
    if stat.S_ISDIR(st.st_mode):
        return {"t": "dir", "mode": stat.S_IMODE(st.st_mode)}
    if stat.S_ISREG(st.st_mode):
        return {"t": "file", "mode": stat.S_IMODE(st.st_mode), "size": st.st_size,
                "sha": _sha_file(path, st.st_size)}
    return {"t": "other"}


def scan(cwd: str) -> dict:
    """{relative path: state} for every protected path and the folders above
    them (files first), then everything inside each protected folder (links
    not followed). A protected folder with more than SNAPSHOT_MAX_ENTRIES
    entries is marked {"t": "overflow"} instead of being listed in part."""
    out = {}

    def chain(rel):
        parts = rel.split("/")
        for k in range(1, len(parts) + 1):
            sub = "/".join(parts[:k])
            if sub not in out:
                out[sub] = _state(os.path.join(cwd, *parts[:k]))
            if out[sub] is None or out[sub]["t"] != "dir":
                return False
        return True

    for rel in PROTECTED_FILES:
        chain(rel)
    for rel in PROTECTED_DIRS:
        if not chain(rel):
            continue
        found = {}
        for root, dirs, files in os.walk(os.path.join(cwd, *rel.split("/")), onerror=lambda e: None):
            for name in dirs + files:
                q = os.path.join(root, name)
                found[os.path.relpath(q, cwd).replace(os.sep, "/")] = _state(q)
            dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(root, x))]
            if len(found) > SNAPSHOT_MAX_ENTRIES:
                out[rel] = {"t": "overflow"}
                break
        else:
            out.update(found)
    return {k: v for k, v in out.items() if v is not None}


def _differs(a, b) -> bool:
    if a is None or b is None:
        return a is not b
    if a["t"] != b["t"] or a["t"] in ("unreadable", "other"):
        return True
    if a["t"] == "file":
        return (a["size"], a["sha"], a["mode"]) != (b["size"], b["sha"], b["mode"]) \
            or a["sha"] in ("over-cap", "unreadable")
    return a.get("to") != b.get("to")


def save(cwd: str, folder: str):
    """Before a workspace-write run: the manifest (protected.json) and a copy
    of every protected file under saved/. A string when the run may not start."""
    snap = scan(cwd)
    if any(v["t"] == "overflow" for v in snap.values()):
        return "the working folder's .claude hooks, agents, skills or commands hold too many files to guard"
    total = 0
    os.mkdir(os.path.join(folder, "saved"), 0o700)
    for n, (rel, st) in enumerate(sorted(snap.items())):
        if st["t"] == "unreadable":
            return "a protected path in the working folder cannot be read: %s" % rel
        if st["t"] == "file":
            if st["sha"] in ("over-cap", "unreadable"):
                return "a protected file in the working folder is too large or unreadable: %s" % rel
            total += st["size"]
            if total > SNAPSHOT_MAX_BYTES:
                return "the working folder's protected files are too large to guard"
            st["copy"] = "saved/%05d" % n
            try:
                shutil.copyfile(os.path.join(cwd, *rel.split("/")), os.path.join(folder, st["copy"]),
                                follow_symlinks=False)
            except OSError:
                return "a protected file in the working folder cannot be copied: %s" % rel
    write_json(os.path.join(folder, "protected.json"), snap)
    return ""


class _Dir:
    """A folder below cwd reached without following any link (POSIX: dir fds,
    so a link swapped in during the walk is refused, not followed)."""

    def __init__(self, cwd, parts, create=False):
        self.fd, self.path = None, cwd
        if DIRFD:
            fd = os.open(cwd, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for name in parts:
                    if create:
                        try:
                            os.mkdir(name, 0o755, dir_fd=fd)
                        except FileExistsError:
                            pass
                    nfd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | O_NOFOLLOW, dir_fd=fd)
                    os.close(fd)
                    fd = nfd
            except BaseException:
                os.close(fd)
                raise
            self.fd = fd
        else:
            for name in parts:
                p = os.path.join(self.path, name)
                if create and not os.path.lexists(p):
                    os.mkdir(p)
                st = os.lstat(p)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                    raise NotADirectoryError(p)
                self.path = p

    def close(self):
        if self.fd is not None:
            os.close(self.fd)

    def kw(self, key="dir_fd"):
        return {key: self.fd} if self.fd is not None else {}

    def p(self, name):
        return name if self.fd is not None else os.path.join(self.path, name)


def _writable_retry(d, fn):
    """fn(); on PermissionError, when the folder handle is the user's own,
    add u+rwx to it, retry once, and put the old mode back."""
    try:
        return fn()
    except PermissionError:
        if d.fd is None or not hasattr(os, "fchmod"):
            raise
        st = os.fstat(d.fd)
        if st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o700 == 0o700:
            raise
        os.fchmod(d.fd, stat.S_IMODE(st.st_mode) | 0o700)
        try:
            return fn()
        finally:
            os.fchmod(d.fd, stat.S_IMODE(st.st_mode))


def _move_aside(cwd, rel, folder, run, moved, problems) -> bool:
    """Move what is at rel into <run folder>/replaced/<rel>. When the runs
    folder is on another volume (EXDEV), rename it beside the original as
    `<name>.drno-replaced-<run>` instead (nothing is copied). True when rel
    is free afterwards; else a NOT RESTORED problem names the path."""
    import errno
    parts = rel.split("/")
    dst = os.path.join(folder, "replaced", *parts)
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        d = _Dir(cwd, parts[:-1])
    except OSError as exc:
        problems.append("%s: NOT RESTORED: it could not be moved aside (%s)" % (rel, type(exc).__name__))
        return False
    try:
        try:
            _writable_retry(d, lambda: os.rename(d.p(parts[-1]), dst, **d.kw("src_dir_fd")))
            moved.append(rel)
            return True
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
        side = parts[-1] + ".drno-replaced-" + run
        _writable_retry(d, lambda: os.rename(d.p(parts[-1]), d.p(side),
                                             **dict(d.kw("src_dir_fd"), **d.kw("dst_dir_fd"))))
        moved.append("%s (kept beside it as %s: the runs folder is on another volume)"
                     % (rel, "/".join(parts[:-1] + [side])))
        return True
    except OSError as exc:
        problems.append("%s: NOT RESTORED: it could not be moved aside (%s)" % (rel, type(exc).__name__))
        return False
    finally:
        d.close()


def _write_back(cwd, rel, st, folder, problems) -> bool:
    parts = rel.split("/")
    try:
        d = _Dir(cwd, parts[:-1], create=True)
    except OSError:
        problems.append("%s: NOT RESTORED: a folder above it is a link or not a folder" % rel)
        return False
    try:
        if st["t"] == "dir":
            try:
                _writable_retry(d, lambda: os.mkdir(d.p(parts[-1]), 0o755, **d.kw()))
            except FileExistsError:
                pass
        elif st["t"] == "link":
            _writable_retry(d, lambda: os.symlink(st["to"], d.p(parts[-1]), **d.kw()))
        elif st["t"] == "file":
            fd = _writable_retry(d, lambda: os.open(d.p(parts[-1]), os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW,
                                                    st["mode"], **d.kw()))
            with os.fdopen(fd, "wb") as fout, open(os.path.join(folder, st["copy"]), "rb") as fin:
                shutil.copyfileobj(fin, fout)
        return True
    except OSError as exc:
        problems.append("%s: NOT RESTORED: the saved version was not put back (%s)" % (rel, type(exc).__name__))
        return False
    finally:
        d.close()


def _set_mode(cwd, rel, mode=None):
    """Through the parent's handle: give the user's own folder rel u+rwx when
    it cannot be listed or entered (mode None; returns its old mode, or None
    when nothing was changed), or set it to mode."""
    if not DIRFD:
        return None
    parts = rel.split("/")
    try:
        d = _Dir(cwd, parts[:-1])
    except OSError:
        return None
    try:
        st = os.stat(parts[-1], dir_fd=d.fd, follow_symlinks=False)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
            return None
        old = stat.S_IMODE(st.st_mode)
        if mode is None:
            if old & 0o500 == 0o500:
                return None  # it can be listed and entered (a folder that only refuses writes: _writable_retry)
            mode = old | 0o700
        os.chmod(parts[-1], mode, dir_fd=d.fd)
        return old
    except OSError:
        return None
    finally:
        d.close()


def restore(run: str) -> dict:
    """After a workspace-write run (worker and its children stopped): move
    every changed protected path aside, put the saved version back, remove
    empty folders the run created; then look again RECHECK_SECONDS later."""
    folder = os.path.join(RUNS, run)
    spec = read_json(os.path.join(folder, "run.json"))
    cwd, saved = spec["cwd"], read_json(os.path.join(folder, "protected.json"))
    opened = []  # protected folders the user owns but cannot list or enter (e.g. 000): opened up first
    for rel in (".claude",) + PROTECTED_DIRS:
        old = _set_mode(cwd, rel)
        if old is not None:
            opened.append((rel, old))
    now = scan(cwd)
    over = [k for k, v in now.items() if v["t"] == "overflow"]

    def under(k):
        return any(k.startswith(o + "/") for o in over)
    changed = sorted(k for k in set(saved) | set(now) if not under(k) and _differs(saved.get(k), now.get(k)))
    moved, problems, restored = [], [], []
    blocked = set()
    for rel in sorted(changed, key=lambda k: -k.count("/")):  # deepest first
        cur = now.get(rel)
        if cur is None or (cur["t"] == "dir" and (saved.get(rel) is None or saved[rel]["t"] == "dir")):
            continue  # nothing there, or a folder: folders are never moved (an overflowing one is)
        if not _move_aside(cwd, rel, folder, run, moved, problems):
            blocked.add(rel)
    for o in over:
        if o not in blocked:
            where = [m for m in moved if m == o or m.startswith(o + " (")]
            dest = "to replaced/" if not where or where[0] == o else "(%s)" % where[0][len(o) + 2:-1]
            problems.append("%s: more than %d entries, so not compared one by one: the whole folder was moved %s "
                            "and the saved version put back" % (o, SNAPSHOT_MAX_ENTRIES, dest))
    rewrite = changed + [k for k in saved if under(k)]  # inside a folder moved whole
    for rel in sorted(rewrite, key=lambda k: k.count("/")):  # shallowest first
        st = saved.get(rel)
        if st is None or any(rel == b or rel.startswith(b + "/") for b in blocked):
            continue
        if st["t"] in ("file", "link", "dir") and _write_back(cwd, rel, st, folder, problems):
            restored.append(rel)
    for rel in sorted((k for k in changed if saved.get(k) is None and now.get(k, {}).get("t") == "dir"
                       and k != ".claude"), key=lambda k: -k.count("/")):
        try:
            os.rmdir(os.path.join(cwd, *rel.split("/")))  # only when empty
        except OSError:
            pass
    for rel, old in reversed(opened):  # the saved mode where known, else the one found
        mode = (saved.get(rel) or {}).get("mode", old)
        _set_mode(cwd, rel, mode)
        if mode != old:
            problems.append("%s: its mode was %03o after the run; put back to %03o" % (rel, old, mode))
    after = scan(cwd)
    time.sleep(RECHECK_SECONDS)
    again = scan(cwd)
    side = ".drno-replaced-" + run  # renamed beside the original (another volume): not a later change
    return {"changed": changed, "restored": restored, "moved": moved, "problems": problems,
            "changed_again": sorted(k for k in set(after) | set(again)
                                    if side not in k and _differs(after.get(k), again.get(k)))}


def changed_only(run: str) -> list:
    folder = os.path.join(RUNS, run)
    spec = read_json(os.path.join(folder, "run.json"))
    saved = read_json(os.path.join(folder, "protected.json"))
    now = scan(spec["cwd"])
    return sorted(k for k in set(saved) | set(now) if _differs(saved.get(k), now.get(k)))


# --- the folder lock: one workspace-write run per working folder


def _lock_path(cwd: str) -> str:
    import hashlib
    key = hashlib.sha256(os.path.realpath(cwd).encode("utf-8", "surrogatepass")).hexdigest()[:32]
    return os.path.join(os.path.dirname(RUNS), "folder-locks", key + ".json")


def take_lock(cwd: str, run: str) -> str:
    """'' when this run now holds the folder's lock, else why not. Taking
    over from a holder that ended without its restore refuses once, after
    printing what changed during that run (it is not this run's baseline)."""
    path = _lock_path(cwd)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    for _ in range(2):
        if os.path.isdir(path) and not os.path.islink(path):  # (Windows reports a folder as access denied)
            try:
                os.rmdir(path)
            except OSError:
                return "the folder lock %s is a folder that is not empty; remove it, then start again" % path
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump({"run": run, "cwd": os.path.realpath(cwd), "t": time.time()}, f)
            return ""
        except FileExistsError:
            holder = read_json(path).get("run")
            holder = holder if isinstance(holder, str) and RUN_ID.fullmatch(holder) else None
            if holder and not _holder_gone(holder):
                return ("another worker run (%s) is working in this folder (lock %s); wait for it, or cancel "
                        "it, before starting a workspace-write run here" % (holder, path))
            note = ""
            if holder:
                status = os.path.join(RUNS, holder, "status.json")
                was = read_json(status).get("state")
                _check_lost(holder)  # stop its worker if still the same process; end it without a restore
                st = read_json(status)
                if was != "done" and (st.get("restore_skipped") or st.get("restore_error")):
                    sys.stdout.write("DRNO-WORKER-RESTORE-SKIPPED run=%s: protected paths changed during that run "
                                     "and were NOT put back: %s\n" % (holder, ", ".join(
                                         (st.get("restore_skipped") or [])[:40]) or st.get("restore_error")))
                    note = ("the previous workspace-write run %s in this folder ended without its restore; check "
                            "the paths above (its run folder: %s), then launch the worker again"
                            % (holder, os.path.join(RUNS, holder)))
            try:
                os.remove(path)  # the holder finished, or its supervisor is gone: stale
            except OSError:
                pass
            if note:
                return note
    return "the folder lock %s could not be taken" % path


def _holder_gone(run: str) -> bool:
    folder = os.path.join(RUNS, run)
    spec = read_json(os.path.join(folder, "run.json"))
    st = read_json(os.path.join(folder, "status.json"))
    if st.get("state") == "done" or not spec:
        return True
    started = float(spec.get("started") or 0)
    if time.time() > started + int(spec.get("max_seconds") or 3600) + GRACE_SECONDS:
        return True  # past its time limit and grace: whatever holds the pid now, the run is over
    if "supervisor" not in spec:
        return time.time() - started > 60  # start never got that far
    return not same_process(spec["supervisor"], spec.get("supervisor_start"))


def drop_lock(run: str, cwd: str) -> None:
    path = _lock_path(cwd)
    if read_json(path).get("run") == run:
        try:
            os.remove(path)
        except OSError:
            pass


# --- processes


def proc_start(pid) -> str:
    """The process's start time as `ps` prints it ('' when gone or unknown):
    with the pid, it names one process, so a reused pid is never mistaken."""
    if os.name == "nt" or not isinstance(pid, int) or pid <= 0:
        return ""
    try:
        out = subprocess.run(["/bin/ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, timeout=10,
                             stdin=subprocess.DEVNULL).stdout.decode("ascii", "replace").strip()
        return out
    except Exception:
        return ""


def same_process(pid, start) -> bool:
    """The process pid is alive and is the one that started at `start`."""
    if not pid_alive(pid):
        return False
    if os.name == "nt" or not start:
        return True
    return proc_start(pid) == start


def pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def process_table() -> dict:
    """{pid: (ppid, start)} from `ps` (POSIX); {} when it cannot be read."""
    if os.name == "nt":
        return {}
    try:
        out = subprocess.run(["/bin/ps", "-axo", "pid=,ppid=,lstart="], capture_output=True, timeout=10,
                             stdin=subprocess.DEVNULL).stdout.decode("ascii", "replace")
    except Exception:
        return {}
    table = {}
    for line in out.splitlines():
        f = line.split(None, 2)
        if len(f) == 3 and f[0].isdigit() and f[1].isdigit():
            table[int(f[0])] = (int(f[1]), f[2].strip())
    return table


def descendants(roots, table=None) -> dict:
    """{pid: start} of every process below the given pids (any session or group)."""
    table = process_table() if table is None else table
    kids = {}
    for pid, (ppid, _) in table.items():
        kids.setdefault(ppid, []).append(pid)
    out, todo = {}, list(roots)
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in out:
                out[c] = table[c][1]
                todo.append(c)
    return out


def kill_seen(seen: dict) -> None:
    """Kill every process in seen ({pid: start}) that is still the same
    process, and everything below them, until none is left (10 rounds)."""
    for _ in range(10):
        table = process_table()
        live = {p: s for p, s in seen.items() if p in table and table[p][1] == s}
        live.update(descendants(list(live), table))
        if not live:
            return
        seen.update(live)
        for p in live:
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.2)


def kill_tree(pid, start=None, owned=False) -> None:
    """Stop a worker and everything it started: on Windows its process tree;
    elsewhere its process group and every descendant. Unless the caller owns
    the process (the supervisor's unreaped child), it is killed only when its
    recorded start time is known and matches (an empty one: never killed)."""
    if not isinstance(pid, int) or pid <= 0:
        return
    if not owned and (not start or proc_start(pid) != start):
        return  # unknown (always so on Windows, which records no start time), or the pid names another process
    try:
        if os.name == "nt":
            exe = os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "System32", "taskkill.exe")
            subprocess.run([exe, "/T", "/F", "/PID", str(pid)], capture_output=True, timeout=30,
                           stdin=subprocess.DEVNULL)
            return
        seen = descendants([pid])
        seen[pid] = start or proc_start(pid)
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
        kill_seen(seen)
    except Exception:
        pass


def finalize(run: str, result: dict, do_restore: bool) -> bool:
    """Once per run (the supervisor; or `wait`/`cancel` when the supervisor is
    gone, then nothing is restored): restore or report, release the folder
    lock, write the final status. False when another process got there first."""
    folder = os.path.join(RUNS, run)
    try:
        os.close(os.open(os.path.join(folder, "final.lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        return False
    spec = read_json(os.path.join(folder, "run.json"))
    try:
        if spec.get("sandbox") == "workspace-write" and spec.get("cwd"):
            write_json(os.path.join(folder, "status.json"), dict(result, state="restoring"))
            try:
                if do_restore:
                    result["protect"] = restore(run)
                else:
                    result["restore_skipped"] = changed_only(run)
            except Exception as exc:
                result["restore_error"] = type(exc).__name__
            drop_lock(run, spec["cwd"])
    finally:
        result["state"] = "done"
        result.setdefault("seconds", round(time.time() - float(spec.get("started") or time.time()), 1))
        write_json(os.path.join(folder, "status.json"), result)
    return True


def prune() -> None:
    cutoff = time.time() - KEEP_DAYS * 86400
    try:
        names = os.listdir(RUNS)
    except OSError:
        return
    for name in names:
        p = os.path.join(RUNS, name)
        try:
            if RUN_ID.fullmatch(name) and os.lstat(p).st_mtime < cutoff \
                    and time.mktime(time.strptime(name[:16], "%Y%m%dT%H%M%SZ")) < cutoff:
                shutil.rmtree(p, ignore_errors=True)
        except (OSError, ValueError, OverflowError):
            pass


# --- verbs


def start() -> int:
    raw = sys.stdin.buffer.read(BRIEF_MAX + 1)
    if len(raw) > BRIEF_MAX:
        return refuse("the brief is larger than 1 MiB")
    text = raw.decode("utf-8", "replace").replace("\r\n", "\n")
    header, _, body = text.partition("\n")
    if not body.strip():
        return refuse("the brief after the WORKER line is empty")
    g = guard()
    reg = g["load_registry"]()
    if reg is None:
        return refuse("the provider registry could not be read")
    parsed = g["parse_worker_header"](reg, header.rstrip())
    if isinstance(parsed, str):
        return refuse(parsed)
    prov, model, effort, sandbox, fast = parsed
    why = g["provider_here"](reg, prov)
    if why:
        return refuse("%s is %s" % (prov, why))
    cwd = os.getcwd()
    why = cwd_problem(cwd)
    if why:
        return refuse(why)
    p = reg["providers"][prov]
    binary = shutil.which(p["binary"], path=os.environ.get("PATH"))
    if not binary:
        return refuse("`%s` is not installed or not on PATH" % p["binary"])
    version, why = version_problem(p, binary)
    if why:
        return refuse(why)
    os.makedirs(RUNS, mode=0o700, exist_ok=True)
    prune()
    run = g["claim_brief"](text)
    if not run or not RUN_ID.fullmatch(run):
        return refuse("this brief was not launched by a master through DR NO, or was already run once")
    folder = os.path.join(RUNS, run)
    try:
        os.mkdir(folder, 0o700)
    except FileExistsError:
        return refuse("run %s exists already" % run)
    write_json(os.path.join(folder, "run.json"), {"provider": prov, "model": model, "effort": effort,
                                                  "sandbox": sandbox, "cwd": cwd, "started": time.time()})
    if sandbox == "workspace-write":
        why = take_lock(cwd, run)
        if not why:
            why = save(cwd, folder)
            if why:
                drop_lock(run, cwd)
        if why:
            shutil.rmtree(folder, ignore_errors=True)
            return refuse(why)
    argv = build_argv(p, binary, model, effort, sandbox, cwd, os.path.join(folder, "last.md"), fast)
    if isinstance(argv, str):
        drop_lock(run, cwd)
        shutil.rmtree(folder, ignore_errors=True)
        return refuse(argv)
    with open(os.path.join(folder, "prompt.md"), "w", encoding="utf-8") as f:
        f.write(body)
    spec = {"provider": prov, "model": model, "effort": effort, "sandbox": sandbox, "cwd": cwd,
            "argv": argv, "version": version, "max_seconds": int(p.get("max_seconds") or 3600),
            "started": time.time()}
    write_json(os.path.join(folder, "run.json"), spec)
    write_json(os.path.join(folder, "status.json"), {"state": "starting"})
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    with open(os.devnull, "rb") as dn_in, open(os.path.join(folder, "supervisor.log"), "wb") as log:
        sup = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "_supervise", run],
                               stdin=dn_in, stdout=log, stderr=log, close_fds=True, **kw)
    spec["supervisor"], spec["supervisor_start"] = sup.pid, proc_start(sup.pid)
    write_json(os.path.join(folder, "run.json"), spec)
    return wait(run)


def supervise(run: str) -> int:
    """Detached: run the worker; stop it and every process it started after
    max_seconds or on cancel; restore protected paths; record its exit."""
    folder = os.path.join(RUNS, run)
    spec = read_json(os.path.join(folder, "run.json"))
    status = os.path.join(folder, "status.json")
    argv = spec.get("argv")
    if not isinstance(argv, list) or not argv:
        finalize(run, {"exit": 127, "failed": "no run.json"}, True)
        return 1
    kw = {"creationflags": 0x00000200} if os.name == "nt" else {"start_new_session": True}
    t0 = time.time()
    seen = {}
    with open(os.path.join(folder, "prompt.md"), "rb") as fin, \
            open(os.path.join(folder, "events.jsonl"), "wb") as fout, \
            open(os.path.join(folder, "stderr.log"), "wb") as ferr:
        try:
            proc = subprocess.Popen(argv, stdin=fin, stdout=fout, stderr=ferr, cwd=spec["cwd"],
                                    env=worker_env(), close_fds=True, **kw)
        except OSError as exc:
            finalize(run, {"exit": 127, "failed": "the worker did not start (%s)" % type(exc).__name__}, True)
            return 1
        pstart = proc_start(proc.pid)
        write_json(status, {"state": "running", "pid": proc.pid, "pid_start": pstart,
                            "supervisor_start": spec.get("supervisor_start", "")})
        deadline = t0 + int(spec.get("max_seconds") or 3600)
        timed_out = cancelled = False
        while True:
            try:
                code = proc.wait(timeout=0.25 if time.time() - t0 < 10 else 1)  # often at first: catch children early
                break
            except subprocess.TimeoutExpired:
                seen.update(descendants([proc.pid]))  # children, even in their own session
                cancelled = os.path.exists(os.path.join(folder, "cancel"))
                if cancelled or time.time() >= deadline:
                    timed_out = not cancelled
                    kill_tree(proc.pid, pstart, owned=True)
                    code = proc.wait()
                    break
    kill_seen(seen)  # whatever the worker left running, before the restore
    result = {"exit": code, "timed_out": timed_out, "seconds": round(time.time() - t0, 1)}
    if cancelled:
        result["cancelled"] = True
    finalize(run, result, True)
    return 0


def report(run: str, st: dict) -> int:
    folder = os.path.join(RUNS, run)
    spec = read_json(os.path.join(folder, "run.json"))
    try:
        with open(os.path.join(folder, "last.md"), "rb") as f:
            last = f.read(RESULT_MAX).decode("utf-8", "replace")
    except OSError:
        last = ""
    flags = "".join(" " + f for f, on in (("timed-out", st.get("timed_out")), ("cancelled", st.get("cancelled")),
                                          ("FAILED", st.get("failed"))) if on)
    out = ["DRNO-WORKER-RESULT run=%s provider=%s model=%s effort=%s sandbox=%s exit=%s seconds=%s%s" % (
        run, spec.get("provider"), spec.get("model"), spec.get("effort"), spec.get("sandbox"),
        st.get("exit"), st.get("seconds", "?"), flags)]
    if st.get("failed"):
        out.append("DRNO-WORKER-FAILED: %s" % st["failed"])
    pr = st.get("protect") or {}
    if pr.get("changed"):
        out.append("DRNO-WORKER-RESTORED: protected paths changed during the run (by the worker or anyone "
                   "else); the saved versions were put back: %s" % ", ".join(pr.get("restored", [])[:40] or ["(none)"]))
        if pr.get("moved"):
            out.append("DRNO-WORKER-REPLACED: the versions found after the run were moved to %s: %s"
                       % (os.path.join(folder, "replaced"), ", ".join(pr["moved"][:40])))
    for prob in pr.get("problems", [])[:20]:
        out.append("DRNO-WORKER-RESTORE-PROBLEM: %s" % prob)
    if pr.get("changed_again"):
        out.append("DRNO-WORKER-CHANGED-AGAIN: changed again within %d s after the restore (check them): %s"
                   % (RECHECK_SECONDS, ", ".join(pr["changed_again"][:40])))
    if "restore_skipped" in st:
        out.append("DRNO-WORKER-RESTORE-SKIPPED: the runner's supervisor was lost, so nothing was put back; "
                   "protected paths changed during the run: %s" % (", ".join(st["restore_skipped"][:40]) or "none"))
    if spec.get("sandbox") == "workspace-write":
        out.append("DRNO-WORKER-NOTE: treat the working folder as untrusted after this workspace-write run: nested "
                   "repositories and submodules can carry git config (filters, hooks, fsmonitor) that git status, "
                   "git diff and git add would run; use git status --ignore-submodules=all, review a throwaway "
                   "worktree with git diff --no-ext-diff --no-textconv from the parent checkout, or use read-only "
                   "workers.")
    if st.get("restore_error"):
        out.append("DRNO-WORKER-RESTORE-ERROR: protected files may not be as before (%s); check %s"
                   % (st["restore_error"], spec.get("cwd")))
    out.append(last.rstrip("\n") if last.strip() else "(the worker left no final message)")
    if st.get("exit") != 0:
        try:
            with open(os.path.join(folder, "stderr.log"), "rb") as f:
                tail = f.read()[-1500:].decode("utf-8", "replace")
            out.append("--- worker stderr (last lines) ---\n" + tail.rstrip("\n"))
        except OSError:
            pass
    out.append("DRNO-WORKER-END run folder: %s" % folder)
    sys.stdout.write("\n".join(out) + "\n")
    return 0


def _check_lost(run: str) -> None:
    """End a run whose supervisor is gone, or that is past max_seconds plus
    grace: stop the worker (if it is still the same process), restore nothing."""
    folder = os.path.join(RUNS, run)
    spec = read_json(os.path.join(folder, "run.json"))
    st = read_json(os.path.join(folder, "status.json"))
    if st.get("state") == "done":
        return
    if st.get("state") == "restoring":  # the supervisor died while restoring
        if "supervisor" in spec and not same_process(spec["supervisor"], spec.get("supervisor_start")):
            st = read_json(os.path.join(folder, "status.json"))
            if st.get("state") == "done":
                return  # it finished just before it exited
            st.update(state="done", restore_error="the runner's supervisor stopped during the restore")
            write_json(os.path.join(folder, "status.json"), st)
            drop_lock(run, spec.get("cwd") or "")
        return
    started = float(spec.get("started") or 0)
    over = started and time.time() > started + int(spec.get("max_seconds") or 3600) + GRACE_SECONDS
    gone = "supervisor" in spec and not same_process(spec["supervisor"], spec.get("supervisor_start"))
    if not (over or gone):
        return
    time.sleep(0.2)
    if read_json(os.path.join(folder, "status.json")).get("state") in ("done", "restoring"):
        return  # the supervisor got there just now
    if st.get("pid"):
        kill_tree(st["pid"], st.get("pid_start"))  # only if its start time is known and matches
    finalize(run, {"exit": None, "timed_out": bool(over),
                   "failed": "the run went past its time limit and was stopped" if over
                   else "the runner's supervisor stopped before the worker finished"}, False)


def _run_ok(run: str) -> bool:
    return bool(RUN_ID.fullmatch(run or "")) and os.path.isdir(os.path.join(RUNS, run))


def wait(run: str, limit=None) -> int:
    if not _run_ok(run):
        return refuse("no such run: %s" % str(run)[:80])
    if limit is None:
        try:
            limit = max(1, min(WAIT_SECONDS, int(os.environ.get("DRNO_WORKER_WAIT", WAIT_SECONDS))))
        except ValueError:
            limit = WAIT_SECONDS
    status = os.path.join(RUNS, run, "status.json")
    end = time.time() + limit
    checked = 0.0
    while True:
        st = read_json(status)
        if st.get("state") == "done":
            return report(run, st)
        if time.time() - checked >= 2:
            checked = time.time()
            _check_lost(run)
            continue
        if time.time() >= end:
            sys.stdout.write("DRNO-WORKER-PENDING run=%s (still running; run the wait command again)\n" % run)
            return 0
        time.sleep(0.5)


def cancel(run: str) -> int:
    """Ask the supervisor to stop the worker (it then restores as usual)."""
    if not _run_ok(run):
        return refuse("no such run: %s" % str(run)[:80])
    folder = os.path.join(RUNS, run)
    if read_json(os.path.join(folder, "status.json")).get("state") != "done":
        with open(os.path.join(folder, "cancel"), "w") as f:
            f.write("cancel\n")
    return wait(run, limit=max(WAIT_SECONDS // 2, RECHECK_SECONDS + 20))


def main(argv) -> int:
    if len(argv) == 1 and argv[0] == "start":
        return start()
    if len(argv) == 2 and argv[0] == "wait":
        return wait(argv[1])
    if len(argv) == 2 and argv[0] == "cancel":
        return cancel(argv[1])
    if len(argv) == 2 and argv[0] == "_supervise" and RUN_ID.fullmatch(argv[1]):
        return supervise(argv[1])
    return refuse("usage: worker_run.py start < brief | worker_run.py wait RUN | worker_run.py cancel RUN")


if __name__ == "__main__":
    try:
        code = main(sys.argv[1:])
    except Exception as exc:  # never a traceback with local values in the shim's context
        where = getattr(exc, "filename", None)
        code = refuse("runner error: %s%s%s" % (type(exc).__name__, " (%s)" % exc.strerror if getattr(exc, "strerror", None)
                                                else "", " at %s" % where if where else ""))
    sys.stdout.flush()
    sys.exit(code)
