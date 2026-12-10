# DR NO (model-guard) launcher. The plugin's PreToolUse hook runs it as
#   sh "${CLAUDE_PLUGIN_ROOT}/scripts/dr-no.sh"; exit 0
# in sh (macOS, Linux) or Git Bash (Windows), with the hook input on stdin.
#
# It never blocks a tool call. Claude Code reads exit status 2 as "block", and
# dash, bash and python use 2 for their own errors (a script they cannot open,
# a syntax error, an unknown option), so no child's status is passed on: every
# path ends with exit 0, and stdout carries nothing but a hook decision.
#
# A shell function named command, python3, printf, true or test (bash imports
# them from BASH_FUNC_* variables) cannot take the launch over: POSIX mode
# first (special builtins such as unset and exit then win over functions),
# then those functions are removed.
POSIXLY_CORRECT=1; unset -f command python3 python py printf true test 2>/dev/null
{ true 3<&0; } 2>/dev/null || exec </dev/null  # closed stdin: a $( ) pipe must not take fd 0
case $0 in */*) g=${0%/*}/model_guard.py;; *) g=model_guard.py;; esac
test -f "$g" || exit 0
# dr_no_run.py runs the guard from hash-checked bytecode where it may (see the
# stub); without it, the guard runs from source as before.
r=${g%model_guard.py}dr_no_run.py
test -f "$r" || r=$g
case ${OSTYPE-}:${OS-} in
msys*|cygwin*|*:Windows_NT) ;;
*)
  # macOS and Linux: python3 only, as before.
  command -v python3 >/dev/null 2>&1 || exit 0
  # The macOS /usr/bin/python3 stub runs the developer tools' python3; without
  # them it opens an install dialog. Builtins only, no fork, unless macOS has no
  # developer tools at all.
  if test -x /usr/bin/xcode-select \
      && test ! -x /Library/Developer/CommandLineTools/usr/bin/python3 \
      && test ! -x /var/db/xcode_select_link/usr/bin/python3 \
      && test ! -x /Applications/Xcode.app/Contents/Developer/usr/bin/python3; then
    case $(command -v python3) in /usr/bin/python3) exit 0;; esac
  fi
  o=$(command python3 -I "$r" 2>/dev/null) || exit 0
  case $o in '{"hookSpecificOutput"'*) printf '%s' "$o";; esac
  exit 0;;
esac
# Windows (Git Bash): the interpreter may be py, python3 or python, and
# python3.exe or python.exe may be the Microsoft Store stub, which exits 9009.
# The guard itself always exits 0, so a non-zero status means this candidate
# did not run it: try the next one with the same input. None works: allow.
i=$(command cat 2>/dev/null; printf x) || exit 0
i=${i%x}
for p in "py -3" python3 python; do
  command -v "${p%% *}" >/dev/null 2>&1 || continue
  # $p unquoted on purpose: "py -3" is a program and its option.
  o=$(printf '%s' "$i" | command $p -I "$r" 2>/dev/null) || continue
  case $o in '{"hookSpecificOutput"'*) printf '%s' "$o";; esac
  exit 0
done
exit 0
