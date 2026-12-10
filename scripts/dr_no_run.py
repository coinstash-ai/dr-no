# DR NO (model-guard) start-up stub. dr-no.sh runs it as `python3 -I dr_no_run.py`;
# it runs model_guard.py as __main__, exactly as `python3 -I model_guard.py` would,
# but from cached bytecode when it can: compiling the guard and the standard
# modules it imports (macOS's developer-tools Python ships them uncompiled) is
# most of its start-up time. The cache is used only when this folder is inside
# a Claude Code plugins folder (`.claude/plugins/`), which the guard does not let
# a master session write. The guard's own bytecode is checked against the
# source's hash on every run. Anywhere else, and on any error reading or
# writing the cache, everything is compiled from source as before: no error
# here ever stops the guard from running.
import marshal
import os
import sys

GUARD_IMPORTS = ("json", "ntpath", "os", "posixpath", "re", "shlex", "sys", "time")


def drop(folder):
    """Delete a cache folder (it is rebuilt on the next run)."""
    try:
        for top, dirs, names in os.walk(folder, topdown=False):
            for n in names:
                os.remove(os.path.join(top, n))
            for d in dirs:
                os.rmdir(os.path.join(top, d))
        os.rmdir(folder)
    except Exception:
        pass


def cached_imports(prefix):
    """Import the guard's standard modules with their bytecode under prefix
    (Python checks it against each source's time and size). On any error,
    forget them so the guard imports them from source, and delete the cache
    (a truncated file there would fail every run)."""
    if not hasattr(sys, "pycache_prefix"):
        return  # Python 3.7
    before = set(sys.modules)
    old = (sys.pycache_prefix, sys.dont_write_bytecode)
    try:
        sys.pycache_prefix, sys.dont_write_bytecode = prefix, False  # macOS's sets it
        for name in GUARD_IMPORTS:
            __import__(name)
    except Exception:
        for name in set(sys.modules) - before:
            del sys.modules[name]
        drop(prefix)
    finally:
        sys.pycache_prefix, sys.dont_write_bytecode = old


def hashing():
    """(MAGIC_NUMBER, cache_from_source, source_hash) as importlib.util has
    them, without its 25 ms import where the interpreter allows."""
    try:
        import _imp
        import _frozen_importlib_external as ext
        key = getattr(_imp, "pyc_magic_number_token", None)  # 3.14 on
        key = getattr(ext, "_RAW_MAGIC_NUMBER") if key is None else key  # 3.7 to 3.13
        return ext.MAGIC_NUMBER, ext.cache_from_source, lambda d: _imp.source_hash(key, d)
    except Exception:
        from importlib.util import MAGIC_NUMBER, cache_from_source, source_hash
        return MAGIC_NUMBER, cache_from_source, source_hash


def load(src, data):
    """The guard's code object: from the cache when it may be used and is
    current, else compiled (and the cache written for the next run)."""
    here = os.path.realpath(os.path.dirname(src)).replace("\\", "/").lower() + "/"
    if "/.claude/plugins/" not in here:
        return compile(data, src, "exec", dont_inherit=True)
    magic, cache_from_source, source_hash = hashing()
    pyc = cache_from_source(src)
    head = magic + b"\x03\x00\x00\x00" + source_hash(data)  # flags 3: checked hash
    lib = os.path.join(os.path.dirname(pyc), "lib")
    try:
        with open(pyc, "rb") as f:
            if f.read(16) == head:
                code = marshal.loads(f.read())
                if os.path.isdir(lib) or os.access(os.path.dirname(pyc), os.W_OK):
                    cached_imports(lib)  # the guard's cache works: use it for its imports too
                return code
    except Exception:
        pass
    code = compile(data, src, "exec", dont_inherit=True)
    tmp = "%s.%d.tmp" % (pyc, os.getpid())
    try:
        os.makedirs(os.path.dirname(pyc), exist_ok=True)
        with open(tmp, "wb") as f:
            f.write(head + marshal.dumps(code))
        os.replace(tmp, pyc)
    except Exception:
        try:
            os.remove(tmp)
        except Exception:
            pass
        return code  # the folder cannot be written: keep the standard library's own bytecode
    cached_imports(lib)
    return code


src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_guard.py")
with open(src, "rb") as f:
    data = f.read()
try:
    code = load(src, data)
except Exception:  # any error in the cache logic: run the guard from source
    code = compile(data, src, "exec", dont_inherit=True)
sys.argv[0] = src
exec(code, {"__name__": "__main__", "__file__": src})
