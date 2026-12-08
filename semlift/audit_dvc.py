"""Dev check: every data path / semlift module a stage's cmd reads must be declared as a dep (or be one of its outs).
Wrong invalidation is silent, so run this after editing dvc.yaml:  python -m semlift.audit_dvc   (needs `pip install dvc`)"""
import ast, os, re, sys
from dvc.repo import Repo


def imports_of(mod):
    """semlift modules a module imports (transitively)."""
    seen, todo = set(), [mod]
    while todo:
        m = todo.pop(); p = f"semlift/{m}.py"
        if m in seen or not os.path.exists(p):
            continue
        seen.add(m)
        for n in ast.walk(ast.parse(open(p).read())):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("semlift."):
                todo.append(n.module.split(".", 1)[1])
            elif isinstance(n, ast.ImportFrom) and n.module == "semlift":
                todo += [a.name for a in n.names]
    return seen


def covered(path, declared):
    path = path.rstrip("/")
    return any(path == d or path.startswith(d + "/") or d.startswith(path + "/") for d in declared)


def main():
    bad = 0
    for s in Repo().index.stages:
        deps = {os.path.relpath(d.fs_path) for d in s.deps}; outs = {os.path.relpath(o.fs_path) for o in s.outs}
        m = re.search(r"-m semlift\.(\w+)", s.cmd or "")
        miss = []
        for tok in re.findall(r"(?<![\w/.-])(data/[^\s\"']+)", s.cmd or ""):
            if not covered(tok, deps | outs):
                miss.append(tok)
        if m:
            code = {f"semlift/{x}.py" for x in imports_of(m.group(1))}
            miss += sorted(c for c in code if c not in deps)
        if miss:
            bad += 1; print(f"[{s.addressing}] undeclared: {miss}")
    print("OK: every stage declares what its command reads" if not bad else f"{bad} stage(s) with undeclared inputs")
    return bad


if __name__ == "__main__":
    sys.exit(bool(main()))
