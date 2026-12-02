"""Генератор полной AST-карты кода проекта (`docs/КАРТА-КОДА.md`).

Сканирует через встроенный `ast` все активные `.py`-модули `goldlab/goldlab/` (без `archive/`,
но со сводной статистикой по архиву) + JS/HTML-файлы веб-студии `lab/ui/`.
Для каждого файла извлекает назначение, классы, функции, зависимости (`imports`) и обратные связи (`used_by`).
"""
from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = REPO_ROOT / "goldlab" / "goldlab"
OUT_MD = REPO_ROOT / "docs" / "КАРТА-КОДА.md"


def _module_name(py_path: Path) -> str:
    rel = py_path.relative_to(PKG_ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_import(cur_mod: str, is_pkg_init: bool, node: ast.AST, known_mods: Set[str]) -> Set[str]:
    out: Set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            name = alias.name
            if name in known_mods:
                out.add(name)
            elif name.startswith("goldlab."):
                parts = name.split(".")
                while len(parts) > 1:
                    cand = ".".join(parts)
                    if cand in known_mods:
                        out.add(cand)
                        break
                    parts.pop()
    elif isinstance(node, ast.ImportFrom):
        level = node.level or 0
        mod = node.module or ""
        if level > 0:
            base_parts = cur_mod.split(".")
            if not is_pkg_init:
                base_parts = base_parts[:-1]
            if level > 1:
                base_parts = base_parts[: -(level - 1)]
            full_base = ".".join(base_parts + ([mod] if mod else []))
        else:
            full_base = mod
        if full_base in known_mods:
            out.add(full_base)
        for alias in node.names:
            sub = f"{full_base}.{alias.name}" if full_base else alias.name
            if sub in known_mods:
                out.add(sub)
        if not out and full_base.startswith("goldlab."):
            parts = full_base.split(".")
            while len(parts) > 1:
                cand = ".".join(parts)
                if cand in known_mods:
                    out.add(cand)
                    break
                parts.pop()
    return out


def _short_doc(node: ast.Module) -> str:
    doc = ast.get_docstring(node) or ""
    line = doc.strip().splitlines()[0].strip() if doc.strip() else "—"
    line = line.replace("|", "/")
    return line[:135] + ("…" if len(line) > 135 else "")


def _parse_active_modules(active_py: List[Path]):
    mod_to_path: Dict[str, Path] = {_module_name(p): p for p in active_py}
    known_mods = set(mod_to_path.keys())
    info: Dict[str, Dict[str, object]] = {}
    deps: Dict[str, Set[str]] = defaultdict(set)
    rdeps: Dict[str, Set[str]] = defaultdict(set)

    for mod, path in sorted(mod_to_path.items()):
        src = path.read_text(encoding="utf-8", errors="replace")
        lines = src.count("\n") + 1
        try:
            tree = ast.parse(src, filename=str(path))
        except SyntaxError:
            info[mod] = {"path": path, "lines": lines, "doc": "(SyntaxError)", "classes": [], "funcs": []}
            continue

        is_init = path.name == "__init__.py"
        classes: List[str] = []
        funcs: List[str] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [
                    n.name for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
                ]
                m_str = f"({', '.join(methods[:6])}{'…' if len(methods) > 6 else ''})" if methods else ""
                classes.append(f"`{node.name}`{m_str}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                funcs.append(f"`{node.name}`")

        file_deps: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                file_deps |= _resolve_import(mod, is_init, node, known_mods)
        file_deps.discard(mod)
        deps[mod] = file_deps
        for d in file_deps:
            rdeps[d].add(mod)

        info[mod] = {
            "path": path,
            "lines": lines,
            "doc": _short_doc(tree),
            "classes": classes,
            "funcs": funcs,
        }
    return info, deps, rdeps


def _render_module_block(m: str, it: Dict[str, object], d_list: List[str], r_list: List[str]) -> List[str]:
    rel_p = it["path"].relative_to(REPO_ROOT).as_posix()
    blk = [f"### `{m}` (`{rel_p}`, {it['lines']} строк)", f"- **Назначение:** {it['doc']}"]
    if it["classes"]:
        blk.append(f"- **Классы:** {', '.join(it['classes'])}")
    if it["funcs"]:
        f_show = it["funcs"][:14]
        blk.append(f"- **Функции ({len(it['funcs'])}):** {', '.join(f_show)}{' …' if len(it['funcs']) > 14 else ''}")
    blk.append(
        f"- **Зависит от (`imports`, {len(d_list)}):** "
        + (", ".join(f"`{x}`" for x in d_list) if d_list else "*(только stdlib/numpy/scipy/cupy/numba)*")
    )
    if len(r_list) <= 12:
        blk.append(
            f"- **От него зависят (`used_by`, {len(r_list)}):** "
            + (", ".join(f"`{x}`" for x in r_list) if r_list else "*(точка входа / лист)*")
        )
    else:
        blk.append(
            f"- **От него зависят (`used_by`, {len(r_list)}):** "
            + ", ".join(f"`{x}`" for x in r_list[:10])
            + f" … *(и ещё {len(r_list) - 10})*"
        )
    blk.append("")
    return blk


def _render_ui_section(ui_files: List[Path]) -> List[str]:
    out = [
        f"\n## 9. Веб-интерфейс Студии (`goldlab/goldlab/lab/ui/`) — `{len(ui_files)}` файлов\n",
        "| Файл | Строк | Компоненты / API-эндпоинты |",
        "|---|---:|---|",
    ]
    for uf in ui_files:
        txt = uf.read_text(encoding="utf-8", errors="replace")
        n_ln = txt.count("\n") + 1
        classes_js = re.findall(r"class\s+(\w+)", txt)
        apis_js = sorted(set(re.findall(r"/api/[a-zA-Z0-9_/-]+", txt)))
        parts = []
        if classes_js:
            parts.append("классы: " + ", ".join(f"`{c}`" for c in classes_js))
        if apis_js:
            parts.append("API: " + ", ".join(f"`{a}`" for a in apis_js[:6]) + ("…" if len(apis_js) > 6 else ""))
        out.append(f"| `{uf.name}` | {n_ln} | {' ; '.join(parts) or 'HTML/стили/обёртка'} |")
    return out




def build_code_map() -> str:
    all_py = sorted(PKG_ROOT.rglob("*.py"))
    active_py = [p for p in all_py if "archive" not in p.relative_to(PKG_ROOT).parts]
    archive_py = [p for p in all_py if "archive" in p.relative_to(PKG_ROOT).parts]
    info, deps, rdeps = _parse_active_modules(active_py)

    groups_order = [
        ("world", "1. Ядро кристалла и решётки (`goldlab/world/`)"),
        ("physics", "2. Физика, пропагатор, калибровочные поля (`goldlab/physics/`)"),
        ("instruments", "3. Приборы, спектры и измерения (`goldlab/instruments/`)"),
        ("quantum", "4. 10D Квантовый компьютер и кристаллическая факторизация (`goldlab/quantum/`)"),
        ("experiments", "5. Реестр экспериментов и проверок (`goldlab/experiments/`)"),
        ("lab", "6. Веб-студия и API (`goldlab/lab/`)"),
        (".", "7. Корень пакета (`goldlab/`)"),
        ("scripts", "8. Скрипты-опыты и верификаторы (`goldlab/scripts/`)"),
    ]
    by_group: Dict[str, List[str]] = defaultdict(list)
    for mod in sorted(info.keys()):
        rel = info[mod]["path"].relative_to(PKG_ROOT)
        by_group[rel.parts[0] if len(rel.parts) > 1 else "."].append(mod)

    layer_edges: Counter[Tuple[str, str]] = Counter()
    for mod, dset in deps.items():
        g1 = info[mod]["path"].relative_to(PKG_ROOT).parts[0] if len(info[mod]["path"].relative_to(PKG_ROOT).parts) > 1 else "."
        for d in dset:
            g2 = info[d]["path"].relative_to(PKG_ROOT).parts[0] if len(info[d]["path"].relative_to(PKG_ROOT).parts) > 1 else "."
            if g1 != g2:
                layer_edges[(g1, g2)] += 1

    ui_dir = PKG_ROOT / "lab" / "ui"
    ui_files = sorted(list(ui_dir.glob("*.js")) + list(ui_dir.glob("*.html"))) if ui_dir.exists() else []

    out: List[str] = [
        "# Карта кода проекта `Commit_Labs` (AST-иерархия и граф зависимостей)\n",
        "> Сгенерировано автоматически скриптом `goldlab/goldlab/scripts/gen_code_map.py` через Python `ast`.\n",
        f"- **Активных Python-модулей (`goldlab/goldlab/` без `archive/`):** `{len(active_py)}` ({sum(int(info[m]['lines']) for m in info):,} строк)",
        f"- **Файлов веб-интерфейса (`lab/ui/`):** `{len(ui_files)}`",
        f"- **Архивных файлов (`goldlab/goldlab/archive/`):** `{len(archive_py)}` (исключены из детальной карты)\n",
        "## 0. Архитектура слоёв (кто от кого зависит)\n",
        "```text",
        "world (10D кристалл, решётка, окно, GPU/CPU compute)",
        "  ▲",
        "  ├── physics (пропагатор, дирак, неабелевы поля, массы, инфляция)",
        "  ├── instruments (спектры, SO(10), поля, измерения)",
        "  ├── quantum (10D ромб-DAG, Knill/Exchange, арбитр, QEC, GPU statevec, WaveMesh, SIQS)",
        "  └── experiments (реестр REG проверок) ◄── lab (HTTP-сервер, API, UI studio.html + qc.js)",
        "  ▲",
        "  └── scripts (самостоятельные опыты, верификаторы и бенчмарки)",
        "```\n",
        "| Слой-источник → Слой-цель | Число импортов |",
        "|---|---:|",
    ]
    for (g1, g2), cnt in layer_edges.most_common():
        out.append(f"| `{g1}` → `{g2}` | {cnt} |")

    out.append("\n## Топ-15 ключевых узлов (максимум обратных зависимостей `used_by`)\n")
    out.append("| Модуль | Строк | Используется в | Зависит от | Назначение |")
    out.append("|---|---:|---:|---:|---|")
    for m in sorted(info.keys(), key=lambda x: (-len(rdeps[x]), x))[:15]:
        out.append(f"| `{m}` | {info[m]['lines']} | **{len(rdeps[m])}** | {len(deps[m])} | {info[m]['doc']} |")

    for gkey, gtitle in groups_order:
        mods = by_group.get(gkey, [])
        if not mods:
            continue
        out.append(f"\n## {gtitle} — `{len(mods)}` файлов\n")
        if gkey != "scripts":
            for m in mods:
                out.extend(_render_module_block(m, info[m], sorted(deps[m]), sorted(rdeps[m])))
        else:
            out.append("| Скрипт | Строк | Зависит от (`goldlab.*`) | Назначение |")
            out.append("|---|---:|---|---|")
            for m in mods:
                it = info[m]
                d_list = sorted(deps[m])
                d_str = ", ".join(f"`{x.replace('goldlab.', '')}`" for x in d_list[:6]) + ("…" if len(d_list) > 6 else "")
                out.append(f"| `{m.replace('goldlab.scripts.', '')}` | {it['lines']} | {d_str or '—'} | {it['doc']} |")

    if ui_files:
        out.extend(_render_ui_section(ui_files))

    return "\n".join(out) + "\n"


def main() -> int:
    md = build_code_map()
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"OK: записана AST-карта кода -> {OUT_MD} ({len(md):,} байт, {md.count(chr(10))} строк)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
