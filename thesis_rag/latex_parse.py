"""LaTeX chapter loading and command stripping.

Keeps section titles, table bodies, raw equation/listing source.
Protects tables, equations, and listings so later chunking never splits them.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

from config import SKIP_CHAPTER_SUBSTRINGS, THESIS_DIR

_INPUT = re.compile(r"\\(?:input|include)\{([^}]+)\}")
_CHAPTER = re.compile(r"\\chapter\*?\{([^}]*)\}")
_SECTION = re.compile(r"\\section\*?\{([^}]*)\}")
_SUBSECTION = re.compile(r"\\subsection\*?\{([^}]*)\}")
_COMMENT = re.compile(r"(?<!\\)%[^\n]*")

# Atomic environments: stored whole, never split.
_ATOMIC_ENVS = (
    "table",
    "tabular",
    "longtable",
    "equation",
    "equation*",
    "align",
    "align*",
    "gather",
    "gather*",
    "multline",
    "lstlisting",
    "listing",
    "verbatim",
    "minted",
    "figure",
)


def _skip_title(title: str) -> bool:
    t = (title or "").strip().lower()
    return any(s in t for s in SKIP_CHAPTER_SUBSTRINGS)


def resolve_tex_path(raw: str, base: Path) -> Path:
    name = raw.strip()
    if not name.endswith(".tex"):
        candidate = base / f"{name}.tex"
        if candidate.exists():
            return candidate
    return (base / name).resolve()


def expand_inputs(tex: str, base: Path, seen: set | None = None) -> str:
    seen = seen if seen is not None else set()

    def repl(match: re.Match) -> str:
        path = resolve_tex_path(match.group(1), base)
        key = str(path)
        if key in seen or not path.exists():
            return ""
        seen.add(key)
        body = path.read_text(encoding="utf-8", errors="ignore")
        return expand_inputs(body, path.parent, seen)

    return _INPUT.sub(repl, tex)


def load_main_tex(thesis_dir: Path | None = None) -> Tuple[str, Path]:
    """Return expanded LaTeX from main.tex (or the only/root .tex file)."""
    root = Path(thesis_dir or THESIS_DIR)
    main = root / "main.tex"
    if not main.exists():
        tex_files = sorted(root.rglob("*.tex"))
        if not tex_files:
            raise FileNotFoundError(f"No .tex files under {root}")
        main = tex_files[0]
    raw = main.read_text(encoding="utf-8", errors="ignore")
    return expand_inputs(raw, main.parent), main


def protect_atomic_blocks(tex: str) -> Tuple[str, Dict[str, str]]:
    """Replace tables/equations/listings with <<ATOMIC_n>> placeholders."""
    blocks: Dict[str, str] = {}
    out = tex
    idx = 0
    for env in _ATOMIC_ENVS:
        pattern = re.compile(
            rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}",
            re.DOTALL,
        )

        def repl(match: re.Match, env_name: str = env) -> str:
            nonlocal idx
            key = f"<<ATOMIC_{idx}>>"
            idx += 1
            body = match.group(0)
            if env_name in {"equation", "equation*", "align", "align*", "gather", "gather*", "multline"}:
                blocks[key] = body  # keep raw LaTeX
            else:
                blocks[key] = body
            return f"\n{key}\n"

        out = pattern.sub(repl, out)

    def dollar_repl(match: re.Match) -> str:
        nonlocal idx
        key = f"<<ATOMIC_{idx}>>"
        idx += 1
        blocks[key] = match.group(0)
        return f"\n{key}\n"

    out = re.sub(r"\$\$.*?\$\$", dollar_repl, out, flags=re.DOTALL)
    return out, blocks


def strip_latex(tex: str, atomic: Dict[str, str]) -> str:
    """Remove commands/comments while keeping titles and restoring atomic blocks."""
    text = _COMMENT.sub("", tex)
    text = text.replace("\\&", "&").replace("\\%", "%")
    text = re.sub(r"\\(?:chapter|section|subsection)\*?\{([^}]*)\}", r"\n\n\1\n\n", text)
    text = re.sub(r"\\caption(?:\[[^\]]*\])?\{([^}]*)\}", r"\nCaption: \1\n", text)
    text = re.sub(r"\\label\{[^}]*\}", "", text)
    text = re.sub(r"\\cite[t|p]?\{[^}]*\}", "", text)
    text = re.sub(r"\\ref\{[^}]*\}", "", text)
    text = re.sub(r"\\(textbf|textit|emph|underline|texttt)\{([^}]*)\}", r"\2", text)
    text = re.sub(r"\\item\b", "\n- ", text)
    # Drop remaining commands of the form \cmd{...} / \cmd[...]{...} but not ATOMIC markers.
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?\{[^{}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", "", text)
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    for key, body in atomic.items():
        text = text.replace(key, f"\n{body.strip()}\n")
    return text.strip()


def split_chapters(tex: str, source_file: str) -> List[dict]:
    """Split expanded LaTeX into chapter dicts (before stripping)."""
    parts = _CHAPTER.split(tex)
    chapters: List[dict] = []
    if len(parts) == 1:
        # No \chapter — treat whole file as one chapter unless it is intro/refs.
        title = Path(source_file).stem.replace("_", " ")
        if not _skip_title(title):
            chapters.append({"title": title, "tex": parts[0], "source_file": source_file})
        return chapters
    # split() yields [preamble, title1, body1, title2, body2, ...]
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""
        if _skip_title(title):
            continue
        chapters.append({"title": title, "tex": body, "source_file": source_file})
    return chapters


def split_sections(chapter_tex: str) -> List[dict]:
    """Return section/subsection slices of a chapter's LaTeX body."""
    nodes: List[dict] = []
    sec_parts = _SECTION.split(chapter_tex)
    if len(sec_parts) == 1:
        return [{"section": "", "subsection": "", "tex": chapter_tex}]
    preamble = sec_parts[0]
    if preamble.strip():
        nodes.append({"section": "", "subsection": "", "tex": preamble})
    for i in range(1, len(sec_parts), 2):
        sec_title = sec_parts[i].strip()
        sec_body = sec_parts[i + 1] if i + 1 < len(sec_parts) else ""
        sub_parts = _SUBSECTION.split(sec_body)
        if len(sub_parts) == 1:
            nodes.append({"section": sec_title, "subsection": "", "tex": sec_body})
            continue
        if sub_parts[0].strip():
            nodes.append({"section": sec_title, "subsection": "", "tex": sub_parts[0]})
        for j in range(1, len(sub_parts), 2):
            nodes.append(
                {
                    "section": sec_title,
                    "subsection": sub_parts[j].strip(),
                    "tex": sub_parts[j + 1] if j + 1 < len(sub_parts) else "",
                }
            )
    return nodes
