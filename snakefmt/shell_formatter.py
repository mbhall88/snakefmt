import re
import subprocess
import uuid

from snakefmt.exceptions import InvalidShell

TAB = "    "

# Matches `{{...}}` escaped brace pairs — these encode literal shell `{...}` after
# Snakemake's str.format() render. Masked FIRST so the single-brace pattern doesn't
# partially match their inner content. Pattern: any content without nested braces.
_DOUBLE_BRACE_PATTERN = re.compile(r"\{\{.*?\}\}", flags=re.DOTALL)

# Matches single `{var}` Snakemake placeholders. The leading character class avoids
# matching shell function bodies like `foo() { echo bar }`. The negative
# lookahead/lookbehind guards against `{{...}}` which was already masked above.
# Intentionally permissive beyond the first character: captures {input[0]},
# {threads:02d}, {wildcards.sample}, etc.
_SINGLE_BRACE_PATTERN = re.compile(r"(?<!\{)\{([a-zA-Z0-9_][^{}]*)\}(?!\})")


def _mask_braces(code: str) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Replace `{{...}}` escaped brace pairs (whether or not they contain a
    variable) and single `{var}` Snakemake placeholders with opaque tokens.

    Masks in two passes: `{{...}}` first, then single `{var}` placeholders. This
    ordering prevents the single-brace pattern from matching inside double-brace
    content and ensures both forms survive shfmt unchanged.

    Uses a per-call UUID nonce in each token to eliminate any risk of collision
    with literal text that happens to look like a mask token.

    Returns (masked_code, tokens, originals) — tokens[i] is the exact string
    inserted for originals[i], so _unmask_braces can replace by value
    rather than by reconstructing the template.
    """
    nonce = uuid.uuid4().hex
    tokens: list[str] = []
    originals: list[str] = []

    def replace(match: re.Match[str]) -> str:
        token = f"__SNAKEFMT_{nonce}_{len(tokens)}__"
        tokens.append(token)
        originals.append(match.group(0))
        return token

    code = _DOUBLE_BRACE_PATTERN.sub(replace, code)
    code = _SINGLE_BRACE_PATTERN.sub(replace, code)
    return code, tuple(tokens), tuple(originals)


def _unmask_braces(
    code: str, tokens: tuple[str, ...], originals: tuple[str, ...]
) -> str:
    """Reverse of `_mask_braces`. Replaces each token by its stored
    string value rather than re-constructing from a template."""
    for token, original in zip(reversed(tokens), reversed(originals)):
        code = code.replace(token, original)
    return code


def _invoke_shfmt(code: str) -> str:
    """Run the bundled shfmt binary against `code`. Seam for future swaps —
    see docs/adr/0001-shell-formatter-distribution.md."""
    try:
        process = subprocess.run(
            ["shfmt", "-i", "4", "-ci", "-bn"],
            input=code,
            text=True,
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        raise InvalidShell(f"Invalid shell code. shfmt error: {e.stderr}") from e
    return process.stdout


# `<<` or `<<-` (not a `<<<` here-string), then the delimiter word. Bash allows any
# quoting in the word: 'END SCRIPT', "EOF", \EOF, E"OF".
_HEREDOC_START = re.compile(
    r"(?<!<)<<(?!<)-?\s*((?:'[^']*'|\"[^\"]*\"|\\.|[^\s<>|;&()'\"\\])+)"
)
_WORD_QUOTING = re.compile(r"'([^']*)'|\"([^\"]*)\"|\\(.)")
_HEREDOC_TOKEN_FMT = "__SNAKEFMT_HEREDOC_{nonce}_{idx}__"


def _heredoc_terminator(word: str) -> str:
    """The line that ends a heredoc: its delimiter word with the quoting removed."""
    return _WORD_QUOTING.sub(lambda m: "".join(g or "" for g in m.groups()), word)


def _looks_like_terminator(line: str, delim: str) -> bool:
    stripped = line.rstrip()
    if not stripped.endswith(delim):
        return False
    prefix = stripped[: -len(delim)]
    return re.fullmatch(r"[\s]*(\\[a-z])*", prefix) is not None


def _mask_heredocs(code: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Replace heredoc body+terminator with a placeholder so shfmt can parse around it.

    Returns (masked_code, blocks) where blocks[i] is (token, original_block_text).
    """
    nonce = uuid.uuid4().hex
    out_lines: list[str] = []
    blocks: list[tuple[str, str]] = []
    lines = code.splitlines(keepends=True)

    i = 0
    while i < len(lines):
        line = lines[i]
        m = _HEREDOC_START.search(line)
        if not m:
            out_lines.append(line)
            i += 1
            continue

        delim = _heredoc_terminator(m.group(1))
        out_lines.append(line)
        i += 1

        body_start = i
        terminator_idx: int | None = None
        while i < len(lines):
            if _looks_like_terminator(lines[i], delim):
                terminator_idx = i
                break
            i += 1

        if terminator_idx is None:
            # No terminator: not a heredoc (e.g. a `1<<2` shift). Keep scanning
            # from the next line; a truly unclosed heredoc is left for shfmt to
            # reject.
            i = body_start
            continue

        original_block = "".join(lines[body_start : terminator_idx + 1])
        token = _HEREDOC_TOKEN_FMT.format(nonce=nonce, idx=len(blocks))
        blocks.append((token, original_block))

        out_lines.append(token + "\n")
        out_lines.append(delim + "\n")
        i = terminator_idx + 1

    return "".join(out_lines), tuple(blocks)


def _unmask_heredocs(code: str, blocks: tuple[tuple[str, str], ...]) -> str:
    """Restore heredoc bodies + terminators masked by _mask_heredocs.

    Each token line and the delimiter line after it are replaced, indentation
    included, so the original body and terminator come back verbatim even after
    the block indent has been added.
    """
    for token, original in blocks:
        marker = re.compile(r"[ \t]*" + re.escape(token) + r"[^\n]*\n[^\n]*\n")
        code = marker.sub(lambda _m: original, code, count=1)
    return code


def format_shell_code(code: str, indent: str = "") -> str:
    """Format shell code using shfmt and indent each line by `indent`.

    Heredoc bodies, `{{...}}` escaped brace pairs and Snakemake `{var}`
    placeholders are masked as one-line tokens until after indenting, so they come
    back verbatim: shfmt never reformats them and the indent is never added inside
    them (issue #337). Heredocs are masked first so a brace token can't hide a
    heredoc start, and are restored last because a brace group may contain one.
    """
    masked, heredoc_blocks = _mask_heredocs(code)
    masked, brace_tokens, brace_originals = _mask_braces(masked)
    formatted = _invoke_shfmt(masked)
    formatted = _indent_outside_multiline_strings(formatted, indent)
    formatted = _unmask_braces(formatted, brace_tokens, brace_originals)
    return _unmask_heredocs(formatted, heredoc_blocks)


# Matches any Python triple-quoted string literal, with or without a prefix (f, r, b,
# etc.). Uses `"{3}|'{3}` so the closing backreference \2 matches the same quote style
# without needing backslash escapes that confuse formatters inside raw strings.
_TRIPLE_QUOTE_RE = re.compile(r"""^([a-zA-Z]*)("{3}|'{3})([\s\S]*?)(\2)$""")


def _indent_outside_multiline_strings(text: str, indent: str) -> str:
    """Indent each non-blank line by `indent`, skipping lines that start inside a
    multi-line shell string literal (single/double quotes or backticks).

    shfmt does not re-indent multiline string literal bodies. This function mirrors
    that — it adds the target indent to outer command lines but leaves multiline
    string content untouched. Heredoc bodies need no handling here: they are still
    masked as one-line tokens when this runs.
    """
    out_lines: list[str] = []
    state: str | None = None  # Can be: None, "'", '"', '`'

    for line in text.splitlines(keepends=True):
        # Do not indent lines starting inside a multiline string.
        should_indent = state is None

        # Scan character by character to track quote/backtick state transitions
        i = 0
        n = len(line)
        while i < n:
            char = line[i]
            if state == "'":
                if char == "'":
                    state = None
            elif state == '"':
                if char == "\\":
                    i += 1  # Skip escaped character inside double quotes
                elif char == '"':
                    state = None
            elif state == "`":
                if char == "\\":
                    i += 1  # Skip escaped character inside backticks
                elif char == "`":
                    state = None
            else:  # state is None
                if char == "\\":
                    i += 1  # Skip escaped character in normal code
                elif char == "#":
                    # Comments can only start at the beginning of a word
                    if i == 0 or line[i - 1].isspace() or line[i - 1] in ";|&()":
                        break  # Rest of line is comment: ignore
                elif char == "'":
                    state = "'"
                elif char == '"':
                    state = '"'
                elif char == "`":
                    state = "`"
            i += 1

        if should_indent and line.strip():
            out_lines.append(indent + line)
        else:
            out_lines.append(line)

    return "".join(out_lines)


def format_python_string_literal(literal: str, target_indent: int = 0) -> str:
    """Extracts shell code from a Python string literal, formats it, and re-wraps it.

    Only multiline triple-quoted strings are formatted. Single-line strings and any
    form that doesn't match a simple triple-quote pattern are returned unchanged.
    The literal is expected to arrive from `str(parameter)` — the caller guarantees
    no leading whitespace beyond what the parser appends (handled by `rstrip` below).
    """
    # Strip trailing whitespace: the parser appends a NEWLINE token after the
    # closing triple-quote, so the literal arrives as '"""..."""\n'. The caller
    # already rstrips the result, so this is safe.
    # rstrip only for matching/processing; non-matching literals are returned verbatim.
    original = literal
    match = _TRIPLE_QUOTE_RE.fullmatch(literal.rstrip())

    if not match:
        return original  # not a triple-quoted string literal; return unchanged

    prefix = match.group(1)
    quote = match.group(2)
    content = match.group(3)

    used_indent = TAB * target_indent
    indented_content = format_shell_code(content, used_indent)

    # Ensure it ends with a single newline before the closing quotes
    indented_content = indented_content.rstrip("\n") + "\n"

    # Prepend a newline if the first line is indented so it drops below opening quote
    if indented_content and not indented_content.startswith("\n"):
        indented_content = "\n" + indented_content

    # Indent the closing quote
    closing_quote = f"{used_indent}{quote}"

    return f"{prefix}{quote}{indented_content}{closing_quote}"
