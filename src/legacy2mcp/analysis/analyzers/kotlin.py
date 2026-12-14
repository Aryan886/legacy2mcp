"""
Kotlin analyzer for `legacy2mcp analyze`, built on tree-sitter. Nothing from
the scanned repo is executed or compiled.

Per file it extracts the package, imports (explicit, `as` aliases, wildcards),
classes/objects/interfaces (including nested types and companion objects) and
functions (top-level, members, extension functions) with qualnames, parameters,
KDoc first lines and `suspend` flags; overloads merge into one record.

Calls are recorded as resolvable strings per design 5.3: receivers resolve
through the scope maps (parameters, locals, class properties, primary-constructor
`val`/`var` parameters, companion properties, top-level properties) and then
through the file's imports or its own package, giving
`<module of the receiver's type>.<qualname of the receiver's type>.<method>`.
Entry points cover Spring Boot routes and `@Scheduled` jobs; side effects
cover Spring Data, `JdbcTemplate`/raw SQL, Exposed, `RestTemplate`/`WebClient`,
Stripe, mail and queue templates.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple

from legacy2mcp.analysis.analyzers import jvm
from legacy2mcp.analysis.analyzers.base import FileResult
from legacy2mcp.analysis.analyzers.common import sql_effect
from legacy2mcp.analysis.analyzers.java import (
    _PARAM_LOCATIONS,
    _SPRING_AUTH_ANNOTATIONS,
    _SPRING_MAPPINGS,
    join_route,
)
from legacy2mcp.analysis.model import Class, EntryPoint, Function, Module, Param, SideEffect
from legacy2mcp.analysis.walk import SourceFile

LANGUAGES = ("kotlin",)

PARSE_ERROR = "tree-sitter reported syntax errors; parsed partially"

# Nesting cap: every place that builds qualified names (`_scan_file_types`,
# `_walk_declarations`) stops reading declarations below this many levels, so
# name lengths -- and therefore time and memory -- stay linear in file size
# (64 levels is far beyond real code). Declarations deeper than the cap are
# not read, and `parse_error` names the line where the cap was hit.
_MAX_NESTING_DEPTH = 64

# Cap for retained per-call strings (`Function.calls` entries,
# `SideEffect.detail`, and `SideEffect.call` via `_display_call`), applied
# in the same style: `[:119] + "…"`. A call whose resolved name would
# exceed the cap is recorded as written instead, without building the long
# string.
_CALL_NAME_CAP = 120

# Above this prefix length a member's qualified name is not built as
# `prefix + name` (item 50): the prefix is cut to the cap plus a `…`
# marker, with the length check made before the string is built, so a very
# long class name cannot be copied into every member's `Function.qualname`
# (and every entry point's `handler`). 1,024 characters: real class names
# are far shorter, and the deepest qualname the nesting cap can produce
# (64 levels) stays whole under it, so nothing changes for anything the
# cap allows to be read. Members stay distinct through their own names,
# which the bounded form keeps as their own `.`-separated segment.
_QUALNAME_PREFIX_CAP = 1024


def _member_qualname(prefix: str, name: str) -> str:
    """`prefix.name` for a member, bounded: a prefix past
    `_QUALNAME_PREFIX_CAP` is cut to the cap plus a `…` marker, with the
    member name kept as its own trailing segment (`prefix[:cap]…​.name`),
    so suffix lookups still match it. The length check comes first, so the
    long string is never built (item 50)."""
    if len(prefix) <= _QUALNAME_PREFIX_CAP:
        return prefix + name
    return prefix[:_QUALNAME_PREFIX_CAP] + "…" + "." + name

# Spring Data base interfaces; an interface declared in this file extending one
# of these is a repository even with a nonstandard name (design 5.6).
SPRING_DATA_BASES = {
    "JpaRepository", "CrudRepository", "PagingAndSortingRepository",
    "Repository", "ReactiveCrudRepository", "CoroutineCrudRepository",
}

# Exposed DSL (design 5.6): effects need positive evidence -- the receiver must
# be a type reference and the file must import org.jetbrains.exposed... or
# declare a type whose base ends in `Table`.
EXPOSED_IMPORT_PREFIX = "org.jetbrains.exposed"
EXPOSED_WRITE_METHODS = {
    "insert", "insertIgnore", "update", "deleteWhere", "deleteIgnoreWhere",
    "upsert", "deleteAll",
}
EXPOSED_READ_METHODS = {"select", "selectAll"}

# Methods that can execute a SQL string, for the R4 gate: a SQL-looking
# literal only counts as a database effect on one of these calls (or on a
# receiver the shared classifier already treats as a database client).
_SQL_EXEC_METHODS = {
    "execute", "executeQuery", "executeUpdate", "query", "queryForObject",
    "queryForList", "queryForRowSet", "queryForMap", "update", "batchUpdate",
    "createNativeQuery", "createQuery",
}

# Kotlin's `@RequestPart` binds a multipart part; the frozen Java table has no
# entry for it, so the analyzer overlays one (java.py is not edited).
PARAM_LOCATIONS = {**_PARAM_LOCATIONS, "RequestPart": "form"}

# Values of Spring's `RequestMethod` enum. `method = [...]` on a
# `@RequestMapping` keeps only these, deduplicated in first-occurrence order
# (a repeated or unknown value must not multiply or invent entry points);
# a list holding none of them falls back to `ANY`, as an absent list does.
_REQUEST_METHODS = frozenset(
    {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE"}
)

# Entry-reconciliation guard (design 5.7): lines holding a mapping or
# `@Scheduled` annotation, and `fun` declarations, found in comment-stripped
# source. Annotation names are matched after import resolution (see
# `entry_marker_lines` and `_annotation_identity`) so the guard agrees with
# the entry walk. The leading class is `[^\W\d]` (a Unicode word character
# that is not a digit) -- the same identifier rule `\w` gives the AST path,
# so a non-ASCII alias is matched too. The `fun` bounds are finite
# (`{0,100}`, `{0,8}`) so a hostile file cannot make a single match attempt
# scan to EOF (`[^<>\n]` also keeps the generic group from crossing lines).
_ANNOTATION_NAME_RE = re.compile(r"@([^\W\d]\w*(?:\.[^\W\d]\w*)*)")
_MAPPING_ANNOTATIONS = frozenset(
    {"GetMapping", "PostMapping", "PutMapping", "DeleteMapping", "PatchMapping", "RequestMapping"}
)
_CLASS_DECL_LINE_RE = re.compile(r"(?:class|object|interface)\b")
_DECLARATION_KINDS = frozenset(
    {"class_declaration", "object_declaration", "companion_object", "function_declaration"}
)


def _is_declaration_kind(type_name: str) -> bool:
    return type_name in _DECLARATION_KINDS
_CLASS_MODIFIERS = {
    "internal", "private", "protected", "public", "data", "enum", "sealed",
    "abstract", "open", "inner", "annotation", "value", "expect", "actual",
}
_FUN_DECL_RE = re.compile(
    r"(?<![\w.])fun\s+(?:<[^<>\n]{0,100}>\s*)?[A-Za-z_]\w*\s{0,8}\("
    r"|(?<![\w.])fun\s{0,8}\("
)

_AVAILABLE: bool | None = None
_PARSER: Any = None  # cached tree-sitter Parser, built once by available()

# Sentinel: the name is declared nowhere in scope (a declared-but-untyped
# variable stores None instead, so receivers of unknown type stay as written).
_UNRESOLVED: Any = object()


def available() -> bool:
    """True when tree-sitter and the Kotlin grammar import AND build (cached).

    The parser is built here, not in `KotlinAnalyzer.__init__`: a damaged or
    ABI-incompatible native wheel can raise OSError/TypeError at build time,
    and `default_analyzers()` runs `available()` unconditionally — a raise
    would abort every `analyze` run, even for Python-only repos."""
    global _AVAILABLE, _PARSER
    if _AVAILABLE is None:
        try:
            import tree_sitter
            import tree_sitter_kotlin

            language = tree_sitter.Language(tree_sitter_kotlin.language())
            _PARSER = tree_sitter.Parser(language)
            _AVAILABLE = True
        except Exception:  # noqa: BLE001 - any failure means "not available"
            _AVAILABLE = False
    return _AVAILABLE


def strip_noncode(text: str) -> str:
    """Blank out comments and string-literal contents, keeping every newline
    (line numbers survive) and the quote characters, so marker scanning sees
    code only: `// ...` line comments, nested `/* ... */` block comments,
    triple-double-quoted raw strings (no escapes), double-quoted strings with
    backslash escapes, and single-quoted char literals."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j == -1 else j
            continue
        if text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth += 1
                    j += 2
                elif text.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            out.append("\n" * text.count("\n", i, j))
            i = j
            continue
        if text.startswith('"""', i):
            j = text.find('"""', i + 3)
            j = n if j == -1 else j + 3
            out.append('"""' + "\n" * text.count("\n", i, j) + '"""')
            i = j
            continue
        if text[i] in "\"'":
            quote = text[i]
            out.append(quote)
            i += 1
            while i < n:
                c = text[i]
                if c == "\n":
                    out.append("\n")  # keep line numbers even in a broken literal
                    i += 1
                    continue
                if c == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c == quote:
                    out.append(quote)
                    i += 1
                    break
                out.append(" ")
                i += 1
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


# Historical name; the function now masks string contents as well (R6).
strip_comments = strip_noncode


def _annotation_identity(written: str, imports: dict[str, str] | None) -> str:
    """An annotation's identity: an UNQUALIFIED written name is resolved
    through the file's imports (`alias` -> imported path -> last segment), so
    `@Get` from `import …GetMapping as Get` is a `GetMapping`; a qualified
    name keeps its own last segment (Kotlin resolves its package path, so an
    alias of the same short name cannot shadow it); a name that imports
    nothing stays as written."""
    if "." in written:
        return written.rsplit(".", 1)[-1]
    path = imports.get(written) if imports else None
    return path.rsplit(".", 1)[-1] if path else written


def entry_marker_lines(text: str, imports: dict[str, str] | None = None) -> list[int]:
    """1-based lines holding a method-level `@(Get|Post|Put|Delete|Patch|
    Request)Mapping` or `@Scheduled`. Each `@Name` token on a line is resolved
    through `imports` exactly as the entry walk resolves annotations, so this
    sweep behind the parse-error guard stays in agreement with it. A mapping
    line whose next non-blank, non-annotation line starts a `class`/`object`/
    `interface` is class-level and excluded; `@Scheduled` lines always count."""
    lines = text.split("\n")
    markers: list[int] = []
    for idx, line in enumerate(lines):
        scheduled = False
        mapping = False
        for m in _ANNOTATION_NAME_RE.finditer(line):
            if m.end() < len(line) and line[m.end()] == ":":
                continue  # a use-site target (`@field:X`), not an annotation
            ident = _annotation_identity(m.group(1), imports)
            if ident == "Scheduled":
                scheduled = True
            elif ident in _MAPPING_ANNOTATIONS:
                mapping = True
        if not (scheduled or mapping):
            continue
        class_level = False
        if mapping:
            # A class-level `@RequestMapping` sits directly above the class
            # keyword in real code; cap the lookahead at 20 lines so a file of
            # nothing but annotation lines cannot make this scan quadratic.
            # Past the cap the marker is treated as method-level (counted).
            # Leading class modifiers (`internal data class …`) still count as
            # the declaration, and lines that continue an unclosed annotation
            # `(` are skipped.
            open_parens = 0
            open_parens += line.count("(") - line.count(")")
            for offset in range(1, 21):
                if idx + offset >= len(lines):
                    break
                stripped_line = lines[idx + offset].strip()
                if open_parens > 0:
                    open_parens += stripped_line.count("(") - stripped_line.count(")")
                    continue
                if not stripped_line or stripped_line.startswith("@"):
                    open_parens += stripped_line.count("(") - stripped_line.count(")")
                    continue
                words = stripped_line.split()
                i = 0
                while i < len(words) and words[i] in _CLASS_MODIFIERS:
                    i += 1
                if i < len(words) and _CLASS_DECL_LINE_RE.match(words[i]):
                    class_level = True
                break
        if not class_level:
            markers.append(idx + 1)
    return markers


def lost_entry_lines(marker_lines: list[int], emitted_lines: set[int]) -> list[int]:
    """Marker lines with no emitted entry, ascending."""
    return [line for line in sorted(marker_lines) if line not in emitted_lines]


def module_name(package: str, first_type: str | None, rel: str) -> str:
    """`<package>.<FirstTopLevelType>`; with no top-level type, `<file stem>Kt` (design 5.3)."""
    stem = rel.rsplit("/", 1)[-1]
    if "." in stem:
        stem = stem[: stem.rindex(".")]
    base = first_type if first_type else stem + "Kt"
    return f"{package}.{base}" if package else base


def _text(node: Any) -> str:
    return node.text.decode("utf-8", errors="replace") if node is not None else ""


def _line(node: Any) -> int:
    return node.start_point[0] + 1


def _decl_line(node: Any) -> int:
    """Line of the `fun` keyword; `modifiers` (annotations, `suspend`) and any
    interleaved comment lines sit above it and are not counted."""
    for c in node.children:
        if c.type not in ("modifiers", "block_comment", "line_comment"):
            return c.start_point[0] + 1
    return _line(node)


def _end_line(node: Any) -> int:
    return node.end_point[0] + 1


def _child_of_type(node: Any, type_name: str) -> Any | None:
    if node is None:
        return None
    for c in node.children:
        if c.type == type_name:
            return c
    return None


def _clean_docstring(text: str) -> str:
    """Extract first line of docstring from a KDoc block comment."""
    cleaned: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("/**"):
            line = line[3:].strip()
        elif line.startswith("/*"):
            line = line[2:].strip()
        if line.endswith("*/"):
            line = line[:-2].strip()
        if line.startswith("*"):
            line = line[1:].strip()
        if line and not line.startswith("@"):
            cleaned.append(line)
    return cleaned[0] if cleaned else ""


def _kdoc(node: Any) -> str:
    """First line of the KDoc comment directly preceding a declaration, if any."""
    prev = node.prev_sibling
    if prev is not None and prev.type == "block_comment" and _text(prev).startswith("/**"):
        return _clean_docstring(_text(prev))
    return ""


def _type_decl_name(node: Any) -> str:
    name_node = node.child_by_field_name("name")
    return _text(name_node) if name_node is not None else ""


def _companion_name(node: Any) -> str:
    named = _child_of_type(node, "identifier")
    return _text(named) if named is not None else "Companion"


def _bases(node: Any) -> list[str]:
    """Base names of a class/object/interface: each `delegation_specifier`'s
    `user_type` -- through `constructor_invocation` for `object T : IntIdTable("t")`
    forms -- with type arguments stripped (`JpaRepository<Order, Long>` -> `JpaRepository`)."""
    bases: list[str] = []
    for child in node.named_children:
        if child.type != "delegation_specifiers":
            continue
        for ds in child.named_children:
            if ds.type != "delegation_specifier":
                continue
            ut = _child_of_type(ds, "user_type")
            if ut is None:
                inv = _child_of_type(ds, "constructor_invocation")
                ut = _child_of_type(inv, "user_type") if inv is not None else None
            if ut is not None:
                bases.append(_base_name(_text(ut)))
    return bases


def _declared_type(node: Any) -> str | None:
    """Declared type of a `parameter`/`variable_declaration`/`class_parameter`
    child scan; a nullable type keeps Kotlin's `?` spelling."""
    ptype: str | None = None
    for c in node.children:
        if c.type == "user_type":
            ptype = _text(c)
        elif c.type == "nullable_type":
            inner = _child_of_type(c, "user_type")
            ptype = (_text(inner) or _text(c)) + "?"
    return ptype


def _scope_type(type_text: str | None) -> str | None:
    """Type as stored in the scope maps: type arguments stripped
    (`KafkaTemplate<String, Order>` -> `KafkaTemplate`), `?` kept off."""
    if not type_text:
        return type_text
    base = type_text.rstrip("?")
    lt = base.find("<")
    return base[:lt] if lt != -1 else base


def _constructor_type(expr: Any) -> str | None:
    """Type of a direct `TypeName(...)` initializer (PascalCase callee), else None."""
    if expr is None or expr.type != "call_expression":
        return None
    callee = expr.named_children[0] if expr.named_children else None
    if callee is not None and callee.type == "identifier":
        name = _text(callee)
        if name[:1].isupper():
            return name
    return None


def _property_decl(node: Any) -> tuple[str, str | None, bool, str | None]:
    """(name, declared type, is a val/var property, type inferred from `= TypeName(...)`)"""
    name = ""
    ptype: str | None = None
    is_property = False
    for c in node.children:
        if c.type in ("val", "var"):
            is_property = True
        elif c.type == "variable_declaration":
            pname_node = _child_of_type(c, "identifier")
            name = _text(pname_node)
            ptype = _declared_type(c)
    init_type: str | None = None
    named = node.named_children
    if named and named[-1].type not in ("variable_declaration", "modifiers"):
        init_type = _constructor_type(named[-1])
    return name, ptype, is_property, init_type


class _ClassScope:
    """Property scope of one class/object/companion in the file's scope chain."""

    def __init__(self, parent: "_ClassScope | None") -> None:
        self.parent = parent  # the containing class, for a companion object
        self.props: dict[str, str | None] = {}
        self.ctor_params: dict[str, str | None] = {}
        self.companion: "_ClassScope | None" = None
        self.methods: set[str] = set()  # declared member-method names (complete: built before members walk)


class _FileContext:
    """Per-file facts shared by the declaration and body walks."""

    def __init__(
        self,
        module_name: str,
        package: str,
        imports: dict[str, str],
        wildcards: list[str],
        top_level_fn_names: set[str],
        top_level_props: dict[str, str | None],
        file_types: dict[str, list[str]],
        file_type_methods: dict[str, set[str]],
        exposed_evidence: bool,
        rel: str,
    ) -> None:
        self.module_name = module_name
        self.package = package
        self.imports = imports
        # Simple name of each imported type, computed once per file (never
        # per call): `alias` -> last segment of the imported path. The shared
        # string keeps an import alias to a long type name from retaining a
        # fresh copy per call (R8).
        self.import_simples = {alias: path.rsplit(".", 1)[-1] for alias, path in imports.items()}
        self.wildcards = wildcards
        self.top_level_fn_names = top_level_fn_names
        self.top_level_props = top_level_props
        self.file_types = file_types
        self.exposed_evidence = exposed_evidence
        self.rel = rel
        self.emitted_lines: set[int] = set()  # annotation + method lines of emitted entries
        self.file_type_methods = file_type_methods
        # Type-derived classifier facts, memoized per file for type texts
        # above `_TYPE_FACTS_MEMO_MIN_LENGTH` characters (item 43): the
        # scope maps hold one string object per declaration and CPython
        # caches a string's hash, so a call's lookup is O(1) instead of
        # re-splitting a long type text on every call. Short types re-derive
        # cheaply, so only the long ones enter the cache and it stays small
        # (item 55); results are unchanged either way.
        self.type_facts: dict[str, _TypeFacts] = {}


class _TypeFacts(NamedTuple):
    """Everything the call classifier derives from a receiver's declared
    type, computed once per distinct type text per file (item 43)."""

    module: str  # `_type_module`'s module name
    tqualname: str  # `_type_module`'s type qualname; the classifier's simple key
    fqn: str  # `_type_fqn`
    decl_stripped: str  # the written type without a trailing `?`
    same_file_type: bool  # R5: declared in this file, not an import
    spring_data_base: bool  # resolves to a same-file Spring Data base


# Minimum type-text length for a `_TypeFacts` entry to enter the per-file
# memo (item 55): short types re-derive in microseconds, so memoizing them
# would only grow the cache; 64 characters is far above every real
# parameter type that repeats across many calls.
_TYPE_FACTS_MEMO_MIN_LENGTH = 64


def _type_facts_of(decl_type: str, ctx: _FileContext) -> _TypeFacts:
    """`_TypeFacts` for a receiver's declared type, memoized per file for
    type texts above `_TYPE_FACTS_MEMO_MIN_LENGTH` characters (item 43):
    the scope maps hold one string object per declaration and CPython caches
    a string's hash, so a call's lookup is O(1) instead of re-splitting a
    long type text on every call."""
    facts = ctx.type_facts.get(decl_type)
    if facts is None:
        module, tqualname = _type_module(
            decl_type, ctx.imports, ctx.package, ctx.file_types, ctx.import_simples
        )
        decl_stripped = decl_type.rstrip("?")
        shadow_first = decl_stripped.split(".")[0]
        bases = ctx.file_types.get(decl_stripped, ())
        facts = _TypeFacts(
            module=module,
            tqualname=tqualname,
            fqn=_type_fqn(decl_type, ctx.imports, ctx.package, ctx.file_types),
            decl_stripped=decl_stripped,
            same_file_type=shadow_first in ctx.file_types and shadow_first not in ctx.imports,
            spring_data_base=decl_stripped in ctx.file_types
            and any(_base_name(b) in SPRING_DATA_BASES for b in bases),
        )
        if len(decl_type) > _TYPE_FACTS_MEMO_MIN_LENGTH:
            ctx.type_facts[decl_type] = facts
    return facts


def _class_scope(node: Any, parent: _ClassScope | None) -> _ClassScope:
    """Scope of a class/object/companion: its properties, then its
    primary-constructor `val`/`var` parameters, then (for a class/object) the
    properties of a declared companion object -- built eagerly so a companion
    declared after a member still resolves. Nested companions are linked with
    an explicit loop, not recursion, so input depth cannot exhaust the
    Python stack; when a body declares several companions the last one wins,
    as the recursive walk did."""
    root = _ClassScope(parent)
    scope = root
    current: Any = node
    while True:
        body = _child_of_type(current, "class_body")
        companion_node: Any = None
        if body is not None:
            for c in body.named_children:
                if c.type == "property_declaration":
                    name, ptype, is_property, init_type = _property_decl(c)
                    if name and is_property:
                        scope.props[name] = (_scope_type(ptype) or init_type) if ptype else init_type
                elif c.type == "companion_object":
                    companion_node = c
                elif c.type == "function_declaration":
                    name_node = c.child_by_field_name("name")
                    if name_node is not None:
                        scope.methods.add(_text(name_node))
        primary = _child_of_type(current, "primary_constructor")
        params_node = _child_of_type(primary, "class_parameters") if primary is not None else None
        if params_node is not None:
            for c in params_node.named_children:
                if c.type != "class_parameter":
                    continue
                if not any(ch.type in ("val", "var") for ch in c.children):
                    continue
                pname_node = _child_of_type(c, "identifier")
                pname = _text(pname_node)
                if pname:
                    scope.ctor_params[pname] = _scope_type(_declared_type(c))
        if companion_node is None:
            return root
        scope.companion = _ClassScope(scope)
        scope = scope.companion
        current = companion_node


def _lookup(
    name: str,
    locals_map: dict[str, str | None],
    class_scope: _ClassScope | None,
    top_level_props: dict[str, str | None],
) -> Any:
    """Receiver type through the scope maps, innermost first (design 5.4)."""
    if name in locals_map:
        return locals_map[name]
    scope = class_scope
    while scope is not None:
        for table in (scope.props, scope.ctor_params):
            if name in table:
                return table[name]
        if scope.companion is not None and name in scope.companion.props:
            return scope.companion.props[name]
        scope = scope.parent
    if name in top_level_props:
        return top_level_props[name]
    return _UNRESOLVED


def _lookup_member(name: str, class_scope: _ClassScope | None) -> Any:
    """Property/constructor-parameter type through the class scope chain
    only: `this.X` names a member of `this`, and neither a local nor a
    top-level property can shadow it (Kotlin scoping)."""
    scope = class_scope
    while scope is not None:
        for table in (scope.props, scope.ctor_params):
            if name in table:
                return table[name]
        if scope.companion is not None and name in scope.companion.props:
            return scope.companion.props[name]
        scope = scope.parent
    return _UNRESOLVED


def _strip_comments_text(text: str) -> str:
    """`//` line comments and `/* */` block comments removed, replaced by a
    space, in one left-to-right scan: whichever marker comes first in the
    text wins, Kotlin block comments nest (depth tracked to the matching
    `*/`), and `//` or `/*` inside a string literal is literal text (item
    42) -- a quote opens a string and a backslash inside it escapes the next
    character. One scan keeps the cost linear in the text length (item 37;
    substituting the innermost pair once per nesting level was quadratic).
    A leftover `/*` fragment with no closing `*/` (e.g. text cut by the
    400-byte receiver cap) stays as written; an unterminated line comment
    strips the rest of the text."""
    out: list[str] = []
    i, n = 0, len(text)
    quote = ""  # the quote character that opened the current string
    while i < n:
        c = text[i]
        if quote:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == quote:
                quote = ""
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            out.append(" ")
            i = n if j == -1 else j
        elif text.startswith("/*", i):
            depth = 1
            j = i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth += 1
                    j += 2
                elif text.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth:  # no matching `*/`: the fragment stays as written
                out.append(text[i:])
                break
            out.append(" ")
            i = j
        else:
            if c == '"' or c == "'":
                # A string or char literal; the closing quote must match the
                # opening one, so a `'"'` char literal changes nothing
                # (item 49).
                quote = c
            out.append(c)
            i += 1
    return "".join(out)


def _strip_string_literals(text: str) -> str:
    """String-literal contents blanked, quotes kept, so a token scan sees
    code only (item 42): a quote opens a string and a backslash inside it
    escapes the next character; the closing quote must match the opening one.
    Unbalanced quotes (text cut mid-literal) blank the rest, like a cut
    literal."""
    out: list[str] = []
    i, n = 0, len(text)
    quote = ""  # the quote character that opened the current string
    while i < n:
        c = text[i]
        if quote:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == quote:
                quote = ""
                out.append(c)
            i += 1
        elif c == '"' or c == "'":
            quote = c
            out.append(c)
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _receiver_text(raw: str) -> str:
    """Navigation receiver as the resolver sees it: comments removed in one
    pass (they nest; string literals are left alone), whitespace collapsed
    and whitespace around `.` dropped, so a receiver split over lines or
    interrupted by a comment keeps its identifier path. The 400-byte cap is
    applied by the caller before this runs (R3). Fast paths with identical
    results (item 35): text with no `/` holds no comments to strip, and
    text with no whitespace makes the whitespace passes no-ops -- both
    skips keep the final `rstrip(".?")`."""
    text = raw
    if "/" in text:
        text = _strip_comments_text(text)
    if re.search(r"\s", text) is not None:
        text = re.sub(r"\s+", " ", text).strip()
        return re.sub(r"\s*\.\s*", ".", text).rstrip(".?")
    return text.rstrip(".?")


def _type_module(
    type_text: str,
    imports: dict[str, str],
    package: str,
    file_types: dict[str, list[str]] | None = None,
    simples: dict[str, str] | None = None,
) -> tuple[str, str]:
    """(module name, type qualname) of a type reference: imported types use the
    import's full path, everything else lives in the file's own package. An
    import alias maps back to the imported type's own last segment -- taken
    from `simples` (the per-file cache) when given, so a long imported name is
    never re-sliced per call -- and a dotted reference whose first segment is a
    lowercase package name (neither an import nor a type of this file) is
    already fully qualified -- never prefixed with the file's package."""
    tref = type_text.rstrip("?")
    first = tref.split(".")[0]
    if (
        "." in tref
        and first not in imports
        and not (file_types and first in file_types)
        and first[:1].islower()
    ):
        module, _, _ = tref.rpartition(".")
        return module, tref.rsplit(".", 1)[-1]
    if first in imports:
        if tref == first:
            simple = simples[first] if simples is not None else imports[first].rsplit(".", 1)[-1]
            return imports[first], simple
        return imports[first], tref
    base = f"{package}.{first}" if package else first
    return base, tref


def _type_fqn(
    type_text: str,
    imports: dict[str, str],
    package: str,
    file_types: dict[str, list[str]] | None = None,
) -> str:
    """Full type name of a reference: `com.stripe.model.Charge`, `pkg.Outer.Inner`.
    A dotted reference whose first segment is a lowercase package name
    (neither an import nor a type of this file) is already fully qualified;
    an import alias maps back to the imported type."""
    tref = type_text.rstrip("?")
    first = tref.split(".")[0]
    if (
        "." in tref
        and first not in imports
        and not (file_types and first in file_types)
        and first[:1].islower()
    ):
        return tref
    if first in imports:
        if tref == first:
            return imports[first]  # the alias alone: share the import's string
        return imports[first] + tref[len(first):]
    return f"{package}.{tref}" if package else tref


def _display_call(prefix: str, method: str) -> str:
    """`prefix.method` as an effect's display text, capped in the same style
    as `detail` (`[:119] + "…"` -- item 39): the would-be string is never
    built when the length check says it would be truncated, so a long
    receiver or enclosing-class name cannot be rebuilt per call. Every
    receiver or class-qualified effect's display text is built here; the one
    exception is a bare call in a top-level function (`display_call =
    method`): such a call must match a classifier table by method name to
    produce an effect at all, so its display text is far under the cap
    (item 53)."""
    room = _CALL_NAME_CAP - 1  # kept characters before the ellipsis
    if len(prefix) + len(method) + 1 <= _CALL_NAME_CAP:
        return f"{prefix}.{method}"
    if len(prefix) >= room:
        return prefix[:room] + "…"
    keep = room - len(prefix) - 1
    if keep < 1:
        # Make room so the truncated form always keeps some of the name
        # (item 55): `prefix.…` names nothing.
        keep = 1
        prefix = prefix[: room - 2]
    return f"{prefix}.{method[:keep]}…"


def _qualified_call_name(
    module: str, tqualname: str, method: str, receiver: str | None
) -> str:
    """`<module>.<type>.<method>` for a resolved receiver; a call whose full
    name would exceed `_CALL_NAME_CAP` is recorded as written instead -- the
    long string is never built (R8)."""
    if len(module) + len(tqualname) + len(method) + 2 > _CALL_NAME_CAP:
        return f"{receiver}.{method}" if receiver else method
    return f"{module}.{tqualname}.{method}"


def _base_name(base_text: str) -> str:
    """`CrudRepository<Owner, Long>` -> `CrudRepository` (generics stripped)."""
    return base_text.split("<", 1)[0].strip().rstrip("?")


def _first_string_arg(call_node: Any) -> str | None:
    """Unquoted text of the first `value_argument` when it is a string literal, else None.
    A call recovered from the comparison mis-parse has no `value_arguments`
    (the grammar parked them in a bare `parenthesized_expression` right of
    `>`): read it there when that child is a lone string literal. Only calls
    recovered that way are `binary_expression`s, so the fallback never fires
    for a real comparison."""
    args = _child_of_type(call_node, "value_arguments")
    if args is not None:
        for arg in args.named_children:
            if arg.type != "value_argument":
                continue
            lit = _child_of_type(arg, "string_literal")
            if lit is None:
                return None
            frags = [
                c for c in lit.named_children
                if c.type in ("string_fragment", "string_content", "escape_sequence")
            ]
            return "".join(_text(c) for c in frags) if frags else ""
        return None
    kids = call_node.children
    if len(kids) >= 3 and kids[2].type == "parenthesized_expression":
        inner = list(kids[2].named_children)
        if len(inner) == 1 and inner[0].type == "string_literal":
            return _string_value(inner[0])
    return None


def _scan_file_types(root: Any, file_types: dict[str, list[str]], file_type_methods: dict[str, set[str]]) -> None:
    """Every class/object/companion declared in the file, with its super types
    and its declared member-method names (collected up front so later bodies
    still see types declared after them). Explicit stack: valid files can nest
    deeper than Python's recursion limit, and the pipeline never catches
    analyzer exceptions. Children are pushed in reverse so the traversal order
    matches the old recursive preorder. Declarations nested deeper than
    `_MAX_NESTING_DEPTH` levels are not read: their qualified names would cost
    quadratic time and memory on deeply nested input (the walk reports the cap).
    Frames carry whether the parent was already an `annotated_expression`: a
    chain continuation must not re-run `_wrapped_class` (the head classified
    the whole chain; a re-walk per level costs quadratic time on long chains,
    item 38). Type-reference subtrees (`user_type`, `qualified_identifier`)
    are not descended into: they hold only identifier names, never a
    declaration, so a 200,000-character type reference must not cost the
    walk one frame per dot (item 43)."""
    stack: list[tuple[Any, str, int, bool]] = [
        (root, "", 0, False)
    ]  # (node, prefix, enclosing depth, parent was an annotation chain)
    while stack:
        node, prefix, depth, in_chain = stack.pop()
        for child in reversed(node.named_children):
            kind = child.type
            if kind in ("user_type", "qualified_identifier"):
                continue
            if kind in ("class_declaration", "object_declaration", "companion_object"):
                if depth >= _MAX_NESTING_DEPTH:
                    continue  # this child sits below the nesting cap
                if kind == "companion_object":
                    name = _companion_name(child)
                else:
                    name = _type_decl_name(child)
                if not name:
                    continue
                qualname = prefix + name
                bases = _bases(child)
                if qualname not in file_types or bases:
                    file_types[qualname] = bases
                methods = file_type_methods.setdefault(qualname, set())
                body = _child_of_type(child, "class_body")
                if body is not None:
                    for member in body.named_children:
                        if member.type == "function_declaration":
                            member_node = member.child_by_field_name("name")
                            if member_node is not None:
                                methods.add(_text(member_node))
                stack.append((child, qualname + ".", depth + 1, False))
            elif kind == "annotated_expression":
                # The grammar-quirk wrap: a class the parser swallowed into an
                # annotation expression is a type of this file like any other
                # (R5 shadowing, `_type_module` resolution), so it is indexed
                # here too. Nested types inside its lambda body keep their
                # qualified prefix; a body-less recovered class has none, and
                # its terminal's trailing children are the declarations that
                # follow it at the same level.
                wrapped = (
                    _wrapped_class(child)
                    if depth < _MAX_NESTING_DEPTH and not in_chain
                    else None  # a continuation, or the class sits below the cap
                )
                if wrapped is None:
                    stack.append((child, prefix, depth, True))
                else:
                    _, cname, body, terminal = wrapped
                    qualname = prefix + cname
                    if qualname not in file_types:
                        file_types[qualname] = []
                    methods = file_type_methods.setdefault(qualname, set())
                    if body is not None:
                        for member in body.named_children:
                            if member.type == "function_declaration":
                                member_node = member.child_by_field_name("name")
                                if member_node is not None:
                                    methods.add(_text(member_node))
                        stack.append((body, qualname + ".", depth + 1, False))
                    else:
                        stack.append((terminal, prefix, depth, False))
            elif kind not in ("function_declaration", "user_type", "qualified_identifier"):
                # Type-reference subtrees hold only identifier names -- no
                # declaration kinds, no `annotated_expression` -- so a long
                # declared type must not cost one frame per dot (item 43).
                stack.append((child, prefix, depth, False))


def _params_of(fn_node: Any, imports: dict[str, str] | None = None) -> list[Param]:
    """One annotation-aware `Param` list per formal parameter, shared by the
    `Function` record and its entry points (java parity): the name comes from
    the spring annotation's `name`/`value`/first positional argument else the
    identifier, the location from `_PARAM_LOCATIONS`, and `required` is False
    on `required = false` or a nullable type. The annotations live on the
    `parameter_modifiers` sibling of each `parameter`; written names resolve
    through the file's imports, so an aliased `@RequestParam` keeps its
    location."""
    fvp = _child_of_type(fn_node, "function_value_parameters")
    if fvp is None:
        return []
    params: list[Param] = []
    pending: list[tuple[str, list[tuple[str | None, str]], int]] = []
    for c in fvp.named_children:
        if c.type == "parameter_modifiers":
            pending = [_annotation(a) for a in c.named_children if a.type == "annotation"]
        elif c.type == "parameter":
            pname = _text(_child_of_type(c, "identifier"))
            ptype = _declared_type(c)
            location: str | None = None
            ann_name: str | None = None
            forced_optional = False
            for written, ann_args, _ in pending:
                short = _annotation_identity(written, imports)
                if short not in PARAM_LOCATIONS:
                    continue
                location = PARAM_LOCATIONS[short]
                named = {k: v for k, v in ann_args if k}
                positional = [v for k, v in ann_args if k is None]
                ann_name = named.get("name") or named.get("value") or (positional[0] if positional else None)
                if named.get("required") == "false":
                    forced_optional = True
                break
            final_name = ann_name if ann_name else pname
            required = not ((ptype or "").endswith("?") or forced_optional)
            if final_name:
                params.append(Param(name=final_name, type=ptype, required=required, location=location))
            pending = []
    return params


def _annotations_of(node: Any) -> list[tuple[Any, str | None]] | None:
    """`(annotation node, argument payload or None)` pairs of an
    `annotated_expression`, in source order (the grammar nests them); None when
    the expression contains anything else -- such an orphaned group must not be
    adopted as a declaration's modifiers. The quirk form parks the arguments in
    a bare parenthesized expression after the annotation."""
    found: list[tuple[Any, str | None]] = []
    stack = [node]
    while stack:
        current = stack.pop()
        for child in current.named_children:
            if child.type == "annotation":
                found.append((child, None))
            elif child.type == "annotated_expression":
                stack.append(child)
            elif child.type == "parenthesized_expression":
                # The preceding annotation's arguments sit in this bare
                # expression: keep their text as its payload.
                inner = list(child.named_children)
                payload: str | None = child.text.decode("utf-8", errors="replace")
                if len(inner) == 1 and inner[0].type == "string_literal":
                    payload = _string_value(inner[0])
                if found:
                    found[-1] = (found[-1][0], payload)
            else:
                return None
    return found


def _wrapped_class(node: Any) -> tuple[list[Any], str, Any, Any] | None:
    """`(annotation nodes, class name, body, terminal)` when `node` is the
    grammar quirk that swallows a type declaration into an annotation
    expression. Three spellings. A multi-annotation group can wrap the whole
    declaration in an `infix_expression` inside the innermost
    `annotated_expression` with the body parsed as a `lambda_literal` --
    `class Ctl { … }` and `interface Ctl { … }` land there directly
    (`class`|`interface`, the name, the lambda) -- and the same shape with a
    leading modifier token (`internal class Ctl …`, `enum class Ctl …`,
    `data object Ctl …`), where the modifier, the keyword and a
    `call_expression` take their place, the name becomes that call's callee
    and the body its `annotated_lambda` argument around the `lambda_literal`.
    Or the declaration has no body and no primary constructor at all (those
    parse as a normal `class_declaration`): the terminal is an
    `infix_expression`(`class`|`interface`, the name, …) and the grammar
    nests the rest of the file inside it -- `body` is None and `terminal` is
    that infix expression, whose children after the name are the following
    declarations. Matches only those exact shapes; None for anything else."""
    anns: list[Any] = []
    current = node
    while current.type == "annotated_expression":
        kids = current.named_children
        if not kids or kids[0].type != "annotation":
            return None
        anns.append(kids[0])
        if len(kids) < 2:
            return None
        last = kids[-1]
        if last.type == "annotated_expression":
            current = last
            continue
        if last.type == "infix_expression":
            parts = last.named_children
            if (
                len(parts) >= 2
                and parts[0].type == "identifier"
                and parts[1].type == "identifier"
            ):
                keyword = _text(parts[0])
                if (
                    keyword in ("class", "interface")
                    and len(parts) == 3
                    and parts[2].type == "lambda_literal"
                ):
                    return anns, _text(parts[1]), parts[2], None
                if (
                    keyword in _CLASS_MODIFIERS
                    and _text(parts[1]) in ("class", "interface", "object")
                    and len(parts) >= 3
                    and parts[2].type == "call_expression"
                ):
                    call_parts = parts[2].named_children
                    lam = _child_of_type(parts[2], "annotated_lambda")
                    if (
                        len(call_parts) >= 2
                        and call_parts[0].type == "identifier"
                        and lam is not None
                    ):
                        body = _child_of_type(lam, "lambda_literal")
                        if body is not None:
                            return anns, _text(call_parts[0]), body, None
                if keyword in ("class", "interface") and not (
                    len(parts) >= 3 and parts[2].type == "call_expression"
                ):
                    # Body-less (`class Ctl` with nothing after it): no
                    # lambda and no garbage that parses as a call -- the
                    # `class Name garbage { … }` mis-parse keeps its
                    # parse-error note (the safety net). The rest of the
                    # file nests inside the same infix expression.
                    return anns, _text(parts[1]), None, last
        return None
    return None


def _unrecovered_decl_line(node: Any) -> int | None:
    """Line of a declaration the grammar swallowed into an annotation
    expression but `_wrapped_class` could not recover: the chain's terminal
    is an `infix_expression` whose first child is the bare keyword `class`,
    `interface`, `object` or `fun` -- or, for a modifier-led spelling
    (`internal class C unknown { … }`, item 41), an inner infix expression
    holding the modifier, the keyword and the name. Such a declaration must
    never vanish silently -- the parse-error note names this line (item
    27)."""
    current = node
    while current.type == "annotated_expression":
        kids = [k for k in current.named_children if k.type != "annotation"]
        if not kids:
            return None
        current = kids[-1]
    if current.type != "infix_expression":
        return None
    parts = current.children
    if not parts or parts[0].type != "identifier":
        if parts and parts[0].type == "infix_expression":
            # Modifier-led terminal: `internal class C` groups into an inner
            # infix expression beside the mis-parsed tail. The grammar folds
            # the modifiers, the keyword and the name into infix expressions
            # along the left spine -- one modifier groups flat
            # (`internal class`), three nest (`((a b c) class Name)`).
            # Reading the spine's identifiers in source order, any number of
            # modifiers followed by the `class`/`interface`/`object` keyword
            # reports the line; anything else is not a swallowed declaration
            # (item 51: two modifiers used to slip past).
            levels: list[list[str]] = []
            spine = parts[0]
            while spine.type == "infix_expression":
                kids = spine.children
                if not kids or kids[0].type not in ("identifier", "infix_expression"):
                    return None
                if any(k.type != "identifier" for k in kids[1:]):
                    return None
                levels.append([_text(k) for k in kids if k.type == "identifier"])
                spine = kids[0]
            words = [w for level in reversed(levels) for w in level]
            for i, word in enumerate(words):
                if word in ("class", "interface", "object"):
                    return (
                        _line(current)
                        if all(w in _CLASS_MODIFIERS for w in words[:i])
                        else None
                    )
                if word not in _CLASS_MODIFIERS:
                    return None
        return None
    if _text(parts[0]) in ("class", "interface", "object", "fun"):
        return _line(current)
    return None


def _class_scope_from_body(body: Any, parent: _ClassScope | None) -> _ClassScope:
    """Scope of a class the grammar wrapped in an expression: the properties
    and member-method names of its lambda-literal body (a primary constructor
    cannot survive that shape)."""
    scope = _ClassScope(parent)
    for c in body.named_children:
        if c.type == "property_declaration":
            name, ptype, is_property, init_type = _property_decl(c)
            if name and is_property:
                scope.props[name] = (_scope_type(ptype) or init_type) if ptype else init_type
        elif c.type == "function_declaration":
            name_node = c.child_by_field_name("name")
            if name_node is not None:
                scope.methods.add(_text(name_node))
    return scope


def _extension_receiver(fn_node: Any) -> str | None:
    """Declared type of an extension function's receiver -- the `user_type`
    sitting between `fun` and the name (`fun Route.go()` -> `Route`)."""
    receiver = None
    for c in fn_node.named_children:
        if c.type == "function_value_parameters":
            break
        if c.type == "user_type":
            receiver = _text(c)
            break
    return receiver


def _function_from(
    node: Any,
    prefix: str,
    owner_methods: list[str],
    imports: dict[str, str] | None = None,
) -> tuple[Function | None, dict[str, str | None]]:
    """The Function record plus the parameter scope map (name -> declared type).

    `params` are the annotation-aware objects entry points reuse (java parity);
    the scope map keeps the raw identifier names code refers to."""
    name_node = node.child_by_field_name("name")
    fname = _text(name_node) if name_node is not None else ""
    if not fname:
        return None, {}
    qualname = _member_qualname(prefix, fname)

    is_async = False
    modifiers = _child_of_type(node, "modifiers")
    if modifiers is not None:
        for mod in modifiers.named_children:
            if mod.type == "function_modifier" and "suspend" in _text(mod):
                is_async = True

    param_types: dict[str, str | None] = {}
    fvp = _child_of_type(node, "function_value_parameters")
    if fvp is not None:
        for c in fvp.named_children:
            if c.type != "parameter":
                continue
            pname_node = _child_of_type(c, "identifier")
            pname = _text(pname_node)
            if pname:
                param_types[pname] = _scope_type(_declared_type(c))

    owner_methods.append(qualname)
    return (
        Function(
            qualname=qualname,
            line=_decl_line(node),
            end_line=_end_line(node),
            params=_params_of(node, imports),
            docstring=_kdoc(node),
            is_async=is_async,
        ),
        param_types,
    )


def _string_value(node: Any) -> str:
    """Unquoted text of a string literal, else the node's text."""
    if node is not None and node.type == "string_literal":
        parts = [
            c for c in node.named_children
            if c.type in ("string_content", "string_fragment", "escape_sequence")
        ]
        return "".join(_text(c) for c in parts)
    return _text(node)


def _annotation_value(node: Any) -> str:
    """Unquoted text for a bare string-literal argument, raw text otherwise."""
    if node.type == "string_literal":
        return _string_value(node)
    named = node.named_children
    if node.type == "value_argument" and len(named) == 1 and named[0].type == "string_literal":
        return _string_value(named[0])
    return _text(node)


def _annotation(node: Any, payload: str | None = None) -> tuple[str, list[tuple[str | None, str]], int]:
    """(written name, [(arg name or None, text)], line) of an `annotation` node.

    `written` is the annotation's `user_type` as spelled, possibly dotted
    (`Get`, `org.springframework…GetMapping`); callers resolve identities
    through `_annotation_identity` and take the last segment for short-name
    tables. A use-site target (`@field:`) is not part of it. String-literal
    values are unquoted. `payload` carries the argument text of the
    grammar-quirk form, whose arguments sit in a bare parenthesized
    expression beside the annotation instead of inside it."""
    inv = _child_of_type(node, "constructor_invocation")
    ut = _child_of_type(inv, "user_type") if inv is not None else _child_of_type(node, "user_type")
    written = _text(ut)
    args: list[tuple[str | None, str]] = []
    if inv is not None:
        va = _child_of_type(inv, "value_arguments")
        if va is not None:
            for arg in va.named_children:
                if arg.type != "value_argument":
                    continue
                named = arg.named_children
                if named and any(c.type == "=" for c in arg.children):
                    label, value_node = _text(named[0]), named[-1]
                else:
                    label, value_node = None, arg
                args.append((label, _annotation_value(value_node)))
    elif payload is not None:
        args.append((None, payload))
    return written, args, _line(node)


def _route_path(ann_args: list[tuple[str | None, str]]) -> str:
    """Route of a mapping annotation: `path`, `value`, first positional;
    first alternative only."""
    named = {k: v for k, v in ann_args if k}
    positional = [v for k, v in ann_args if k is None]
    raw = named.get("path") or named.get("value") or (positional[0] if positional else "")
    raw = raw.strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1].split(",")[0].strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        raw = raw[1:-1]
    return raw


def _class_route_and_security(
    node: Any,
    frameworks: set[str],
    class_prefix: str,
    class_middleware: list[str],
    adopted: list[Any] | None = None,
    imports: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Class-level `@RequestMapping` prefix and security middleware. `adopted`
    carries orphaned annotation nodes the grammar stripped from `modifiers`.
    Annotation names are resolved through `imports` like the entry walk's."""
    prefix = class_prefix
    middleware = list(class_middleware)
    anns: list[tuple[str, list[tuple[str | None, str]], int]] = []
    mods = _child_of_type(node, "modifiers")
    if mods is not None:
        anns.extend(_annotation(a) for a in mods.named_children if a.type == "annotation")
    anns.extend(_annotation(a, payload) for a, payload in (adopted or []))
    for short, ann_args, _ in (
        (_annotation_identity(w, imports), args, line) for w, args, line in anns
    ):
        if short in ("RestController", "Controller"):
            frameworks.add("spring")
        elif short == "RequestMapping":
            frameworks.add("spring")
            prefix = join_route(class_prefix, _route_path(ann_args))
        elif short in _SPRING_AUTH_ANNOTATIONS:
            mw = f"spring_security.{short}"
            if mw not in middleware:
                middleware.append(mw)
    return prefix, middleware


def _class_from(node: Any, prefix: str) -> Class | None:
    if node.type == "companion_object":
        cname = _companion_name(node)
    else:
        cname = _type_decl_name(node)
    if not cname:
        return None
    return Class(
        name=prefix + cname,
        line=_line(node),
        bases=_bases(node),
        docstring=_kdoc(node),
    )


def _merge_overloads(functions: list[Function]) -> list[Function]:
    """One record per qualname: line of the first overload, end line of the last,
    parameters of the first, union of calls/call sites/effects (design 5.3, D7).
    Call dedup tracks a set per qualname so a function with many overloads
    merges in time linear in the number of calls."""
    merged: dict[str, Function] = {}
    seen_calls: dict[str, set[str]] = {}
    for fn in functions:
        first = merged.get(fn.qualname)
        if first is None:
            merged[fn.qualname] = fn
            seen_calls[fn.qualname] = set(fn.calls)
            continue
        first.end_line = max(first.end_line, fn.end_line)
        calls = seen_calls[fn.qualname]
        for call in fn.calls:
            if call not in calls:
                calls.add(call)
                first.calls.append(call)
        for site, line in fn.call_sites.items():
            first.call_sites.setdefault(site, line)
        first.side_effects.extend(fn.side_effects)
    return sorted(merged.values(), key=lambda f: (f.line, f.qualname))


def _generic_call_callee(node: Any) -> Any | None:
    """Callee of the comparison-shaped mis-parse of a call with explicit type
    arguments: `callee<Type>(args)` never becomes a `call_expression` (grammar
    limitation), it parses as nested `binary_expression`s -- `<callee> < Type >
    ( args )`. Return the callee node (a bare identifier or a navigation
    expression) when `node` is exactly that shape, else None. The right operand
    of `>` must be a `parenthesized_expression`: a real comparison
    (`item.remove < x > y`) has a plain operand there and is not a call."""
    kids = node.children
    if len(kids) < 3 or kids[1].type != ">" or kids[0].type != "binary_expression":
        return None
    if kids[2].type != "parenthesized_expression":
        return None
    left = kids[0].children
    if len(left) < 3 or left[1].type != "<":
        return None
    callee = left[0]
    if callee.type not in ("identifier", "navigation_expression"):
        return None
    return callee


class KotlinAnalyzer:
    """Offline analyzer for Kotlin sources (`.kt` and `.kts`); parse, never execute."""

    languages = LANGUAGES

    def __init__(self) -> None:
        if not available():
            raise RuntimeError("tree-sitter-kotlin is not installed")
        self._parser = _PARSER
        self._source_bytes = b""  # the bytes behind the current tree; set per analyze()

    def analyze(self, source: SourceFile, text: str) -> FileResult:
        rel = source.rel
        module = Module(
            path=rel,
            language="kotlin",
            name="",
            lines=len(text.splitlines()),
        )
        result = FileResult(module=module)

        if text.startswith("\ufeff"):
            text = text[1:]  # a BOM is not code; dropping it keeps line numbers
        try:
            source_bytes = text.encode("utf-8")
            has_surrogates = False
        except UnicodeEncodeError:
            # Lone surrogates cannot encode; replace them so parsing proceeds.
            source_bytes = text.encode("utf-8", errors="replace")
            has_surrogates = True
        self._source_bytes = source_bytes
        tree = self._parser.parse(source_bytes)
        root = tree.root_node
        had_error = root.has_error
        if had_error and ("\ufffd" in text or has_surrogates):
            # The text reached the parser with replacement characters (or held
            # surrogates that became them): re-parse once with them replaced so
            # the text around them still parses. The file still reports its
            # parse error.
            repaired_text = re.sub("[\ufffd\ud800-\udfff]", "_", text)
            repaired_bytes = repaired_text.encode("utf-8", errors="replace")
            repaired = self._parser.parse(repaired_bytes)
            if not repaired.root_node.has_error:
                tree = repaired
                root = repaired.root_node
                self._source_bytes = repaired_bytes
        if had_error or has_surrogates:
            module.parse_error = PARSE_ERROR

        # Pass 1: package, imports, module name, top-level functions and properties.
        package_name = ""
        wildcard_imports: list[str] = []
        first_type: str | None = None
        top_level_fn_names: set[str] = set()
        top_level_props: dict[str, str | None] = {}
        for child in root.named_children:
            if child.type == "package_header":
                path_node = next(iter(child.named_children), None)
                if path_node is not None:
                    package_name = _text(path_node)
            elif child.type == "import":
                named = child.named_children
                if not named:
                    continue
                path = _text(named[0])
                if any(c.type == "*" for c in child.children):
                    wildcard_imports.append(path)
                elif len(named) > 1:
                    module.imports[_text(named[1])] = path
                else:
                    module.imports[path.rsplit(".", 1)[-1]] = path
            elif child.type == "function_declaration":
                name_node = child.child_by_field_name("name")
                if name_node is not None:
                    top_level_fn_names.add(_text(name_node))
            elif child.type == "property_declaration":
                name, ptype, is_property, init_type = _property_decl(child)
                if name and is_property:
                    top_level_props[name] = (_scope_type(ptype) or init_type) if ptype else init_type
            elif child.type in ("class_declaration", "object_declaration") and first_type is None:
                first_type = _type_decl_name(child) or None
            elif child.type == "annotated_expression" and first_type is None:
                # A class the grammar wrapped in an annotation expression can
                # be the file's first type; it names the module like any other
                # (design 5.3).
                wrapped = _wrapped_class(child)
                if wrapped is not None:
                    first_type = wrapped[1] or None

        module.name = module_name(package_name, first_type, rel)
        file_types: dict[str, list[str]] = {}
        file_type_methods: dict[str, set[str]] = {}
        _scan_file_types(root, file_types, file_type_methods)
        exposed_evidence = any(
            path.startswith(EXPOSED_IMPORT_PREFIX)
            for path in (*module.imports.values(), *wildcard_imports)
        ) or any(_base_name(b).endswith("Table") for bases in file_types.values() for b in bases)
        ctx = _FileContext(
            module.name,
            package_name,
            module.imports,
            wildcard_imports,
            top_level_fn_names,
            top_level_props,
            file_types,
            file_type_methods,
            exposed_evidence,
            rel,
        )

        # Pass 2: declarations and bodies, walking through ERROR nodes.
        classes: list[Class] = []
        functions: list[Function] = []
        entry_points: list[EntryPoint] = []
        frameworks: set[str] = set()
        lost_wrapped: list[int] = []
        cap_line = self._walk_declarations(
            root, "", classes, functions, [], None, ctx, entry_points, frameworks,
            lost_wrapped=lost_wrapped,
        )
        module.classes = sorted(classes, key=lambda c: (c.line, c.name))
        module.functions = _merge_overloads(functions)
        result.entry_points = sorted(entry_points, key=lambda e: e.line)
        result.frameworks = frameworks
        if had_error:
            module.parse_error += self._guard_suffix(text, module.functions, ctx.emitted_lines, ctx.imports)
        if cap_line is not None:
            note = (
                f"declarations nested deeper than {_MAX_NESTING_DEPTH} levels"
                f" were not read (line {cap_line})"
            )
            module.parse_error = f"{module.parse_error}; {note}" if module.parse_error else note
        if lost_wrapped:
            # A declaration-level annotation expression the parser swallowed
            # and that could not be recovered (item 27): never silent.
            shown = ", ".join(str(line) for line in lost_wrapped[:5])
            if len(lost_wrapped) > 5:
                shown += ", …"
            n = len(lost_wrapped)
            plural = "s" if n != 1 else ""
            note = f"{n} declaration{plural} not parsed (line{plural} {shown})"
            module.parse_error = f"{module.parse_error}; {note}" if module.parse_error else note
        return result

    def _guard_suffix(
        self, text: str, functions: list[Function], emitted_lines: set[int], imports: dict[str, str]
    ) -> str:
        """Name what the parse error cost us: entry markers with no emitted
        entry, then `fun` declarations outside every known function span."""
        stripped = strip_noncode(text)
        suffix = ""
        lost = lost_entry_lines(entry_marker_lines(stripped, imports), emitted_lines)
        if lost:
            shown = ", ".join(str(line) for line in lost[:5])
            if len(lost) > 5:
                shown += ", …"
            n = len(lost)
            plural = "s" if n != 1 else ""
            suffix += f"; {n} entry point{plural} not parsed (line{plural} {shown})"
        spans = sorted((f.line, f.end_line) for f in functions)
        # One linear pass: matches arrive in position (== line) order, the
        # newline scan advances a single cursor, and the span cursor only ever
        # moves forward, so a 1 MB file costs O(N) instead of O(N * matches).
        starts = [m.start() for m in _FUN_DECL_RE.finditer(stripped)]
        match_lines: list[int] = []
        pos = 0
        line_no = 1
        for start in starts:
            while pos < start:
                nl = stripped.find("\n", pos, start)
                if nl == -1:
                    pos = start
                    break
                line_no += 1
                pos = nl + 1
            match_lines.append(line_no)
        # The `fun` line each lost marker belongs to is that marker's own
        # declaration, not an extra lost declaration (m6).
        excluded: set[int] = set()
        mi = 0
        for marker in lost:
            while mi < len(match_lines) and match_lines[mi] < marker:
                mi += 1
            if mi < len(match_lines):
                excluded.add(match_lines[mi])
                mi += 1
        span_idx = 0
        unparsed = 0
        for line_no in match_lines:
            if line_no in excluded:
                continue
            while span_idx < len(spans) and spans[span_idx][1] < line_no:
                span_idx += 1
            if not (span_idx < len(spans) and spans[span_idx][0] <= line_no):
                unparsed += 1
        if unparsed:
            suffix += f"; about {unparsed} other declaration{'s' if unparsed != 1 else ''} not parsed"
        return suffix

    def _walk_declarations(
        self,
        node: Any,
        prefix: str,
        classes: list[Class],
        functions: list[Function],
        owner_methods: list[str],
        class_scope: _ClassScope | None,
        ctx: _FileContext,
        entry_points: list[EntryPoint],
        frameworks: set[str],
        class_prefix: str = "",
        class_middleware: list[str] | None = None,
        lost_wrapped: list[int] | None = None,
    ) -> int | None:
        """Declarations and bodies in source order via an explicit stack: valid
        files can nest deeper than Python's recursion limit, and the pipeline
        never catches analyzer exceptions. Each frame's work runs when the frame
        is popped; children are pushed in reverse so the pop order (and every
        emission order, including `classes`, which the golden files pin) matches
        the old recursive preorder. Function bodies are never descended into
        from here -- `_collect_calls` owns them. Declarations nested deeper than
        `_MAX_NESTING_DEPTH` levels are not read: their qualified names would
        cost quadratic time and memory. Returns the line of the first skipped
        declaration (pop order is source order), or None when nothing was
        skipped."""
        if class_middleware is None:
            class_middleware = []
        if lost_wrapped is None:
            lost_wrapped = []
        cap_line: int | None = None
        stack: list[tuple[Any, str, list[str], _ClassScope | None, str, list[str], list[Any], int]] = [
            (node, prefix, owner_methods, class_scope, class_prefix, class_middleware, [], 0)
        ]
        while stack:
            node, prefix, owner_methods, class_scope, class_prefix, class_middleware, adopted, depth = stack.pop()
            kind = node.type
            if _is_declaration_kind(kind) and depth > _MAX_NESTING_DEPTH:
                # Below the nesting cap: not read (pop order is source order,
                # so this is the line where the cap was first hit).
                if cap_line is None:
                    cap_line = _line(node)
                continue
            if kind in ("class_declaration", "object_declaration", "companion_object"):
                cls = _class_from(node, prefix)
                if cls is None:
                    continue
                classes.append(cls)
                class_prefix, class_middleware = _class_route_and_security(
                    node, frameworks, class_prefix, class_middleware, adopted, ctx.imports
                )
                if kind == "companion_object":
                    if class_scope is not None and class_scope.companion is not None:
                        scope = class_scope.companion  # built eagerly by _class_scope
                    else:
                        scope = _class_scope(node, class_scope)
                        if class_scope is not None:
                            class_scope.companion = scope
                    class_scope = scope
                else:
                    class_scope = _class_scope(node, None)
                owner_methods = cls.methods
                prefix = cls.name + "."
            elif kind == "function_declaration":
                fn, param_types = _function_from(node, prefix, owner_methods, ctx.imports)
                if fn is not None:
                    functions.append(fn)
                    calls: list[str] = []
                    call_sites: dict[str, int] = {}
                    side_effects: list[SideEffect] = []
                    body = _child_of_type(node, "function_body")
                    if body is not None:
                        self._collect_calls(
                            body, dict(param_types), class_scope, prefix[:-1] or "",
                            _scope_type(_extension_receiver(node)),
                            class_scope.methods if class_scope is not None else set(),
                            calls, call_sites, side_effects, ctx
                        )
                    fn.calls = sorted(set(calls))
                    fn.call_sites = call_sites
                    fn.side_effects = side_effects
                    self._entries_for_function(
                        node, fn, class_prefix, class_middleware, entry_points, frameworks, ctx, adopted
                    )
                    continue  # bodies are not declaration scope; never descend
            elif kind == "anonymous_initializer" and class_scope is not None:
                # An `init { }` block counts as a body (design 5.3); it has no
                # declared name, so it gets the JVM constructor qualname.
                calls: list[str] = []
                call_sites: dict[str, int] = {}
                side_effects: list[SideEffect] = []
                self._collect_calls(
                    node, {}, class_scope, prefix[:-1] or "", None, set(),
                    calls, call_sites, side_effects, ctx
                )
                functions.append(
                    Function(
                        qualname=_member_qualname(prefix, "<init>"),
                        line=_line(node),
                        end_line=_end_line(node),
                        calls=calls,
                        call_sites=call_sites,
                        side_effects=side_effects,
                    )
                )
                continue  # never descend
            # Pair orphaned annotation groups (grammar quirk: a type or function
            # with 2+ annotations after a comment loses its `modifiers` node)
            # with the declaration sibling that follows them, when that
            # declaration has no `modifiers` of its own (never double-apply).
            children = list(node.named_children)
            adopted_map: dict[int, list[Any]] = {}
            handled: set[int] = set()
            pending: list[Any] = []
            for child in children:
                child_kind = child.type
                if child_kind == "annotated_expression":
                    # A nested frame of the same kind is deeper inside the
                    # same annotation chain: report the unrecovered line once,
                    # from the frame that holds the chain head.
                    wrapped = (
                        _wrapped_class(child)
                        if depth < _MAX_NESTING_DEPTH and kind != "annotated_expression"
                        else None  # the wrapped class would sit below the cap
                    )
                    if wrapped is not None:
                        # The grammar wrapped the declaration itself (a
                        # multi-annotation class group swallowed into an
                        # expression). Treat it as the class declaration it
                        # is: the annotations are its modifiers, the lambda
                        # literal is its class body. The frame values stay
                        # untouched so later siblings do not inherit this
                        # class's route prefix. Body-less: the class has no
                        # body frame; its terminal's trailing children are
                        # the declarations that follow, so the terminal goes
                        # back on the stack to be walked like this frame's
                        # siblings (the next wrapped chain nests inside it
                        # and is recovered the same way).
                        ann_nodes, cname, body, terminal = wrapped
                        cls = Class(name=prefix + cname, line=_line(child), bases=[], docstring=_kdoc(child))
                        classes.append(cls)
                        local_prefix, local_middleware = _class_route_and_security(
                            child, frameworks, class_prefix, class_middleware,
                            [(a, None) for a in (*[a for a, _ in pending], *ann_nodes)],
                            ctx.imports,
                        )
                        if body is not None:
                            stack.append(
                                (
                                    body, cls.name + ".", cls.methods,
                                    _class_scope_from_body(body, None),
                                    local_prefix, local_middleware, [], depth + 1,
                                )
                            )
                        else:
                            stack.append(
                                (
                                    terminal, prefix, owner_methods, class_scope,
                                    class_prefix, class_middleware, [], depth,
                                )
                            )
                        pending = []
                        handled.add(id(child))
                        continue
                    lost_line = (
                        _unrecovered_decl_line(child)
                        if depth < _MAX_NESTING_DEPTH and kind != "annotated_expression"
                        else None
                    )
                    if lost_line is not None:
                        # A swallowed declaration that matches no recovered
                        # shape: report its line instead of dropping it.
                        lost_wrapped.append(lost_line)
                    # The group is computed once, at the chain head: a chain
                    # continuation frame would re-walk every annotation below
                    # it, which costs quadratic time on long chains (item 38).
                    # Nothing inside a chain frame consumes `pending`, so the
                    # continuation frames need no group of their own.
                    group = (
                        _annotations_of(child)
                        if kind != "annotated_expression"
                        else None
                    )
                    if group is not None:
                        pending.extend(group)
                    else:
                        pending = []
                    continue
                if child_kind in ("block_comment", "line_comment"):
                    continue
                if child_kind == "ERROR":
                    # Parser debris on a broken file, not an unrelated
                    # declaration (item 52): it must not clear a pending
                    # group whose class follows it.
                    continue
                if child_kind in ("class_declaration", "object_declaration", "companion_object", "function_declaration"):
                    if pending:
                        # Never double-apply: a declaration that carries
                        # annotations of its own keeps them. But a
                        # `modifiers` node holding only bare class keywords
                        # (`data`, `internal`, … -- no annotations) must
                        # still adopt the orphaned group: the quirk stripped
                        # the annotations from beside those keywords (item
                        # 34), and refusing adoption there loses the
                        # declaration's class-level route prefix.
                        mods = _child_of_type(child, "modifiers")
                        if mods is None or not any(
                            m.type == "annotation" for m in mods.named_children
                        ):
                            adopted_map[id(child)] = pending
                        pending = []
                else:
                    # Any other sibling breaks the group's adjacency (item
                    # 40): a group is adopted only by the declaration that
                    # follows it directly (comments may sit between). A
                    # property or statement between the group and the next
                    # declaration means the group belongs to nothing and
                    # must not leak onto that declaration.
                    pending = []
            for child in reversed(children):
                if id(child) in handled:
                    continue
                if child.type in ("user_type", "qualified_identifier"):
                    # A type reference holds only identifier names -- never a
                    # declaration -- so a 200,000-character declared type must
                    # not cost one frame per dot (item 43). The child loop
                    # above still sees it, so a group's adjacency is cleared
                    # by it exactly as before.
                    continue
                child_depth = depth + 1 if _is_declaration_kind(child.type) else depth
                stack.append(
                    (
                        child, prefix, owner_methods, class_scope, class_prefix,
                        class_middleware, adopted_map.get(id(child), []), child_depth,
                    )
                )
        return cap_line

    def _collect_calls(
        self,
        node: Any,
        locals_map: dict[str, str | None],
        class_scope: _ClassScope | None,
        enclosing: str,
        fn_receiver: str | None,
        declared_methods: set[str],
        calls: list[str],
        call_sites: dict[str, int],
        side_effects: list[SideEffect],
        ctx: _FileContext,
    ) -> None:
        """Body walk in source order via an explicit stack: expression nesting
        (e.g. `a.b() * 600`) can exceed Python's recursion limit. Each frame's
        work runs when the frame is popped; children are pushed in reverse so
        registration and recording keep the source order the scope maps rely on."""
        stack: list[tuple[Any, str]] = [(node, "")]
        while stack:
            current, parent_type = stack.pop()
            kind = current.type
            if kind == "call_expression":
                self._record_call(
                    current, locals_map, class_scope, enclosing, fn_receiver, declared_methods,
                    calls, call_sites, side_effects, ctx
                )
            elif kind == "binary_expression":
                # A call with explicit type arguments never becomes a
                # call_expression (grammar limitation): recover the
                # comparison-shaped mis-parse so the call is recorded and
                # classified like any other, for a bare callee (explicit
                # import, else recorded as written) and for a
                # receiver-qualified one alike.
                callee = _generic_call_callee(current)
                if callee is not None:
                    self._record_call(
                        current, locals_map, class_scope, enclosing, fn_receiver, declared_methods,
                        calls, call_sites, side_effects, ctx, callee
                    )
            elif kind == "property_declaration":
                name, ptype, is_property, init_type = _property_decl(current)
                if name and is_property:
                    locals_map[name] = (_scope_type(ptype) or init_type) if ptype else init_type
            elif kind == "variable_declaration" and parent_type != "property_declaration":
                # A for-loop / when-subject variable (properties handled above).
                pname_node = _child_of_type(current, "identifier")
                name = _text(pname_node)
                if name:
                    locals_map[name] = _scope_type(_declared_type(current))
            for child in reversed(current.named_children):
                stack.append((child, kind))

    def _record_call(
        self,
        call_node: Any,
        locals_map: dict[str, str | None],
        class_scope: _ClassScope | None,
        enclosing: str,
        fn_receiver: str | None,
        declared_methods: set[str],
        calls: list[str],
        call_sites: dict[str, int],
        side_effects: list[SideEffect],
        ctx: _FileContext,
        callee: Any | None = None,
    ) -> None:
        """Record one call and classify it. `callee` overrides the call node's
        own first child -- the comparison-shaped mis-parse of a generic call
        (`_generic_call_callee`) passes the callee it recovered."""
        if callee is None:
            callee = call_node.named_children[0] if call_node.named_children else None
        if callee is None:
            return
        line = _line(call_node)
        receiver: str | None = None
        if callee.type == "identifier":
            method = _text(callee)
            first = method.split(".")[0]
            if first[:1].isupper() and (method in ctx.file_types or first in ctx.imports):
                return  # a constructor call (`OrderService()`), not a method call
        elif callee.type == "navigation_expression":
            named = callee.named_children
            method_node = named[-1] if named else None
            if method_node is None or method_node.type != "identifier":
                return
            method = _text(method_node)
            # Receiver text from the node's own bytes, capped at 400: long
            # receiver chains are unresolvable by design, and the cap keeps
            # chain links O(1) instead of O(chain length) (R3). Comments and
            # line breaks inside the navigation are dropped so the receiver
            # stays the identifier path the scope maps can resolve.
            start = callee.start_byte
            gap_end = method_node.start_byte
            raw = self._source_bytes[start : min(gap_end, start + 400)]
            receiver = _receiver_text(raw.decode("utf-8", errors="replace"))
        else:
            return

        decl_type = ""  # declared type of the receiver, for the classifier
        known_type_ref = False  # receiver is a type declared/imported in this file
        facts: _TypeFacts | None = None  # type-derived classifier facts (item 43)

        name: str
        if receiver is None or receiver == "this":
            # Bare call precedence: an explicit import records its full path
            # (Kotlin imports top-level functions and classes alike); a
            # same-file top-level/extension function stays bare; an extension
            # receiver resolves its members through the receiver type; a
            # method the enclosing class declares is class-qualified; any
            # other bare call is recorded as written.
            if method in ctx.imports:
                name = ctx.imports[method]
            elif method in ctx.top_level_fn_names:
                name = method
            elif fn_receiver is not None:
                decl_type = fn_receiver
                facts = _type_facts_of(decl_type, ctx)
                name = _qualified_call_name(facts.module, facts.tqualname, method, receiver)
            elif class_scope is not None and enclosing and method in declared_methods:
                # Length check first (item 50): a long enclosing-class name
                # must not be rebuilt per call; the call is recorded as
                # written instead, like `_qualified_call_name` does.
                if len(ctx.module_name) + len(enclosing) + len(method) + 2 > _CALL_NAME_CAP:
                    name = method
                else:
                    name = f"{ctx.module_name}.{enclosing}.{method}"
            else:
                name = method
        elif "(" in receiver or "[" in receiver or "super" in receiver.split("."):
            # A call/index result or a super receiver: recorded as written;
            # the resolver never treats these as resolvable names. This branch
            # runs before the `this.<property>` one: `this.build()` contains a
            # call, so it is a call result, not a property path.
            name = f"{receiver}.{method}"
        elif receiver.startswith("this.") and receiver.count(".") == 1:
            # `this.X` names a property or constructor parameter of the
            # enclosing class chain; resolve it through the class tables
            # alone. Unresolved, it is recorded as written.
            found = _lookup_member(receiver[len("this."):], class_scope)
            if isinstance(found, str) and found:
                decl_type = found
            if decl_type:
                facts = _type_facts_of(decl_type, ctx)
                name = _qualified_call_name(facts.module, facts.tqualname, method, receiver)
            else:
                name = f"{receiver}.{method}"
        else:
            found = _lookup(receiver, locals_map, class_scope, ctx.top_level_props)
            if found is not _UNRESOLVED:
                # A declared-but-untyped local (inferred from a non-constructor
                # initializer) has no resolvable type: normalize to "" here so
                # it never reaches string methods, while lookups still tell
                # "unknown" apart from "undeclared" (R1).
                decl_type = found if isinstance(found, str) else ""
            elif receiver.split(".")[0][:1].isupper():
                # Not a variable: a type reference in this file, an import,
                # or the same package (design 5.4). A type declared in this
                # file without the method on itself is reached through its
                # companion (m4): `Outer.m()` -> `pkg.Outer.Outer.Companion.m`.
                decl_type = receiver
                first = receiver.split(".")[0]
                known_type_ref = first in ctx.file_types or first in ctx.imports
                if (
                    "." not in receiver
                    and receiver in ctx.file_types
                    and method not in ctx.file_type_methods.get(receiver, ())
                ):
                    decl_type = receiver + ".Companion"
            # else: unknown receiver, recorded as written with no declared type
            if decl_type:
                facts = _type_facts_of(decl_type, ctx)
                name = _qualified_call_name(facts.module, facts.tqualname, method, receiver)
            else:
                name = f"{receiver}.{method}"

        # Cap stored call strings: a call this long is unresolvable noise, and
        # the cap keeps long chains from growing without bound (R3). A resolved
        # name that would exceed the cap is already recorded as written above
        # (`_qualified_call_name`), so this only trims written receivers.
        if len(name) > _CALL_NAME_CAP:
            name = name[:119] + "…"
        if name not in call_sites:
            calls.append(name)
            call_sites[name] = line

        first_arg = _first_string_arg(call_node)
        effect = self._classify(
            receiver=receiver or "",
            method=method,
            decl_type=decl_type,
            facts=facts,
            known_type_ref=known_type_ref,
            enclosing=enclosing,
            call_node=call_node,
            line=line,
            first_arg=first_arg,
            ctx=ctx,
        )
        if effect is not None:
            if (
                len(effect.detail) > _CALL_NAME_CAP
                and not (first_arg is not None and effect.detail in first_arg)
            ):
                # Type-derived details are capped in the same style as the
                # call cap so one long type name cannot be kept alive per
                # call (R8). Literal-derived details (a URL, a queue topic,
                # a table name parsed from SQL) stay whole (item 44): rules
                # and the graph label resources by `detail`, and truncating
                # them would collapse distinct resources.
                effect.detail = effect.detail[:119] + "…"
            side_effects.append(effect)

    def _classify(
        self,
        *,
        receiver: str,
        method: str,
        decl_type: str,
        facts: _TypeFacts | None,
        known_type_ref: bool,
        enclosing: str,
        call_node: Any,
        line: int,
        first_arg: str | None,
        ctx: _FileContext,
    ) -> SideEffect | None:
        """(1) the Exposed evidence rule, (2) a same-file Spring Data base,
        (3) the shared JVM classifier (design 5.6); first match wins. A type
        declared in this file shadows any same-named client/repository type the
        shared classifier knows (R5), so step 3 is skipped for it. `facts`
        carries the receiver's memoized type facts (item 43); None when the
        call has no resolved declared type."""
        if receiver:
            display_call = _display_call(receiver, method)
        elif enclosing:
            display_call = _display_call(enclosing, method)
        else:
            # a bare call in a top-level function: no receiver, no class
            display_call = method

        if receiver and known_type_ref and ctx.exposed_evidence:
            if method in EXPOSED_WRITE_METHODS:
                return SideEffect(
                    kind="db", op="write", call=display_call, line=line, detail=receiver, verb=method
                )
            if method in EXPOSED_READ_METHODS:
                return SideEffect(
                    kind="db", op="read", call=display_call, line=line, detail=receiver, verb=method
                )

        if facts is not None and facts.spring_data_base:
            op: str | None = None
            if method in jvm.DB_READ_METHODS or method.startswith(("find", "get", "count")):
                op = "read"
            elif method in jvm.DB_WRITE_METHODS or method.startswith(
                ("save", "update", "delete", "remove", "insert")
            ):
                op = "write"
            if op is not None:
                return SideEffect(
                    kind="db", op=op, call=display_call, line=line,
                    detail=facts.decl_stripped, verb=method,
                )

        if facts is not None and facts.same_file_type:
            return None  # this file's own type, not the framework's (R5)

        simple = facts.tqualname if facts is not None else ""
        if (
            first_arg is not None
            and sql_effect(first_arg) is not None
            and method not in _SQL_EXEC_METHODS
            and simple not in jvm.DB_TYPES
            and not simple.endswith(("Repository", "Repo", "Dao", "Mapper"))
        ):
            # SQL-looking text only counts for a call that could execute SQL
            # (R4): `println("DELETE FROM orders")` is print noise. The gate
            # keys on the resolved simple type name, so an import alias and
            # the plain name behave identically.
            first_arg = None

        return jvm.classify(
            method_name=method,
            obj_text=receiver,
            receiver_type=simple,
            receiver_fqn=facts.fqn if facts is not None else "",
            display_call=display_call,
            line=line,
            first_arg=first_arg,
            wildcard_imports=ctx.wildcards,
        )

    def _entries_for_function(
        self,
        fn_node: Any,
        fn: Function,
        class_prefix: str,
        class_middleware: list[str],
        entry_points: list[EntryPoint],
        frameworks: set[str],
        ctx: _FileContext,
        adopted: list[Any] | None = None,
    ) -> None:
        """Spring Boot routes and `@Scheduled` jobs from a method's annotations.
        `adopted` carries orphaned annotation nodes the grammar stripped from
        `modifiers`."""
        modifiers = _child_of_type(fn_node, "modifiers")
        ann_nodes: list[tuple[Any, str | None]] = []
        if modifiers is not None:
            ann_nodes.extend((a, None) for a in modifiers.named_children if a.type == "annotation")
        ann_nodes.extend(adopted or [])
        if not ann_nodes:
            return
        anns = [
            (_annotation_identity(written, ctx.imports), ann_args, line)
            for written, ann_args, line in (_annotation(a, payload) for a, payload in ann_nodes)
        ]

        emitted = False
        ann_lines = {_line(a) for a, _ in ann_nodes}
        method_name = fn.qualname.rsplit(".", 1)[-1]
        entry_line = _decl_line(fn_node)
        for short, _, _ in anns:
            if short == "Scheduled":
                entry_points.append(
                    EntryPoint(
                        kind="scheduled_job",
                        framework="spring",
                        handler=f"{ctx.rel}::{fn.qualname}",
                        file=ctx.rel,
                        line=entry_line,
                        name=f"job {method_name}",
                    )
                )
                emitted = True
                break

        middleware = list(class_middleware)
        for short, _, _ in anns:
            if short in _SPRING_AUTH_ANNOTATIONS:
                mw = f"spring_security.{short}"
                if mw not in middleware:
                    middleware.append(mw)

        params = list(fn.params)

        for short, ann_args, _ in anns:
            if short in _SPRING_MAPPINGS:
                frameworks.add("spring")
                verbs = [_SPRING_MAPPINGS[short]]
            elif short == "RequestMapping":
                frameworks.add("spring")
                method_spec = {k: v for k, v in ann_args if k}.get("method", "")
                # Whole enum-value tokens only, on comment- and string-stripped
                # text: a comment inside `method = […]` contributes nothing, a
                # string literal is not an enum reference (item 42), and
                # whitespace around the `.` (left behind by a removed comment)
                # still separates the tokens. `RequestMethod.GET2` must not
                # match `GET` mid-token.
                found = re.findall(
                    r"RequestMethod\s*\.\s*([A-Z][A-Z0-9_]*)\b",
                    _strip_string_literals(_strip_comments_text(method_spec)),
                )
                verbs = list(dict.fromkeys(v for v in found if v in _REQUEST_METHODS)) or ["ANY"]
            else:
                continue
            full_path = join_route(class_prefix, _route_path(ann_args))
            for verb in verbs:
                entry_points.append(
                    EntryPoint(
                        kind="http_route",
                        framework="spring",
                        handler=f"{ctx.rel}::{fn.qualname}",
                        file=ctx.rel,
                        line=entry_line,
                        name=f"{verb} {full_path}",
                        method=verb,
                        path=full_path,
                        params=list(params),
                        middleware=list(middleware),
                    )
                )
                emitted = True
        if emitted:
            ctx.emitted_lines.update(ann_lines)
            ctx.emitted_lines.add(entry_line)
