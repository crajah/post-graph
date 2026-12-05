"""Logic both clients need, in one place so they cannot disagree about it.

The two clients have diverged before, and always the same way: a rule lived in
one of them and was reimplemented, or not implemented, in the other. ``
add_vertex`` translated a duplicate id and ``upsert_vertex`` did not; the
SQLAlchemy client put its INSERT inside the try and the asyncpg one did not.
Both were invisible because each client's tests only ever exercised that
client.

So anything that is a decision rather than a statement lives here: how an
index name is derived, how an identifier is bounded, how a driver's uniqueness
violation becomes this library's error. The clients keep only the part that is
genuinely about their driver.
"""
import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from post_graph._signals_engine import SignalsMixin
from post_graph.errors import PostGraphError, ReservedSpaceError, UniqueConstraintError
from post_graph.models import ABSENT, JSON_NULL

#: Reserved query-time sentinel meaning "all spaces in this realm".
RESERVED_SPACE_ALL = "__all__"

#: Valid PostgreSQL JSONB GIN operator classes for the default payload index.
_VALID_GIN_OPCLASSES = frozenset({"jsonb_ops", "jsonb_path_ops"})

#: Seconds to keep a negative ("table has no embedding column") pg_attribute
#: result cached before re-checking, so out-of-band ALTER TABLE ADD COLUMN
#: self-heals while eliminating per-query catalog lookups on hot read paths.
_COLUMN_NEGATIVE_CACHE_TTL = 30.0

#: O(1) pg_attribute existence probe returning (rel_exists, col_exists) without
#: touching information_schema views or caching non-existent tables.
PG_COLUMN_EXISTS_ASYNC_SQL = """
SELECT r.oid IS NOT NULL AS rel_exists,
       CASE WHEN r.oid IS NULL THEN FALSE
            ELSE EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = r.oid
                  AND attname = $2
                  AND attnum > 0
                  AND NOT attisdropped
            )
       END AS col_exists
FROM (SELECT to_regclass($1) AS oid) r
"""

PG_COLUMN_EXISTS_SA_SQL = """
SELECT r.oid IS NOT NULL AS rel_exists,
       CASE WHEN r.oid IS NULL THEN FALSE
            ELSE EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = r.oid
                  AND attname = :col_name
                  AND attnum > 0
                  AND NOT attisdropped
            )
       END AS col_exists
FROM (SELECT to_regclass(:table_ref) AS oid) r
"""

#: PostgreSQL's NAMEDATALEN - 1. Identifiers longer than this are truncated
#: silently, which is how two distinct index names sharing a 63-byte prefix
#: become one index -- and the second uniqueness constraint is never created.
MAX_IDENTIFIER_BYTES = 63

_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


class SharedLogic(SignalsMixin):
    """Mixin of the rules both clients follow."""

    MAX_IDENTIFIER_BYTES = MAX_IDENTIFIER_BYTES

    # ------------------------------------------------------------ identifiers

    @classmethod
    def _bounded_index_name(cls, stem: str) -> str:
        """*stem*, shortened to fit an identifier if it does not already.

        Truncating alone would let two different key tuples collide, so the
        shortened form carries a hash of the full stem. Deterministic, so
        ``IF NOT EXISTS`` still recognises the index it made last time.
        """
        if len(stem.encode("utf-8")) <= MAX_IDENTIFIER_BYTES:
            return stem
        digest = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:10]
        keep = MAX_IDENTIFIER_BYTES - len(digest) - 1
        head = stem.encode("utf-8")[:keep].decode("utf-8", "ignore")
        return f"{head}_{digest}"

    @classmethod
    def _assert_identifier_fits(cls, name: str, *, what: str) -> str:
        if len(name.encode("utf-8")) > MAX_IDENTIFIER_BYTES:
            raise ValueError(
                f"{what} {name!r} is {len(name.encode('utf-8'))} bytes; "
                f"PostgreSQL truncates identifiers past {MAX_IDENTIFIER_BYTES} "
                f"and two names sharing a prefix would silently become one "
                f"object, dropping whatever the second one was for. Shorten it."
            )
        return name

    @staticmethod
    def _validate_database_name(name: str, *, what: str) -> str:
        """A bare identifier that fits. Raises ValueError.

        ``CREATE DATABASE`` takes no bound parameter, so the name is
        interpolated and validating it is the only defence there is.
        """
        if not name or not isinstance(name, str):
            raise ValueError(f"{what} must be a non-empty string.")
        if not _IDENTIFIER_RE.match(name):
            raise ValueError(
                f"Invalid {what}: {name!r}. CREATE DATABASE takes no bound "
                f"parameter, so the name is interpolated and must be a bare "
                f"identifier: letters, digits and underscores, starting with a "
                f"letter or underscore."
            )
        return SharedLogic._assert_identifier_fits(name, what=what)

    # ------------------------------------------------------------------ LIKE

    @staticmethod
    def _like_literal(value: str) -> str:
        """Escape a string for use as a literal inside ``LIKE ... ESCAPE '!'``.

        ``_`` matches any character in LIKE, so an unescaped prefix of
        ``learner_`` also matches ``learnerX``. That is not a cosmetic
        difference where the result decides which schemas get dropped.
        """
        return (value.replace("!", "!!")
                     .replace("%", "!%")
                     .replace("_", "!_"))

    # -------------------------------------------------------------------- ids

    @staticmethod
    def _normalise_ids(record_ids) -> List[int]:
        """One id or many, as integers. ``realm/table/42`` yields 42."""
        if record_ids is None:
            return []
        if isinstance(record_ids, (str, int)) or not hasattr(record_ids, "__iter__"):
            record_ids = [record_ids]
        out: List[int] = []
        for raw in record_ids:
            text = str(raw)
            out.append(int(text.split("/")[-1] if "/" in text else text))
        return out

    # ------------------------------------------------------------- uniqueness

    @staticmethod
    def _constraint_name_of(exc: BaseException) -> Optional[str]:
        """The violated constraint, wherever the driver put it.

        asyncpg exposes ``constraint_name`` on the exception. SQLAlchemy wraps
        it, so the original is under ``orig`` or ``__cause__`` -- and the
        wrapper is what application code catches, which is why reading it
        belongs here rather than at each call site.
        """
        for candidate in (exc, getattr(exc, "orig", None),
                          getattr(exc, "__cause__", None)):
            if candidate is None:
                continue
            name = getattr(candidate, "constraint_name", None)
            if name:
                return str(name)
            nested = getattr(candidate, "__cause__", None)
            name = getattr(nested, "constraint_name", None) if nested else None
            if name:
                return str(name)
        # Last resort: PostgreSQL names it in the message text.
        match = re.search(r'unique constraint "([^"]+)"', str(exc))
        return match.group(1) if match else None

    @classmethod
    def _unique_error(cls, exc, *, kind: str, record_id: Optional[str],
                      table_name: str, realm: str) -> UniqueConstraintError:
        """Translate a driver uniqueness violation, saying what was violated.

        The message used to assert the *id* was taken, which was true while the
        primary key was the only uniqueness a table had. With a unique payload
        index -- a username per tenant, a slug per institution -- the id is
        usually fine and something else collided, so a message naming the id
        sends the reader to the wrong place. ``constraint_name`` carries the
        answer either way, so a caller can branch on it without reading
        ``__cause__`` or importing the driver's exception type.
        """
        name = cls._constraint_name_of(exc)
        looks_like_pkey = bool(name) and (
            name.endswith("_pkey") or name.endswith("_pkey1"))
        if name is None or looks_like_pkey:
            where = f"{kind} with ID '{record_id}'" if record_id else kind
            message = (f"{where} already exists in table '{table_name}' "
                       f"under realm '{realm}'.")
        else:
            message = (f"{kind} violates unique constraint '{name}' on table "
                       f"'{table_name}' under realm '{realm}': {exc}")
        return UniqueConstraintError(message, constraint_name=name)

    # ---------------------------------------------------------- index planning

    @classmethod
    def _plan_payload_index(
        cls,
        table_name: str,
        keys: Sequence[str],
        *,
        numeric: bool,
        unique: bool,
        scope_by_space: bool,
        index_name: Optional[str],
        validate_identifier,
    ) -> Tuple[str, List[str]]:
        """The index's name and column list. Shared so the two clients agree.

        A non-unique index over a single key keeps exactly the name and shape
        earlier releases built, so an existing caller does not create a second
        index alongside the one it already has.
        """
        accessor = [f"(((payload->>'{k}'))::numeric)" if numeric
                    else f"((payload->>'{k}'))" for k in keys]

        if len(keys) == 1 and not unique and index_name is None:
            safe = re.sub(r"[^a-z0-9_]", "_", keys[0].lower())
            derived = (f"idx_{table_name}_payload_{safe}"
                       + ("_num" if numeric else ""))
            columns = list(accessor)
        else:
            leading = ["realm", "space"] if scope_by_space else ["realm"]
            columns = leading + accessor
            derived = "_".join(
                [("uq" if unique else "idx"), table_name]
                + (["space"] if scope_by_space else [])
                + [re.sub(r"[^a-z0-9_]", "_", k.lower()) for k in keys]
                + (["num"] if numeric else []))

        if index_name is not None:
            validate_identifier(index_name)
            cls._assert_identifier_fits(index_name, what="index_name")
            return index_name, columns
        return cls._bounded_index_name(derived), columns

    @classmethod
    def _payload_index_keys(cls, key: Union[str, Sequence[str]], *,
                            numeric: bool, validate_payload_key) -> List[str]:
        keys = [key] if isinstance(key, str) else list(key)
        if not keys:
            raise ValueError(
                "create_payload_index needs at least one payload key.")
        for k in keys:
            validate_payload_key(k)
        if numeric and len(keys) > 1:
            raise ValueError(
                "numeric=True applies to every key, which is rarely what a "
                "composite index wants. Build it with one key, or create the "
                "index directly if a mixed composite is really intended."
            )
        return keys

    # ---------------------------------------------- column cache & projection

    def _col_cache_dict(self) -> Dict[tuple, Tuple[bool, float]]:
        cache = getattr(self, "_column_cache", None)
        if cache is None:
            cache = {}
            self._column_cache = cache
        return cache

    def _col_cache_key(
        self, realm: Optional[str], table_name: str, column_name: str
    ) -> Tuple[str, str, str]:
        return (realm if getattr(self, "schema_per_realm", False) and realm else "", table_name, column_name)

    def _lookup_cached_column(
        self, realm: Optional[str], table_name: str, column_name: str = "embedding"
    ) -> Optional[bool]:
        entry = self._col_cache_dict().get(self._col_cache_key(realm, table_name, column_name))
        if entry is None:
            return None
        present, ts = entry
        if present:
            return True
        if time.monotonic() - ts < _COLUMN_NEGATIVE_CACHE_TTL:
            return False
        return None

    def _store_cached_column(
        self, realm: Optional[str], table_name: str, column_name: str, present: bool
    ) -> None:
        self._col_cache_dict()[self._col_cache_key(realm, table_name, column_name)] = (
            bool(present),
            time.monotonic(),
        )

    def _record_vector_columns_created(
        self,
        realm: Optional[str],
        table_name: str,
        vector_dim: Optional[int],
        vector_columns: Optional[Dict[str, int]],
        *,
        history: bool = True,
    ) -> None:
        cols: List[str] = []
        if vector_dim and vector_dim > 0:
            cols.append("embedding")
        if vector_columns:
            cols.extend(vector_columns.keys())
        for col in cols:
            self._store_cached_column(realm, table_name, col, True)
            if history:
                self._store_cached_column(realm, f"{table_name}_data", col, True)

    @staticmethod
    def _validate_gin_opclass(gin_opclass: Optional[str]) -> Optional[str]:
        if gin_opclass is None:
            return None
        if not isinstance(gin_opclass, str) or gin_opclass not in _VALID_GIN_OPCLASSES:
            raise ValueError(
                f"Invalid gin_opclass: {gin_opclass!r}. "
                f"Expected 'jsonb_ops', 'jsonb_path_ops', or None."
            )
        return gin_opclass

    def _conn_supports_json_table(self, conn: Any) -> bool:
        """Zero-round-trip check for PostgreSQL 17+ ``JSON_TABLE`` support.

        Uses the server version already parsed during the initial handshake on
        ``asyncpg`` connections (or wrappers exposing ``_conn``) and SQLAlchemy
        ``AsyncConnection`` dialects. Cached per client instance.
        """
        cached = getattr(self, "_pg_supports_json_table", None)
        if cached is not None:
            return cached
        cur = conn
        for _ in range(4):
            if cur is None:
                break
            get_ver = getattr(cur, "get_server_version", None)
            if callable(get_ver):
                try:
                    ver = get_ver()
                    major = getattr(ver, "major", None)
                    if isinstance(major, int):
                        result = major >= 17
                        self._pg_supports_json_table = result
                        return result
                except Exception:
                    pass
            dialect = getattr(cur, "dialect", None)
            if dialect is not None:
                ver_info = getattr(dialect, "server_version_info", None)
                if ver_info and isinstance(ver_info[0], int):
                    result = ver_info[0] >= 17
                    self._pg_supports_json_table = result
                    return result
            nxt = (
                getattr(cur, "_conn", None)
                or getattr(cur, "_connection", None)
                or getattr(cur, "connection", None)
            )
            if nxt is cur:
                break
            cur = nxt
        return False

    # --------------------------------------------------------- space filtering

    @staticmethod
    def _resolve_space_filter(
        space: Optional[str],
        spaces: Optional[Sequence[str]],
    ) -> Tuple[str, Any]:
        """Normalise ``space=`` and ``spaces=`` into ``(mode, value)``.

        Modes:
        - ``("all", None)``: no space predicate (all spaces in realm).
        - ``("empty", [])``: ``spaces=[]`` — caller should short-circuit with 0 SQL.
        - ``("single", space_str)``: plain ``t.space = $N`` (no ``default`` OR).
        - ``("single_default", "default")``: ``(t.space = $N OR t.space IS NULL)``.
        - ``("many", list_of_spaces)``: ``t.space = ANY($N::text[])``.
        - ``("many_with_default", list_of_spaces)``:
          ``(t.space = ANY($N::text[]) OR t.space IS NULL)``.
        """
        if space is not None and spaces is not None:
            raise PostGraphError("Pass space or spaces, not both.")
        if spaces is not None:
            if isinstance(spaces, (str, bytes)):
                raise PostGraphError(
                    "spaces must be a sequence of space names, not a bare string."
                )
            vals: List[str] = []
            seen: Set[str] = set()
            for entry in spaces:
                if not isinstance(entry, str) or not entry.strip():
                    raise PostGraphError(
                        "Each entry in spaces must be a non-empty string."
                    )
                if entry == RESERVED_SPACE_ALL:
                    raise ReservedSpaceError(
                        f"'{RESERVED_SPACE_ALL}' is a reserved space name and cannot be "
                        f"passed inside spaces=. Omit space/spaces or pass "
                        f"space='{RESERVED_SPACE_ALL}' instead."
                    )
                if entry not in seen:
                    seen.add(entry)
                    vals.append(entry)
            if not vals:
                return ("empty", [])
            if len(vals) == 1:
                if vals[0] == "default":
                    return ("single_default", "default")
                return ("single", vals[0])
            if "default" in seen:
                return ("many_with_default", vals)
            return ("many", vals)
        if not space or space == RESERVED_SPACE_ALL:
            return ("all", None)
        if space == "default":
            return ("single_default", "default")
        return ("single", space)

    @staticmethod
    def _space_clause_asyncpg(
        alias: str, mode: str, value: Any, params: list
    ) -> str:
        col = f"{alias}.space" if alias else "space"
        if mode == "all":
            return ""
        if mode == "single":
            params.append(value)
            return f" AND {col} = ${len(params)}"
        if mode == "single_default":
            params.append("default")
            return f" AND ({col} = ${len(params)} OR {col} IS NULL)"
        if mode == "many":
            params.append(value)
            return f" AND {col} = ANY(${len(params)}::text[])"
        if mode == "many_with_default":
            params.append(value)
            return f" AND ({col} = ANY(${len(params)}::text[]) OR {col} IS NULL)"
        raise PostGraphError(f"Unexpected space filter mode: {mode!r}")

    @staticmethod
    def _space_clause_sa(
        alias: str,
        mode: str,
        value: Any,
        params: dict,
        *,
        param_name: str = "space",
    ) -> str:
        col = f"{alias}.space" if alias else "space"
        if mode == "all":
            return ""
        if mode == "single":
            params[param_name] = value
            return f" AND {col} = :{param_name}"
        if mode == "single_default":
            params[param_name] = "default"
            return f" AND ({col} = :{param_name} OR {col} IS NULL)"
        if mode == "many":
            params[param_name] = value
            return f" AND {col} = ANY(CAST(:{param_name} AS text[]))"
        if mode == "many_with_default":
            params[param_name] = value
            return f" AND ({col} = ANY(CAST(:{param_name} AS text[])) OR {col} IS NULL)"
        raise PostGraphError(f"Unexpected space filter mode: {mode!r}")

    @staticmethod
    def _embedding_select_clause(
        alias: str,
        has_emb: bool,
        column_name: str = "embedding",
        *,
        union_branch: bool = False,
    ) -> str:
        if has_emb:
            return f', CAST({alias}."{column_name}" AS TEXT) AS embedding_text'
        if union_branch:
            return ", CAST(NULL AS TEXT) AS embedding_text"
        return ""

    @staticmethod
    def _signals_select_clause(
        alias: str,
        has_sig: bool,
        *,
        union_branch: bool = False,
    ) -> str:
        if has_sig:
            return f", {alias}.signals AS signals"
        if union_branch:
            return ", CAST(NULL AS JSONB) AS signals"
        return ""

    # ---------------------------------------------- projection & raw payload

    @staticmethod
    def _validate_payload_path(
        path: Any, validate_payload_key
    ) -> Tuple[str, ...]:
        """Validate a top-level key or dot-separated nested path (e.g. ``'identity.seat'``)."""
        if not isinstance(path, str) or not path:
            validate_payload_key(path)
        segments = path.split(".")
        if any(not seg for seg in segments):
            raise ValueError(
                f"Invalid payload key: {path!r}. Dot-paths must not start, end, or contain consecutive dots."
            )
        for seg in segments:
            validate_payload_key(seg)
        return tuple(segments)

    @classmethod
    def _validate_payload_projection(
        cls,
        payload_fields: Optional[Sequence[str]],
        exclude_payload_fields: Optional[Sequence[str]],
        *,
        validate_payload_key,
    ) -> Tuple[Optional[List[Tuple[str, ...]]], Optional[List[Tuple[str, ...]]]]:
        if payload_fields is not None and exclude_payload_fields is not None:
            raise PostGraphError(
                "Pass payload_fields or exclude_payload_fields, not both."
            )
        if payload_fields is not None:
            if isinstance(payload_fields, (str, bytes)):
                raise PostGraphError(
                    "payload_fields must be a sequence of field names, not a bare string."
                )
            inc = [
                cls._validate_payload_path(k, validate_payload_key)
                for k in dict.fromkeys(payload_fields)
            ]
            return inc, None
        if exclude_payload_fields is not None:
            if isinstance(exclude_payload_fields, (str, bytes)):
                raise PostGraphError(
                    "exclude_payload_fields must be a sequence of field names, not a bare string."
                )
            exc = [
                cls._validate_payload_path(k, validate_payload_key)
                for k in dict.fromkeys(exclude_payload_fields)
            ]
            return None, exc
        return None, None

    @staticmethod
    def _build_projection_tree(paths: Sequence[Tuple[str, ...]]) -> Dict[str, Any]:
        """Merge dot-paths into a nested dict where ``None`` means full subtree.

        Parent paths automatically subsume deeper children (e.g. ``('a',)``
        subsumes ``('a', 'b')`` regardless of order).
        """
        tree: Dict[str, Any] = {}
        for path in paths:
            node: Dict[str, Any] = tree
            subsumed = False
            for seg in path[:-1]:
                existing = node.get(seg)
                if existing is None and seg in node:
                    subsumed = True
                    break
                if existing is None:
                    existing = {}
                    node[seg] = existing
                node = existing
            if not subsumed:
                node[path[-1]] = None
        return tree

    @classmethod
    def _compile_projection_jt(
        cls, alias: str, tree: Dict[str, Any]
    ) -> str:
        """PostgreSQL 17+ single-detoast projection via ``JSON_TABLE``.

        Every leaf path uses ``strict $."seg1"."seg2" NULL ON EMPTY NULL ON ERROR``
        so absent keys and non-object intermediates yield SQL ``NULL`` (omitted),
        while explicit JSON ``null`` yields ``'null'::jsonb`` (preserved), matching
        PostgreSQL ``->`` / ``#>`` semantics exactly with a single TOAST read.
        """
        columns: List[str] = []

        def _build_node(node: Dict[str, Any], prefix: Tuple[str, ...]) -> str:
            parts: List[str] = []
            for key, child in node.items():
                path = prefix + (key,)
                if child is None:
                    col = f"c{len(columns)}"
                    jpath = "strict $" + "".join(f'."{s}"' for s in path)
                    columns.append(
                        f"{col} jsonb PATH '{jpath}' NULL ON EMPTY NULL ON ERROR"
                    )
                    parts.append(
                        f"CASE WHEN jt.{col} IS NOT NULL "
                        f"THEN jsonb_build_object('{key}', jt.{col}) "
                        f"ELSE CAST('{{}}' AS jsonb) END"
                    )
                else:
                    sub_expr = _build_node(child, path)
                    parts.append(
                        f"COALESCE(NULLIF(jsonb_build_object('{key}', "
                        f"NULLIF(({sub_expr}), CAST('{{}}' AS jsonb))), "
                        f"jsonb_build_object('{key}', CAST('null' AS jsonb))), "
                        f"CAST('{{}}' AS jsonb))"
                    )
            return " || ".join(parts)

        root_expr = _build_node(tree, ())
        cols_sql = ", ".join(columns)
        return (
            f"COALESCE((SELECT {root_expr} "
            f"FROM JSON_TABLE({alias}.payload, '$' COLUMNS ({cols_sql})) AS jt), "
            f"CAST('{{}}' AS jsonb))"
        )

    @classmethod
    def _compile_projection_direct(
        cls, alias: str, tree: Dict[str, Any]
    ) -> str:
        """PostgreSQL 16 fallback direct ``->`` / ``#>`` projection (zero ``jsonb_each``)."""

        def _build_node(node: Dict[str, Any], prefix: Tuple[str, ...]) -> str:
            parts: List[str] = []
            for key, child in node.items():
                path = prefix + (key,)
                if child is None:
                    if len(path) == 1:
                        val = f"({alias}.payload -> '{path[0]}')"
                    else:
                        arr = ", ".join(f"'{s}'" for s in path)
                        val = f"({alias}.payload #> ARRAY[{arr}])"
                    parts.append(
                        f"CASE WHEN {val} IS NOT NULL "
                        f"THEN jsonb_build_object('{key}', {val}) "
                        f"ELSE CAST('{{}}' AS jsonb) END"
                    )
                else:
                    sub_expr = _build_node(child, path)
                    parts.append(
                        f"COALESCE(NULLIF(jsonb_build_object('{key}', "
                        f"NULLIF(({sub_expr}), CAST('{{}}' AS jsonb))), "
                        f"jsonb_build_object('{key}', CAST('null' AS jsonb))), "
                        f"CAST('{{}}' AS jsonb))"
                    )
            return " || ".join(parts)

        return _build_node(tree, ())

    @classmethod
    def _payload_select_expr_asyncpg(
        cls,
        alias: str,
        inc_fields: Optional[List[Tuple[str, ...]]],
        exc_fields: Optional[List[Tuple[str, ...]]],
        params: list,
        *,
        raw_payload: bool = False,
        supports_json_table: bool = False,
    ) -> str:
        if inc_fields is not None:
            if not inc_fields:
                base_expr = "CAST('{}' AS jsonb)"
            else:
                tree = cls._build_projection_tree(inc_fields)
                base_expr = (
                    cls._compile_projection_jt(alias, tree)
                    if supports_json_table
                    else cls._compile_projection_direct(alias, tree)
                )
        elif exc_fields is not None:
            if not exc_fields:
                base_expr = f"{alias}.payload"
            else:
                top_level = [p[0] for p in exc_fields if len(p) == 1]
                nested = [p for p in exc_fields if len(p) > 1]
                base_expr = f"{alias}.payload"
                if top_level:
                    params.append(top_level)
                    idx = len(params)
                    base_expr = f"({base_expr} - ${idx}::text[])"
                for path in nested:
                    arr = ", ".join(f"'{s}'" for s in path)
                    base_expr = f"({base_expr} #- ARRAY[{arr}])"
        else:
            base_expr = f"{alias}.payload"

        if raw_payload:
            return f"convert_to(CAST(({base_expr}) AS TEXT), 'UTF8') AS payload"
        if base_expr == f"{alias}.payload":
            return base_expr
        return f"({base_expr}) AS payload"

    @classmethod
    def _payload_select_expr_sa(
        cls,
        alias: str,
        inc_fields: Optional[List[Tuple[str, ...]]],
        exc_fields: Optional[List[Tuple[str, ...]]],
        params: dict,
        *,
        param_name: str = "_pfields",
        raw_payload: bool = False,
        supports_json_table: bool = False,
    ) -> str:
        if inc_fields is not None:
            if not inc_fields:
                base_expr = "CAST('{}' AS jsonb)"
            else:
                tree = cls._build_projection_tree(inc_fields)
                base_expr = (
                    cls._compile_projection_jt(alias, tree)
                    if supports_json_table
                    else cls._compile_projection_direct(alias, tree)
                )
        elif exc_fields is not None:
            if not exc_fields:
                base_expr = f"{alias}.payload"
            else:
                top_level = [p[0] for p in exc_fields if len(p) == 1]
                nested = [p for p in exc_fields if len(p) > 1]
                base_expr = f"{alias}.payload"
                if top_level:
                    params[param_name] = top_level
                    base_expr = f"({base_expr} - CAST(:{param_name} AS text[]))"
                for path in nested:
                    arr = ", ".join(f"'{s}'" for s in path)
                    base_expr = f"({base_expr} #- ARRAY[{arr}])"
        else:
            base_expr = f"{alias}.payload"

        if raw_payload:
            return f"convert_to(CAST(({base_expr}) AS TEXT), 'UTF8') AS payload"
        if base_expr == f"{alias}.payload":
            return base_expr
        return f"({base_expr}) AS payload"

    @staticmethod
    def _decode_payload(
        raw_val: Any, raw_payload: bool = False
    ) -> Union[Dict[str, Any], bytes]:
        """Decode a DB row payload column according to ``raw_payload``."""
        if raw_payload:
            if raw_val is None:
                return b"{}"
            if isinstance(raw_val, bytes):
                return raw_val
            if isinstance(raw_val, (bytearray, memoryview)):
                return bytes(raw_val)
            if isinstance(raw_val, str):
                return raw_val.encode("utf-8")
            return json.dumps(raw_val).encode("utf-8")
        if raw_val is None:
            return {}
        if isinstance(raw_val, dict):
            return raw_val
        if isinstance(raw_val, (bytes, bytearray, memoryview)):
            return json.loads(bytes(raw_val).decode("utf-8"))
        return json.loads(raw_val)

    # ---------------------------------------------- eq_filters (B-tree align)

    @staticmethod
    def _compile_eq_filters_asyncpg(
        eq_filters: Optional[Dict[str, Any]],
        params: list,
        *,
        validate_payload_key,
    ) -> str:
        """Compile ``eq_filters`` to B-tree-index-aligned equality predicates.

        Aligns directly with ``create_payload_index`` expressions:
        ``(t.payload->>'k') = $N`` for strings/booleans and
        ``((t.payload->>'k')::numeric) = $N::numeric`` for numbers.
        """
        if not eq_filters:
            return ""
        sql = ""
        for k, v in eq_filters.items():
            validate_payload_key(k)
            if v is None:
                raise ValueError(
                    f"eq_filters[{k!r}] is None. Pass JSON_NULL to match explicit "
                    f"JSON null or ABSENT to match a missing key."
                )
            if v is JSON_NULL:
                params.append(json.dumps({k: None}))
                sql += f" AND t.payload @> ${len(params)}::jsonb"
            elif v is ABSENT:
                params.append(k)
                sql += f" AND NOT jsonb_exists(t.payload, ${len(params)})"
            elif isinstance(v, bool):
                params.append("true" if v else "false")
                sql += f" AND (t.payload->>'{k}') = ${len(params)}"
            elif isinstance(v, (int, float)):
                params.append(v)
                sql += f" AND ((t.payload->>'{k}')::numeric) = ${len(params)}::numeric"
            else:
                params.append(str(v))
                sql += f" AND (t.payload->>'{k}') = ${len(params)}"
        return sql

    @staticmethod
    def _compile_eq_filters_sa(
        eq_filters: Optional[Dict[str, Any]],
        params: dict,
        *,
        validate_payload_key,
        prefix: str = "eqf",
    ) -> str:
        """SQLAlchemy named-parameter twin of ``_compile_eq_filters_asyncpg``."""
        if not eq_filters:
            return ""
        sql = ""
        for i, (k, v) in enumerate(eq_filters.items()):
            validate_payload_key(k)
            pname = f"{prefix}_{i}"
            if v is None:
                raise ValueError(
                    f"eq_filters[{k!r}] is None. Pass JSON_NULL to match explicit "
                    f"JSON null or ABSENT to match a missing key."
                )
            if v is JSON_NULL:
                params[pname] = json.dumps({k: None})
                sql += f" AND t.payload @> CAST(:{pname} AS jsonb)"
            elif v is ABSENT:
                params[pname] = k
                sql += f" AND NOT jsonb_exists(t.payload, :{pname})"
            elif isinstance(v, bool):
                params[pname] = "true" if v else "false"
                sql += f" AND (t.payload->>'{k}') = :{pname}"
            elif isinstance(v, (int, float)):
                params[pname] = v
                sql += f" AND ((t.payload->>'{k}')::numeric) = CAST(:{pname} AS numeric)"
            else:
                params[pname] = str(v)
                sql += f" AND (t.payload->>'{k}') = :{pname}"
        return sql

    # ------------------------------------------------ keyset cursor pagination

    @staticmethod
    def _is_numeric_scalar(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @classmethod
    def _parse_cursor(
        cls,
        cursor: Any,
        *,
        name: str,
        sort_by_id_only: bool,
    ) -> Tuple[Any, int]:
        """Parse a keyset cursor into ``(sort_value, row_id_int)``."""
        if sort_by_id_only:
            if isinstance(cursor, tuple):
                if len(cursor) != 2:
                    raise ValueError(
                        f"{name} must be an id or a (sort_value, id) 2-tuple; got {cursor!r}"
                    )
                _, raw_id = cursor
            else:
                raw_id = cursor
            if raw_id is None:
                raise ValueError(f"{name} id must not be None.")
            return None, cls._normalise_ids(raw_id)[0]

        if not isinstance(cursor, tuple) or len(cursor) != 2:
            raise ValueError(
                f"{name} must be a (sort_value, id) 2-tuple when ordering by a "
                f"non-id column or payload key; got {cursor!r}"
            )
        sort_val, raw_id = cursor
        if sort_val is None or raw_id is None:
            raise ValueError(f"{name} components must not be None; got {cursor!r}")
        return sort_val, cls._normalise_ids(raw_id)[0]

    @classmethod
    def _compile_order_and_cursors_asyncpg(
        cls,
        *,
        order_by: Optional[str],
        order_by_column: Optional[str],
        descending: bool,
        numeric_keys: Set[str],
        after_cursor: Any,
        before_cursor: Any,
        params: list,
    ) -> Tuple[str, str]:
        """Return ``(cursor_where_sql, order_clause)`` for ``find_vertices`` / ``find_edges``."""
        direction = "DESC" if descending else "ASC"
        sort_by_id_only = order_by is None and (
            order_by_column is None or order_by_column == "id"
        )
        parsed_after = (
            cls._parse_cursor(after_cursor, name="after_cursor", sort_by_id_only=sort_by_id_only)
            if after_cursor is not None
            else None
        )
        parsed_before = (
            cls._parse_cursor(before_cursor, name="before_cursor", sort_by_id_only=sort_by_id_only)
            if before_cursor is not None
            else None
        )

        cursor_sql = ""
        if sort_by_id_only:
            order_clause = f"ORDER BY t.id {direction}"
            for kind, parsed in (("after", parsed_after), ("before", parsed_before)):
                if parsed is None:
                    continue
                _, cid = parsed
                op = (
                    ("<" if descending else ">")
                    if kind == "after"
                    else (">" if descending else "<")
                )
                params.append(cid)
                cursor_sql += f" AND t.id {op} ${len(params)}::bigint"
            return cursor_sql, order_clause

        if order_by_column is not None:
            sort_expr = f"t.{order_by_column}"
            order_clause = f"ORDER BY {sort_expr} {direction}, t.id {direction}"
            for kind, parsed in (("after", parsed_after), ("before", parsed_before)):
                if parsed is None:
                    continue
                val, cid = parsed
                op = (
                    ("<" if descending else ">")
                    if kind == "after"
                    else (">" if descending else "<")
                )
                if order_by_column in ("from_id", "to_id"):
                    params.append(cls._normalise_ids(val)[0])
                    val_param = f"${len(params)}::bigint"
                elif order_by_column == "uuid":
                    params.append(str(val))
                    val_param = f"${len(params)}::uuid"
                else:
                    params.append(val)
                    val_param = f"${len(params)}"
                params.append(cid)
                id_param = f"${len(params)}::bigint"
                cursor_sql += f" AND ({sort_expr}, t.id) {op} ({val_param}, {id_param})"
            return cursor_sql, order_clause

        # order_by (payload key)
        after_num = cls._is_numeric_scalar(parsed_after[0]) if parsed_after else None
        before_num = cls._is_numeric_scalar(parsed_before[0]) if parsed_before else None
        if after_num is not None and before_num is not None and after_num != before_num:
            raise ValueError(
                "after_cursor and before_cursor must have compatible sort value types."
            )
        is_numeric = (
            (order_by in numeric_keys)
            or bool(after_num)
            or bool(before_num)
        )
        acc = f"t.payload->>'{order_by}'"
        if is_numeric:
            acc = f"({acc})::numeric"
        order_clause = f"ORDER BY {acc} {direction}, t.id {direction}"
        for kind, parsed in (("after", parsed_after), ("before", parsed_before)):
            if parsed is None:
                continue
            val, cid = parsed
            op = (
                ("<" if descending else ">")
                if kind == "after"
                else (">" if descending else "<")
            )
            if is_numeric:
                params.append(val)
                val_param = f"${len(params)}::numeric"
            else:
                params.append(
                    "true" if val is True else "false" if val is False else str(val)
                )
                val_param = f"${len(params)}::text"
            params.append(cid)
            id_param = f"${len(params)}::bigint"
            cursor_sql += f" AND ({acc}, t.id) {op} ({val_param}, {id_param})"
        return cursor_sql, order_clause

    @classmethod
    def _compile_order_and_cursors_sa(
        cls,
        *,
        order_by: Optional[str],
        order_by_column: Optional[str],
        descending: bool,
        numeric_keys: Set[str],
        after_cursor: Any,
        before_cursor: Any,
        params: dict,
    ) -> Tuple[str, str]:
        """SQLAlchemy named-parameter twin of ``_compile_order_and_cursors_asyncpg``."""
        direction = "DESC" if descending else "ASC"
        sort_by_id_only = order_by is None and (
            order_by_column is None or order_by_column == "id"
        )
        parsed_after = (
            cls._parse_cursor(after_cursor, name="after_cursor", sort_by_id_only=sort_by_id_only)
            if after_cursor is not None
            else None
        )
        parsed_before = (
            cls._parse_cursor(before_cursor, name="before_cursor", sort_by_id_only=sort_by_id_only)
            if before_cursor is not None
            else None
        )

        cursor_sql = ""
        if sort_by_id_only:
            order_clause = f"ORDER BY t.id {direction}"
            for kind, parsed in (("after", parsed_after), ("before", parsed_before)):
                if parsed is None:
                    continue
                _, cid = parsed
                op = (
                    ("<" if descending else ">")
                    if kind == "after"
                    else (">" if descending else "<")
                )
                pname = f"_cur_{kind}_id"
                params[pname] = cid
                cursor_sql += f" AND t.id {op} CAST(:{pname} AS bigint)"
            return cursor_sql, order_clause

        if order_by_column is not None:
            sort_expr = f"t.{order_by_column}"
            order_clause = f"ORDER BY {sort_expr} {direction}, t.id {direction}"
            for kind, parsed in (("after", parsed_after), ("before", parsed_before)):
                if parsed is None:
                    continue
                val, cid = parsed
                op = (
                    ("<" if descending else ">")
                    if kind == "after"
                    else (">" if descending else "<")
                )
                vp = f"_cur_{kind}_v"
                ip = f"_cur_{kind}_id"
                if order_by_column in ("from_id", "to_id"):
                    params[vp] = cls._normalise_ids(val)[0]
                    val_param = f"CAST(:{vp} AS bigint)"
                elif order_by_column == "uuid":
                    params[vp] = str(val)
                    val_param = f"CAST(:{vp} AS uuid)"
                else:
                    params[vp] = val
                    val_param = f":{vp}"
                params[ip] = cid
                cursor_sql += f" AND ({sort_expr}, t.id) {op} ({val_param}, CAST(:{ip} AS bigint))"
            return cursor_sql, order_clause

        # order_by (payload key)
        after_num = cls._is_numeric_scalar(parsed_after[0]) if parsed_after else None
        before_num = cls._is_numeric_scalar(parsed_before[0]) if parsed_before else None
        if after_num is not None and before_num is not None and after_num != before_num:
            raise ValueError(
                "after_cursor and before_cursor must have compatible sort value types."
            )
        is_numeric = (
            (order_by in numeric_keys)
            or bool(after_num)
            or bool(before_num)
        )
        acc = f"t.payload->>'{order_by}'"
        if is_numeric:
            acc = f"({acc})::numeric"
        order_clause = f"ORDER BY {acc} {direction}, t.id {direction}"
        for kind, parsed in (("after", parsed_after), ("before", parsed_before)):
            if parsed is None:
                continue
            val, cid = parsed
            op = (
                ("<" if descending else ">")
                if kind == "after"
                else (">" if descending else "<")
            )
            vp = f"_cur_{kind}_v"
            ip = f"_cur_{kind}_id"
            if is_numeric:
                params[vp] = val
                val_param = f"CAST(:{vp} AS numeric)"
            else:
                params[vp] = (
                    "true" if val is True else "false" if val is False else str(val)
                )
                val_param = f"CAST(:{vp} AS text)"
            params[ip] = cid
            cursor_sql += f" AND ({acc}, t.id) {op} ({val_param}, CAST(:{ip} AS bigint))"
        return cursor_sql, order_clause
