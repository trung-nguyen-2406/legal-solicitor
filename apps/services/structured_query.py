"""Read-only SQL over document metadata, for count, list and amendment-history questions.

A model writes SQL against three views. They are sent as CTEs in front of its query, so nothing is
created in the database:
  docs        one row per indexed document, with the year and legal fields already cleaned
  changes     newer document -> older document it amends, supplements or replaces
  refs        newer document -> older document it guides or only cites
Changes and refs are separate views so that a plain count of a document's amendments cannot
pick up documents that merely mention it. In both, body-text links from a lower-ranked document to a
higher one (a Thông tư "amending" a Nghị định) are extraction mistakes and left out
Before running, string literals compared with doc_type, issuer, fields, relation or source are
checked against the real values, and a top-level count is turned into the list of documents it
counts, so every answer can cite its documents.
Topic meaning goes through topic_match(<docs alias>.title, '<topic>'), a semantic test rather than
LIKE. It runs in two passes: the query's own filters are run first with every topic_match set to
TRUE, which gives the documents the topic has to be judged on; the resolver scores only those, and
the query then runs with topic_match replaced by the matching doc_ids. Every query runs in a
read-only transaction with a timeout and a row cap.
"""
import difflib
import re
from typing import Any, Callable, Dict, List, Optional

import psycopg2
import sqlglot
from sqlglot import exp

MAX_ROWS = 200
TIMEOUT_MS = 5000

# The issue date where it is known (the v3 database has it for every document), else the year in the number or title.
YEAR_SQL = r"""COALESCE(EXTRACT(YEAR FROM d.issued_date)::int,
                        substring(d.doc_number from '/((?:19|20)\d{2})/')::int,
                        substring(d.doc_title from 'năm ((?:19|20)\d{2})')::int)"""

DOCS_SQL = f"""
SELECT d.doc_id, d.doc_number, d.doc_title AS title, d.doc_type, d.issuing_body AS issuer,
       {YEAR_SQL} AS year,
       array(SELECT btrim(f) FROM unnest(string_to_array(d.legal_field, ',')) f WHERE btrim(f) <> '') AS fields,
       d.effective_date AS in_force_from, d.expiry_date AS in_force_until, d.effective_status AS status
FROM legal_documents d
WHERE d.doc_id = ANY(%(indexed_doc_ids)s::uuid[])
"""

CHANGE_RELATIONS = ("amends", "supplements", "replaces")
REFERENCE_RELATIONS = ("guides", "cites")

RELATIONS_SQL = f"""
SELECT r.source_doc_id AS newer_doc_id, d.doc_number AS newer_number, d.doc_type AS newer_type, {YEAR_SQL} AS newer_year,
       r.target_doc_id AS older_doc_id, o.doc_number AS older_number, o.doc_type AS older_type,
       r.relation_type AS relation, split_part(r.note, ':', 1) AS source
FROM document_relations r
JOIN legal_documents d ON d.doc_id = r.source_doc_id
JOIN legal_documents o ON o.doc_id = r.target_doc_id
WHERE r.source_doc_id <> r.target_doc_id
  AND NOT (split_part(r.note, ':', 1) = 'body' AND array_position(ARRAY['Thông tư', 'Nghị định', 'Luật']::text[], d.doc_type) < array_position(ARRAY['Thông tư', 'Nghị định', 'Luật']::text[], o.doc_type))
  AND r.relation_type IN ({{types}})
"""


def relations_sql(types) -> str:
    return RELATIONS_SQL.replace("{types}", ", ".join(f"'{t}'" for t in types))

SCHEMA_CARD = """PostgreSQL. Three views, read only:

docs  -- one row per document in our database that has searchable text
  doc_id uuid, doc_number text (e.g. '13/2015/NĐ-CP'), title text,
  doc_type text, issuer text, year int (year issued; NULL for a few old documents),
  fields text[] (legal fields; test membership with 'X' = ANY(fields)),
  in_force_from date (NULL when not known), in_force_until date (NULL while in force or not known),
  status text: 'active' (no known end), 'replaced' (replaced by a newer document), 'repealed'; a question
    about documents "còn hiệu lực" or "đang có hiệu lực" filters status = 'active'

changes  -- one row per newer document that changes an older one
  newer_doc_id, newer_number, newer_type, newer_year,
  older_doc_id, older_number, older_type,
  relation text: 'amends' (sửa đổi), 'supplements' (bổ sung) or 'replaces' (thay thế, bãi bỏ),
  source text: 'title' = stated in the newer document's title (reliable),
               'body' = extracted from its text (noisier)

refs  -- same columns, for a newer document that does not change the older one
  relation text: 'guides' (hướng dẫn, quy định chi tiết) or 'cites' (only mentions it),
  source text: 'title', 'body', or 'ref' = citations only

Both include documents without searchable text, so they are not limited to docs.

topic_match(<docs alias>.title, '<topic in Vietnamese>')  -- boolean, true when the document's
  title says it is about the topic (semantic, not keyword). Use it in WHERE, joined with AND, for any
  subject that is not exactly one of the fields below, e.g.
  WHERE d.doc_type = 'Thông tư' AND d.year = 2020 AND topic_match(d.title, 'hóa đơn điện tử').
  Never match topics with LIKE on title.

doc_type values: {doc_types}
fields values (documents per field): {fields}
issuer values (documents per issuer; some bodies appear under several spellings, include all of them): {issuers}
year range: {year_min}-{year_max}"""

RE_STRING = re.compile(r"'(?:[^']|'')*'")
RE_LEADING = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
MAX_UNIVERSE = 3000

TopicResolver = Callable[[str, Optional[List[str]]], List[str]]


class StructuredQueryError(ValueError):
    pass


def check_sql(sql: str) -> str:
    """One SELECT or WITH statement, trailing semicolon dropped. The read-only transaction is the real guard."""
    sql = sql.strip().rstrip(";").strip()
    if not RE_LEADING.match(sql):
        raise StructuredQueryError("only a single SELECT or WITH query is allowed")
    if ";" in RE_STRING.sub("''", sql):
        raise StructuredQueryError("only one statement is allowed")
    return sql


def topic_calls(tree: exp.Expression) -> List[exp.Anonymous]:
    return [n for n in tree.find_all(exp.Anonymous) if n.name.lower() == "topic_match"]


def parse_topic(call: exp.Anonymous) -> tuple:
    """(topic, doc_id column of the same table) from topic_match(d.title, 'topic')."""
    args = call.expressions
    if len(args) != 2 or not isinstance(args[0], exp.Column) or not isinstance(args[1], exp.Literal) or not args[1].is_string:
        raise StructuredQueryError("topic_match takes a title column and a quoted topic, e.g. topic_match(d.title, 'đất đai')")
    return args[1].this, exp.column("doc_id", table=args[0].table or None)


def universe_sql(tree: exp.Expression, call: exp.Anonymous) -> str:
    """The documents one topic_match is applied to: its SELECT with every topic_match set to TRUE."""
    select = call.find_ancestor(exp.Select)
    _, doc_id = parse_topic(call)

    scope = select.copy()

    for other in topic_calls(scope):
        other.replace(exp.true())
    for key in ("group", "having", "order", "limit", "offset", "distinct"):
        scope.set(key, None)

    scope.set("expressions", [doc_id])
    scope = scope.distinct()

    root_with = tree.args.get("with_")
    if root_with is not None and select is not tree:
        scope.set("with_", root_with.copy())

    return scope.sql(dialect="postgres")


def bind_topics(tree: exp.Expression, universes: Dict[int, Optional[List[str]]], resolver: Optional[TopicResolver]) -> tuple:
    """Replaces each topic_match with a doc_id test against a CTE of the documents the resolver kept."""
    calls = topic_calls(tree)
    if calls and resolver is None:
        raise StructuredQueryError("topic_match is not available")

    ctes, params, topics = [], {}, {}

    for i, call in enumerate(calls):
        topic, doc_id = parse_topic(call)
        name = f"topic_{i}"
        params[name] = resolver(topic, universes.get(i))
        topics[name] = topic
        # the matching documents become a one-column CTE, and the topic_match call becomes IN (that CTE)
        ctes.append(f"{name} AS (SELECT unnest(%({name})s::uuid[]) AS doc_id)")
        call.replace(doc_id.isin(query=exp.select("doc_id").from_(name)))
    return tree.sql(dialect="postgres"), ctes, params, topics


VALUE_COLUMNS = {"doc_type": "doc_type", "newer_type": "doc_type", "older_type": "doc_type",
                 "issuer": "issuer", "fields": "fields", "relation": "relation", "source": "source", "status": "status"}
DOCUMENT_COLUMN = {"docs": "doc_number", "changes": "newer_number", "refs": "newer_number"}


def _listed_column(side: exp.Expression) -> Optional[str]:
    while isinstance(side, (exp.Any, exp.Paren)):  # 'x' = ANY(d.fields) parses as Any(Paren(Column))
        side = side.this
    return VALUE_COLUMNS.get(side.name) if isinstance(side, exp.Column) else None


def _string_literals(sides: List[exp.Expression]) -> List[str]:
    out = []
    for side in sides:
        items = side.expressions if isinstance(side, exp.Array) else [side]
        out += [i.this for i in items if isinstance(i, exp.Literal) and i.is_string]
    return out


def check_values(tree: exp.Expression, values: Dict[str, set]) -> None:
    """Every literal compared with a listed column must be a real value; the error names the closest ones."""
    for node in tree.find_all(exp.EQ, exp.NEQ, exp.In, exp.ArrayContains, exp.ArrayContainsAll, exp.ArrayOverlaps):
        sides = [node.this] + (node.expressions if isinstance(node, exp.In) else [node.expression])
        kind = next((k for k in map(_listed_column, sides) if k), None)
        known = values.get(kind) if kind else None
        for literal in _string_literals(sides) if known else []:
            if literal not in known:
                folded = {v.casefold(): v for v in known}
                close = difflib.get_close_matches(literal.casefold(), list(folded), n=3, cutoff=0.6)
                hint = ", ".join(f"'{folded[c]}'" for c in close) or "none"
                if kind == "fields":
                    hint += "; for a subject that is not a listed field use topic_match"
                raise StructuredQueryError(f"'{literal}' is not a known {kind} value. Closest values: {hint}")


def documents_query(tree: exp.Expression) -> Optional[exp.Expression]:
    """Count becomes the list of documents it counts, so answers can cite them.

    COUNT(DISTINCT x) lists x; COUNT(*) lists the document column of the first table in FROM.
    Returns None when the query is not a plain count.

    A safety net: the SQL prompt already asks for a list instead of a count.
    """
    if not isinstance(tree, exp.Select) or tree.args.get("group") or len(tree.expressions) != 1:
        return None
    agg = tree.expressions[0].unalias()
    if not isinstance(agg, exp.Count):
        return None
    target = agg.this
    if isinstance(target, exp.Distinct):
        column = target.expressions[0].copy()
    else:
        table = tree.args.get("from_").this
        name = DOCUMENT_COLUMN.get(table.name) if isinstance(table, exp.Table) else None
        if name is None:
            return None
        column = exp.column(name, table=table.alias_or_name if table.alias else None)
    listed = tree.copy()
    for key in ("order", "limit", "offset"):
        listed.set(key, None)
    listed.set("expressions", [column])

    return listed.distinct()


class StructuredQuery:
    def __init__(self, dsn: str, resolver: Optional[TopicResolver] = None):
        self.dsn = dsn
        self.conn = self._connect()
        self.resolver = resolver
        self.indexed_doc_ids: List[str] = []
        self.indexed_doc_ids = [r[0] for r in self._query("SELECT DISTINCT doc_id::text FROM legal_chunks", {})[1]]
        self._card: Optional[str] = None
        self.values: Dict[str, set] = {}

    def _connect(self):
        conn = psycopg2.connect(self.dsn)
        conn.set_session(readonly=True)
        return conn

    def _query(self, sql: str, params: Dict[str, Any]) -> tuple:
        if self.conn.closed:  # Neon closes idle connections
            self.conn = self._connect()
        try:
            with self.conn.cursor() as cur:
                cur.execute(f"SET LOCAL statement_timeout = {TIMEOUT_MS}")
                cur.execute(sql, {"indexed_doc_ids": self.indexed_doc_ids, **params})
                return [c.name for c in cur.description], cur.fetchall()
        finally:
            self.conn.rollback()

    def schema_card(self) -> str:
        if self._card is None:
            _, rows = self._query(
                f"""WITH docs AS ({DOCS_SQL})
                SELECT 'type', doc_type, count(*) FROM docs GROUP BY 2
                UNION ALL SELECT 'field', f, count(*) FROM docs, unnest(fields) f GROUP BY 2
                UNION ALL SELECT 'issuer', issuer, count(*) FROM docs WHERE issuer IS NOT NULL GROUP BY 2
                UNION ALL SELECT 'year', min(year)::text, max(year) FROM docs
                UNION ALL SELECT 'relation', relation_type, count(*) FROM document_relations GROUP BY 2""", {})
            groups: Dict[str, List[tuple]] = {}
            for kind, value, n in rows:
                groups.setdefault(kind, []).append((value, n))
            self.values = {"doc_type": {v for v, _ in groups["type"]}, "issuer": {v for v, _ in groups["issuer"]},
                           "fields": {v for v, _ in groups["field"]}, "relation": {v for v, _ in groups["relation"]},
                           "source": {"title", "body", "ref"}, "status": {"active", "replaced", "repealed"}}
            listed = lambda kind: ", ".join(f"'{v}' ({n})" for v, n in sorted(groups[kind], key=lambda x: -x[1]))
            year_min, year_max = groups["year"][0]
            self._card = SCHEMA_CARD.format(
                doc_types=listed("type"), fields=listed("field"), issuers=listed("issuer"),
                year_min=year_min, year_max=year_max)
        return self._card

    def _with_views(self, sql: str, extra_ctes: List[str], limit: int) -> str:
        """The query with the docs, changes and refs views it may use, as CTEs, capped at limit rows."""
        ctes = [f"docs AS ({DOCS_SQL})", f"changes AS ({relations_sql(CHANGE_RELATIONS)})",
                f"refs AS ({relations_sql(REFERENCE_RELATIONS)})"] + extra_ctes
        body = sql.replace("%", "%%")
        return f"WITH {', '.join(ctes)} SELECT * FROM ({body}) q LIMIT {limit}"

    def describe(self, doc_numbers: List[str]) -> Dict[str, Dict[str, Any]]:
        """Title, type and year of each document number, for citing a query's documents."""
        _, rows = self._query(f"""SELECT d.doc_number, d.doc_title, d.doc_type, {YEAR_SQL} FROM legal_documents d
                                  WHERE d.doc_number = ANY(%(numbers)s)""", {"numbers": list(doc_numbers)})  # changes and refs reach unindexed documents too
        return {n: {"doc_title": t, "doc_type": k, "issued_year": y} for n, t, k, y in rows}

    def run(self, sql: str) -> Dict[str, Any]:
        """Runs a model-written query; returns columns and rows, or the error text for a retry."""
        try:
            tree = sqlglot.parse_one(check_sql(sql), read="postgres")
            self.schema_card()
            check_values(tree, self.values)

            listed = documents_query(tree)

            counted = listed is not None
            tree = listed if counted else tree
            universes: Dict[int, Optional[List[str]]] = {}

            for i, call in enumerate(topic_calls(tree)):
                try:
                    _, rows = self._query(self._with_views(universe_sql(tree, call), [], MAX_UNIVERSE + 1), {})

                    universes[i] = [str(r[0]) for r in rows] if len(rows) <= MAX_UNIVERSE else None
                except psycopg2.Error:
                    universes[i] = None  # e.g. a correlated subquery; the resolver searches the whole corpus

            final, topic_ctes, params, topics = bind_topics(tree, universes, self.resolver)
            columns, rows = self._query(self._with_views(final, topic_ctes, MAX_ROWS + 1), params)
            count = len(rows) if len(rows) <= MAX_ROWS else None

            if count is None:
                count = self._query(self._with_views(f"SELECT count(*) FROM ({final}) listed", topic_ctes, 1), params)[1][0][0]

        except (StructuredQueryError, psycopg2.Error, sqlglot.errors.ParseError) as exc:
            return {"error": str(exc).strip().splitlines()[0]}

        judged = {name: universes.get(i) for i, name in enumerate(topics)}

        return {"columns": columns, "rows": rows[:MAX_ROWS], "truncated": len(rows) > MAX_ROWS, "sql": final, "count_listed": counted,
                "count": count,
                "topics": [{"topic": topics[n], "judged": None if judged[n] is None else len(judged[n]), "matched": len(params[n])}
                           for n in topics]}
