"""Points pipeline v3 at the legal_v4 Qdrant collections: search_v3 hard-codes legal_v3 and legal_v3_docs as keyword
defaults, so they are switched at run time. The database comes from DATABASE_DSN.
legal_v4 has 942 issuer spellings (mostly joint issuers with one document each) against legal_v3's 241, and 516 legal
field labels (vbpl.vn's own, e.g. 'Chưa phân loại') against 27: listing them all in the SQL writer's schema card
overflows the 30B's 16k context, so the card lists only values with at least MIN_DOCS documents (fields: legal_v3's
27 plus 3 large vbpl.vn labels). The literal check still accepts every value."""
import apps.services.search_v3 as s
from apps.services.structured_query import StructuredQuery

MIN_DOCS = {"issuer": 5, "field": 150}
_schema_card = StructuredQuery.schema_card


def schema_card(self):
    if self._card is None:
        query, seen = self._query, {"issuer": set(), "field": set()}

        def filtered(sql, params):
            cols, rows = query(sql, params)
            for kind, value, _ in rows:
                if kind in seen:
                    seen[kind].add(value)
            return cols, [r for r in rows if r[0] not in MIN_DOCS or r[2] >= MIN_DOCS[r[0]]]

        self._query = filtered
        try:
            _schema_card(self)
        finally:
            del self._query
        self.values["issuer"], self.values["fields"] = seen["issuer"], seen["field"]
    return self._card


def apply():
    StructuredQuery.schema_card = schema_card
    s.COLLECTION, s.QUESTIONS = "legal_v4", "legal_v4_questions"
    s.search.__kwdefaults__["collection"] = "legal_v4"
    s.search_documents.__kwdefaults__["collection"] = "legal_v4_docs"
