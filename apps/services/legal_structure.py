"""Parses a Vietnamese legal document into its provision tree and cuts the tree into retrieval chunks.

parse_document reads the plain text the dataset holds (one paragraph per line, tables as "| a | b |" rows)
into: front matter (title, the "Căn cứ" basis), the body, the closing block (signature, "Nơi nhận"),
regulations attached after the signature ("Kèm theo"), and annexes (PHỤ LỤC). The body follows one of two
layouts:
  - current: phần, chương, mục, điều, khoản ("1."), điểm ("a)");
  - older circulars without "Điều": sections "I.", "II." (or "A.", "B."), items "1." / "1/", letters
    "a)" / "a."; sections are treated like articles, items like clauses, letters like points.
A clause number must be higher than the previous clause's in the same article, and a point letter must come
after the previous point's, so a numbered list inside a point stays text. A quotation that starts a line
(the new wording an amending document inserts) belongs to the provision quoting it until it closes, so its
"Điều", "1." and "a)" lines are not read as the amending document's own structure; quotes opened inside a
line never span lines. A chương or mục title on the next line, in capitals, is joined to its heading.

chunk_document cuts the tree at provision boundaries: an article that fits CHUNK_TOKENS is one chunk;
otherwise each clause, and a clause still too long is split into groups of points, each repeating the
clause's lead-in ("Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với … sau đây:") so that every chunk
states its own rule. A list (a lead-in and LIST_POINTS or more points, over LIST_SPLIT_TOKENS) is always
cut into point groups of at most LIST_GROUP_TOKENS, even when it would fit, since each point there is a
separate rule (an offence, a condition, a document required) and one big chunk blurs them.
Text without structure, annexes and anything still over 1.6 times the budget are cut by length at line,
then sentence boundaries; table windows repeat the table's header row. Every chunk starts with a header
naming the document and the path to the provision, with long titles shortened.
"""
import re
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

RE_PART = re.compile(r"^Phần\s+(thứ\s+\S+|[IVXLC]+|\d+)\b[\.:]?\s*(.*)$", re.IGNORECASE)
RE_CHAPTER = re.compile(r"^Chương\s+([IVXLC]+|\d+)\b[\.:]?\s*(.*)$", re.IGNORECASE)
RE_SECTION = re.compile(r"^Mục\s+(\d+)\b[\.:]?\s*(.*)$")
RE_ARTICLE = re.compile(r"^Điều\s+(\d+[a-zđ]?)\s*[\.:]\s*(.*)$")
RE_CLAUSE = re.compile(r"^(\d+)\.\s+(.*)$")
RE_POINT = re.compile(r"^([a-zđ])\)\s*(.*)$")
RE_OLD_SECTION = re.compile(r"^([IVXLC]+|[A-Z])\s*[\.\/:]\s*(\S.*)$")
RE_OLD_CLAUSE = re.compile(r"^(\d+)\s*(?:\.(?!\d)|\)|/(?=\s))\s*(\S.*)$")
RE_OLD_POINT = re.compile(r"^([a-zđ])\s*[\)\.]\s+(.*)$")
RE_ANNEX = re.compile(r"^(PHỤ LỤC|Phụ lục)(\s+(?:số\s+)?[IVXLC\d]+[a-zA-Z]?)?(?=[\s\.:]|$)\s*[\.:]?\s*(.*)$")
RE_CLOSING = re.compile(r"^(Nơi nhận\s*:|TM\.\s|KT\.\s|Q\.\s|TL\.\s|TUQ\.\s)")
RE_TABLE_ROW = re.compile(r"^\|.*\|\s*$")
RE_SENTENCE_END = re.compile(r"(?<=[\.;:])\s+")

CHUNK_TOKENS = 500
LIST_POINTS, LIST_SPLIT_TOKENS, LIST_GROUP_TOKENS = 4, 350, 250
HARD_LIMIT = 1.6
LABEL_CHARS, TITLE_CHARS = 90, 120
OPEN_QUOTE, CLOSERS = "“", ("”", '"')
LETTERS = "abcdđefghijklmnopqrstuvwxyz"
LEVELS = {"part": 1, "chapter": 2, "section": 3, "article": 4, "clause": 5, "point": 6}


@dataclass
class Node:
    kind: str  # document, part, chapter, section, article, clause, point, annex
    code: str = ""  # "Chương II", "Điều 7", "Khoản 2", "Điểm h", "Mục II" (older layout), "Phụ lục I"
    title: str = ""
    lines: List[str] = field(default_factory=list)
    children: List["Node"] = field(default_factory=list)


@dataclass
class Parsed:
    doc_number: str
    title: str
    front: List[str]
    root: Node
    closing: List[str]
    annexes: List[Node]
    layout: str  # "current" or "older"


@dataclass
class Chunk:
    chunk_id: str
    path: str  # "Chương II > Điều 7 > Khoản 2 > Điểm g-k", "Phụ lục I > [2]"
    article_code: str
    clause_code: str
    breadcrumb: str  # full labels, for display
    text: str  # shortened header line, then the provision text


def _is_upper_title(line: str) -> bool:
    """A heading written in capitals. Vietnamese capitals interleave with small letters in Unicode, so a
    character range cannot tell them apart; comparing with upper() can."""
    return any(ch.isalpha() for ch in line) and line == line.upper()


def _net_quotes(line: str) -> int:
    return line.count(OPEN_QUOTE) - sum(line.count(c) for c in CLOSERS)


def quote_depth(line: str, depth: int) -> int:
    """Open line-starting quotations after line. Only a quotation that starts a line can stay open."""
    if depth == 0:
        return max(0, _net_quotes(line)) if line.startswith(OPEN_QUOTE) and not RE_TABLE_ROW.match(line) else 0
    return max(0, depth + _net_quotes(line))


def _last_number(node: Node, kind: str) -> int:
    codes = [c.code.split()[-1] for c in node.children if c.kind == kind]
    return int(re.match(r"\d+", codes[-1]).group()) if codes else 0


def _last_letter(node: Node) -> int:
    letters = [c.code.split()[-1] for c in node.children if c.kind == "point"]
    return LETTERS.index(letters[-1]) if letters else -1


def _nearest(stack: List[Node], kinds) -> Optional[Node]:
    return next((n for n in reversed(stack) if n.kind in kinds), None)


def _heading(line: str, stack: List[Node], older: bool, sectioned: bool = True) -> Optional[Node]:
    """The node a line starts, given the open nodes, or None for a text line. In an older document
    without "I." sections (sectioned False), its top-level numbered items are the sections."""
    if older and not sectioned and (m := RE_OLD_CLAUSE.match(line)):
        section = _nearest(stack, ("article",))
        if int(m.group(1)) > (int(section.code.split()[-1]) if section is not None else 0):
            return Node("article", f"Mục {m.group(1)}", m.group(2).strip())
    if m := RE_PART.match(line):
        return Node("part", f"Phần {m.group(1)}", m.group(2).strip())
    if m := RE_CHAPTER.match(line):
        return Node("chapter", f"Chương {m.group(1).upper()}", m.group(2).strip())
    if m := RE_SECTION.match(line):
        return Node("section", f"Mục {m.group(1)}", m.group(2).strip())
    if not older and (m := RE_ARTICLE.match(line)):
        return Node("article", f"Điều {m.group(1)}", m.group(2).strip())
    if older and (m := RE_OLD_SECTION.match(line)):
        return Node("article", f"Mục {m.group(1)}", m.group(2).strip())
    article = _nearest(stack, ("article",))
    if article is not None and (m := (RE_OLD_CLAUSE if older else RE_CLAUSE).match(line)):
        if int(m.group(1)) > _last_number(article, "clause"):
            return Node("clause", f"Khoản {m.group(1)}", "", [line])
    parent = _nearest(stack, ("clause", "article"))
    if parent is not None and (m := (RE_OLD_POINT if older else RE_POINT).match(line)):
        if LETTERS.index(m.group(1)) > _last_letter(parent):
            return Node("point", f"Điểm {m.group(1)}", "", [line])
    return None


def parse_document(text: str, doc_number: str, title: str = "") -> Parsed:
    lines = [l.strip() for l in text.replace("\r", "").split("\n") if l.strip()]
    older = not any(RE_ARTICLE.match(l) for l in lines)
    sectioned = not older or any(RE_OLD_SECTION.match(l) for l in lines)
    root = Node("document", doc_number, title)
    stack: List[Node] = [root]
    front: List[str] = []
    closing: List[str] = []
    annexes: List[Node] = []
    depth = 0
    body_started = in_closing = False
    pending_title: Optional[Node] = None

    for line in lines:
        quoted = depth > 0
        depth = quote_depth(line, depth)
        annex = None if quoted else RE_ANNEX.match(line)
        if annex and (in_closing or body_started) and (annex.group(1) == "PHỤ LỤC" or not annex.group(3)):
            node = Node("annex", f"Phụ lục{annex.group(2) or ''}".strip(), annex.group(3).strip())
            annexes.append(node)
            pending_title = node if not node.title else None
            in_closing = False
            continue
        if annexes:
            if pending_title is not None and _is_upper_title(line):
                pending_title.title, pending_title = line, None
            else:
                annexes[-1].lines.append(line)
            continue
        if in_closing:
            attached = None if quoted else _heading(line, [root], older, sectioned)
            if attached is None or attached.kind not in ("chapter", "article"):
                closing.append(line)
                continue
            name = next((l for l in reversed(closing) if _is_upper_title(l) and len(l) > 12), "")
            part = Node("part", f"Kèm theo {sum(c.code.startswith('Kèm theo') for c in root.children) + 1}", name)
            root.children.append(part)
            stack = [root, part]
            in_closing = False
        if body_started and not quoted and RE_CLOSING.match(line):
            in_closing = True
            closing.append(line)
            continue

        node = None if quoted else _heading(line, stack, older, sectioned)
        if node is None:
            if pending_title is not None and _is_upper_title(line) and not pending_title.title:
                pending_title.title = line
            elif not body_started:
                front.append(line)
            else:
                stack[-1].lines.append(line)
            pending_title = None
            continue

        body_started = True
        while len(stack) > 1 and LEVELS.get(stack[-1].kind, 0) >= LEVELS[node.kind]:
            stack.pop()
        stack[-1].children.append(node)
        stack.append(node)
        pending_title = node if node.kind in ("part", "chapter", "section") and not node.title else None

    if not title:
        title = next((l for l in front if _is_upper_title(l) and len(l) > 12 and "CỘNG HÒA" not in l), "")
    return Parsed(doc_number, title, front, root, closing, annexes, "older" if older else "current")


def _estimate_tokens(text: str) -> int:
    return len(text) // 3


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _label(node: Node, limit: Optional[int] = None) -> str:
    label = f"{node.code}. {node.title}".strip(". ") if node.title else node.code
    return _short(label, limit) if limit else label


def _chunk_id(doc_number: str, path: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"v3|{doc_number}|{path}"))


def _full_text(node: Node) -> List[str]:
    out = list(node.lines)
    for child in node.children:
        out += _full_text(child)
    return out


def _pieces(line: str, budget: int, count: Callable[[str], int]) -> List[str]:
    """A line cut at sentence ends into pieces within budget; a sentence still too long is cut by length."""
    if count(line) <= budget:
        return [line]
    out, current = [], ""
    for sentence in RE_SENTENCE_END.split(line):
        while count(sentence) > budget:
            cut = max(1, len(sentence) * budget // max(1, count(sentence)))
            out += [current] if current else []
            out.append(sentence[:cut])
            current, sentence = "", sentence[cut:]
        if current and count(current + " " + sentence) > budget:
            out.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    return out + ([current] if current else [])


def _windows(lines: List[str], budget: int, count: Callable[[str], int]) -> List[List[str]]:
    """Lines cut into windows within budget; a window inside a table starts with the table's header row."""
    windows, current, size, table_header = [], [], 0, None
    for line in lines:
        is_row = bool(RE_TABLE_ROW.match(line))
        if is_row and table_header is None:
            table_header = line if count(line) <= budget // 4 else ""
        elif not is_row:
            table_header = None
        for piece in _pieces(line, budget, count):
            n = count(piece)
            if current and size + n > budget:
                windows.append(current)
                current = [table_header] if is_row and table_header and piece != table_header else []
                size = count(table_header) if current else 0
            current.append(piece)
            size += n
    if current:
        windows.append(current)
    return windows


def _pack(parts: List[List[str]], budget: int, count: Callable[[str], int]) -> List[List[List[str]]]:
    """Consecutive groups of parts whose joined length stays within budget (a too-long part stands alone)."""
    groups, current, size = [], [], 0
    for part in parts:
        n = count("\n".join(part))
        if current and size + n > budget:
            groups.append(current)
            current, size = [], 0
        current.append(part)
        size += n
    if current:
        groups.append(current)
    return groups


def chunk_document(parsed: Parsed, count: Callable[[str], int] = _estimate_tokens, budget: int = CHUNK_TOKENS) -> List[Chunk]:
    doc = parsed.doc_number
    head = f"{_short(parsed.title, TITLE_CHARS)} ({doc})" if parsed.title else doc
    chunks: List[Chunk] = []
    seen_paths: Dict[str, int] = {}

    def emit(path_nodes: List[Node], suffix: str, body: List[str], article: str, clause: str):
        if count("\n".join(body)) > budget * HARD_LIMIT:
            for i, window in enumerate(_windows(body, budget, count), 1):
                add(path_nodes, f"{suffix} [{i}]".strip(), window, article, clause)
        else:
            add(path_nodes, suffix, body, article, clause)

    def add(path_nodes: List[Node], suffix: str, body: List[str], article: str, clause: str):
        crumb = " > ".join(_label(n) for n in path_nodes)
        short_crumb = " > ".join(_label(n, LABEL_CHARS) for n in path_nodes)
        path = " > ".join([n.code for n in path_nodes] + ([suffix] if suffix else []))
        seen_paths[path] = seen_paths.get(path, 0) + 1
        if seen_paths[path] > 1:  # a document that numbers two provisions alike
            path += f" #{seen_paths[path]}"
        header = " > ".join(p for p in (head, short_crumb, suffix) if p)
        chunks.append(Chunk(_chunk_id(doc, path), path, article, clause,
                            " > ".join(p for p in (doc, crumb, suffix) if p), header + "\n" + "\n".join(body)))

    def point_groups(path_nodes: List[Node], prefix: str, lead: List[str], points: List[Node], article: str, clause: str,
                     group_budget: int):
        room = group_budget - count("\n".join(lead))
        for group in _pack([_full_text(p) for p in points], max(room, group_budget // 3), count):
            first, last = group[0][0][0], group[-1][0][0]
            label = "Điểm " + (first if len(group) == 1 else f"{first}-{last}")
            emit(path_nodes, f"{prefix} > {label}" if prefix else label, lead + [l for g in group for l in g], article, clause)

    def points_of(node: Node) -> List[Node]:
        return [p for p in node.children if p.kind == "point"]

    def is_list(node: Node) -> bool:
        """A lead-in followed by many independent points (offences, conditions, documents), long enough that
        one chunk would blur them; such a node is cut into small point groups."""
        return len(points_of(node)) >= LIST_POINTS and count("\n".join(_full_text(node))) > LIST_SPLIT_TOKENS

    def article_chunks(ancestors: List[Node], art: Node):
        path_nodes = ancestors + [art]
        whole = _full_text(art)
        clauses = [c for c in art.children if c.kind == "clause"]
        has_list = is_list(art) or any(is_list(c) for c in clauses)
        if count("\n".join(whole)) <= budget and not has_list:
            emit(path_nodes, "", whole, art.code, "ALL")
            return
        if not clauses and points_of(art):
            point_groups(path_nodes, "", art.lines, points_of(art), art.code, "ALL",
                         LIST_GROUP_TOKENS if is_list(art) else budget)
            return
        if not clauses:
            for i, window in enumerate(_windows(whole, budget, count), 1):
                emit(path_nodes, f"[{i}]", window, art.code, "ALL")
            return
        for clause in clauses:
            body = _full_text(clause)
            if count("\n".join(art.lines + body)) <= budget and not is_list(clause):
                emit(path_nodes, clause.code, art.lines + body, art.code, clause.code)
                continue
            if points_of(clause):
                point_groups(path_nodes, clause.code, clause.lines, points_of(clause), art.code, clause.code,
                             LIST_GROUP_TOKENS if is_list(clause) else budget)
                continue
            for i, window in enumerate(_windows(body, budget, count), 1):
                emit(path_nodes, f"{clause.code} [{i}]", window, art.code, clause.code)

    def walk(node: Node, ancestors: List[Node]):
        if node.lines and node.kind != "document":
            for i, window in enumerate(_windows(node.lines, budget, count), 1):
                emit(ancestors, f"[{i}]", window, "", "ALL")
        for child in node.children:
            if child.kind == "article":
                article_chunks(ancestors, child)
            elif child.kind in ("part", "chapter", "section"):
                walk(child, ancestors + [child])

    walk(parsed.root, [])
    if not chunks:
        body = [l for l in parsed.front if not l.startswith("Số:") and "|" not in l] + parsed.root.lines
        for i, window in enumerate(_windows(body, budget, count), 1):
            emit([], f"[{i}]", window, "", "ALL")
    for annex in parsed.annexes:
        for i, window in enumerate(_windows(annex.lines, budget, count), 1):
            emit([annex], f"[{i}]", window, annex.code, "ALL")
    return chunks
