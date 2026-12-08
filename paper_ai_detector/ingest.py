"""Ordered narrative extraction. Indexes in public records are one-based."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import NamedTuple

from .cjk_tokenizer import has_cjk, split_cjk_sentences
from artifacts.prose_shield.documents import role
from artifacts.prose_shield.rhythm_features import split_sentences

FORMATS = {".txt", ".md", ".tex", ".xml", ".pdf", ".docx"}
REFERENCE = re.compile(
    r"^(?:(?:\d+\.?|[一二三四五六七八九十]+[、.])\s*)?(?:references(?: cited)?|bibliography|literature cited|works cited|参考文献|引用文献)\s*[:.：]?\s*$",
    re.I,
)
COMMON = re.compile(
    r"^(?:abstract|summary|introduction|background|materials and methods|methods|results(?: and discussion)?|discussion|conclusions?|declarations|acknowledg(?:e)?ments?|references|bibliography|"
    r"摘要|内容提要|引言|绪论|前言|研究背景|材料与方法|研究方法|数据与方法|实验方法|结果|实验结果|实证结果|结果与讨论|讨论|结论|结语|总结与展望|致谢|参考文献)[:.：]?\s*$",
    re.I,
)
NUMBERED = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*\.?\s+[A-Z\u4e00-\u9fff])|(?:[一二三四五六七八九十]+[、.]\s*[\u4e00-\u9fffA-Za-z]))[^\n]{0,110}$"
)
CAPTION = re.compile(r"^(?:(?:fig(?:ure)?\.?|table)\s+[Ss]?\d+[.:|]|(?:图|表|附图|附表)\s*[Ss]?\d+\s*[.:：|])\s*", re.I)


class Row(NamedTuple):
    section: str
    paragraph_idx: int
    sentence_idx: int
    text: str


@dataclass
class Section:
    name: str
    paragraphs: list


@dataclass
class Manuscript:
    name: str
    sections: list
    table_count: int = 0

    def groups(self):
        groups = []
        paragraph_idx = sentence_idx = 0
        for section in self.sections:
            rows = []
            for paragraph in section.paragraphs:
                paragraph_idx += 1
                sents = split_cjk_sentences(paragraph) if has_cjk(paragraph) else split_sentences(paragraph)
                for sentence in sents:
                    sentence_idx += 1
                    rows.append(Row(section.name, paragraph_idx, sentence_idx, sentence))
            groups.append((section, rows))
        return groups

    @property
    def sentences(self):
        return [r for _, rows in self.groups() for r in rows]

    def schema(self, discipline):
        abstract, sections = [], []
        for i, sec in enumerate(self.sections):
            canonical = role(sec.name)
            if canonical == "Abstract":
                abstract.extend(sec.paragraphs)
            else:
                sections.append(dict(sec_idx=i, canonical_role=canonical, raw_title=sec.name, paragraphs=sec.paragraphs))
        return dict(paper_id=self.name, discipline=discipline, doi="", pmcid="", source_api="file", tier="",
                    journal_code="", era="", pub_year=0, pub_date="", abstract_paragraphs=abstract, sections=sections,
                    meta_counts=dict(n_main_tables=self.table_count, n_main_figs=0, n_si_elements=0, n_si_text_mentions=0))


def heading(s):
    return COMMON.fullmatch(s) or (
        NUMBERED.fullmatch(s)
        and not s.endswith((".", "?", "!", "。", "？", "！", "；", ";"))
        and len(s.split()) <= 14
        and len(s) <= 68
    )


def assemble(events, name, tables=0):
    sections = []
    for kind, value in events:
        value = " ".join(value.split())
        if not value:
            continue
        if REFERENCE.fullmatch(value):
            break
        if kind == "heading" or heading(value):
            if value.lower().strip(":. ") == "abstract" and len(sections) == 1 and (sections[0].name == "Manuscript" or len(sections[0].name.split()) > 8):
                sections.clear()  # title, authors and affiliations before an explicit abstract
            sections.append(Section(value, []))
        elif not CAPTION.match(value):
            if not sections:
                sections.append(Section("Manuscript", []))
            sections[-1].paragraphs.append(value)
    return Manuscript(name, sections, tables)


def text_events(text, markdown=False):
    pending = []
    lines = [*text.splitlines(), ""]
    table_rows = set()
    if markdown:
        for i,line in enumerate(lines):
            cells = line.strip().strip("|").split("|")
            if i and len(cells)>1 and all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in cells):
                table_rows.update((i-1,i))
                j = i+1
                while j<len(lines) and "|" in lines[j]:
                    table_rows.add(j)
                    j += 1
    for i,line in enumerate(lines):
        line = line.strip()
        if markdown and line.startswith("**") and line.endswith("**") and len(line) < 110:
            line = "# " + line[2:-2].strip()
        title = re.match(r"^#{1,6}\s+(.+)", line)
        table = i in table_rows or (markdown and line.startswith("|"))
        if title or table or heading(line) or not line:
            if pending:
                yield "paragraph", " ".join(pending)
                pending = []
            if title or heading(line):
                yield "heading", title[1] if title else line
        else:
            pending.append(line)


def from_text(text, name="Pasted manuscript"):
    return assemble(text_events(text, True), name)


def tex_text(text):
    text = re.sub(r"(?s)^.*?\\begin\{document\}", "", text)
    text = re.split(r"\\(?:begin\{thebibliography\}|bibliography\{|printbibliography|end\{document\})", text, 1)[0]
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)
    text = re.sub(r"(?s)\\begin\{(table\*?|tabular\*?|figure\*?|equation\*?|align\*?)\}.*?\\end\{\1\}", "\n", text)
    text = re.sub(r"\\(?:sub)*section\*?(?:\[[^]]*\])?\{([^{}]+)\}", r"\n# \1\n", text)
    text = text.replace(r"\begin{abstract}", "\n# Abstract\n").replace(r"\end{abstract}", "\n# Introduction\n")
    text = re.sub(r"\\(?:cite\w*|label|ref|author|title|date)\*?(?:\[[^]]*\])*\{[^{}]*\}", "", text)
    return re.sub(r"\\[a-zA-Z]+\*?(?:\{([^{}]*)\})?", r"\1", text)


def xml_events(data):
    from lxml import etree
    root = etree.fromstring(data, etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True))
    for node in root.iter():
        if isinstance(node.tag, str):
            node.tag = etree.QName(node).localname
    def visit(node, current):
        for el in node:
            if el.tag == "p":
                yield "paragraph", "".join(el.itertext())
            elif el.tag == "sec":
                title_el = el.find("title")
                title = "".join(title_el.itertext()) if title_el is not None else current
                yield "heading", title
                yield from visit(el, title)
                # Parent prose following a nested section belongs to the parent.
                if el.getnext() is not None and el.getnext().tag == "p":
                    yield "heading", current
            elif el.tag in ("boxed-text", "list", "list-item"):
                yield from visit(el, current)
    events = []
    for abstract in root.xpath(".//article-meta/abstract"):
        events.append(("heading", "Abstract"))
        events.extend(("paragraph", "".join(el.itertext())) for el in abstract.xpath(".//p") or [abstract])
    for body in root.xpath("self::body | .//body[not(ancestor::sub-article)]"):
        if body.find("p") is not None and body.index(body.find("p")) < next((body.index(s) for s in body.findall("sec")), len(body)):
            events.append(("heading", "Manuscript"))
        events.extend(visit(body, "Manuscript"))
    return events, len(root.xpath(".//body//table-wrap"))


def table_regions(page, pdf):
    regions = [pdf.Rect(t.bbox) for t in page.find_tables().tables]
    # Some exporters draw each horizontal rule as separate filled cell borders.
    # Reassemble those rules and require multiple aligned text cells inside.
    by_y = defaultdict(list)
    for path in page.get_drawings():
        rect = path["rect"]
        if rect.height <= 2 and rect.width > 0:
            by_y[round(rect.y0)].append(rect)
    rules = defaultdict(list)
    for y, parts in by_y.items():
        parts.sort(key=lambda r:r.x0)
        left, right = parts[0].x0, parts[0].x1
        for rect in parts[1:]:
            if rect.x0 > right+3:
                if right-left > 60:
                    rules[round(left/4),round(right/4)].append(y)
                left = rect.x0
            right = max(right,rect.x1)
        if right-left > 60:
            rules[round(left/4),round(right/4)].append(y)
    for (left,right), levels in rules.items():
        levels = sorted(set(levels))
        if len(levels) < 3:
            continue
        box = pdf.Rect(4*left-2,levels[0]-2,4*right+2,levels[-1]+2)
        if any(box.intersects(existing) for existing in regions):
            continue
        lines = defaultdict(list)
        for x0,y0,x1,_,word,*_ in page.get_text("words",clip=box):
            lines[round(y0/3)].append((x0,x1))
        aligned = 0
        for cells in lines.values():
            cells.sort()
            aligned += any(b[0]-a[1]>12 for a,b in zip(cells,cells[1:]))
        if aligned >= 2:
            regions.append(box)
    return regions


def column_order(blocks, width):
    """Read separated columns downwards between full-width material."""
    ordered, band = [], []

    def flush():
        left = [b for b in band if b[2][2] <= width*.52]
        right = [b for b in band if b[2][0] >= width*.48 and b not in left]
        if left and right and min(max(b[2][3] for b in col) for col in (left,right)) > max(min(b[2][1] for b in col) for col in (left,right)):
            ordered.extend(left+right)
        else:
            ordered.extend(band)
        band.clear()

    for b in blocks:
        if b[2][2] <= width*.52 or b[2][0] >= width*.48:
            band.append(b)
        else:
            flush()
            ordered.append(b)
    flush()
    return ordered


def text_blocks(page, pdf):
    width = page.rect.width
    for block in page.get_text("dict", sort=True, flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)["blocks"]:
        if block["type"] != 0:
            continue
        lines = block["lines"]
        left = [line for line in lines if line["bbox"][2] < width*.5]
        right = [line for line in lines if line["bbox"][0] > width*.5]
        if (left and right and len(left)+len(right)==len(lines)
                and max(line["bbox"][3] for line in left)>min(line["bbox"][1] for line in right)
                and max(line["bbox"][3] for line in right)>min(line["bbox"][1] for line in left)):
            for column in (left,right):
                box = pdf.Rect(column[0]["bbox"])
                for line in column[1:]:
                    box |= pdf.Rect(line["bbox"])
                yield dict(lines=column,bbox=tuple(box))
        else:
            yield block


def pdf_events(data):
    import pymupdf as pdf
    pages, repeat = [], Counter()
    tables = 0
    with pdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            regions = table_regions(page, pdf)
            tables += len(regions)
            blocks, margins = [], set()
            for b in text_blocks(page, pdf):
                pieces = []
                for line in b["lines"]:
                    box = pdf.Rect(line["bbox"])
                    if any(region.contains((box.tl + box.br) / 2) for region in regions):
                        continue
                    pieces.append("".join(s["text"] for s in line["spans"]).strip())
                s = " ".join(filter(None, pieces)).strip()
                if not s or re.fullmatch(r"(?:page\s+)?[-–]?\s*\d+(?:\s*(?:/|of)\s*\d+)?\s*[-–]?", s, re.I):
                    continue
                margin = b["bbox"][3] < page.rect.height*.12 or b["bbox"][1] > page.rect.height*.88
                key = re.sub(r"\d+", "#", s.casefold())
                if margin:
                    margins.add(key)
                # Display equations can arrive as many tiny textual fragments.
                if (re.search(r"[=∈∑√∫𝑎-𝑧𝐀-𝐳]", s) and
                        len(re.findall(r"\b[A-Za-z]{3,}\b", s)) < 3):
                    continue
                spans = [span for line in b["lines"] for span in line["spans"] if span["text"].strip()]
                bold_title = (len(s.split()) <= 14 and len(s) <= 110 and not s.endswith((".","!","?"))
                              and spans and all(span["flags"] & 16 for span in spans))
                blocks.append((s, key if margin else None, b["bbox"], bool(bold_title)))
            repeat.update(margins)
            pages.append(column_order(blocks, page.rect.width))
    events = []
    for blocks in pages:
        first = True
        for s, key, _, bold_title in blocks:
            if key and repeat[key] >= max(2, len(pages)*.35):
                continue
            kind = "heading" if heading(s) or bold_title else "paragraph"
            if (first and events and kind == events[-1][0] == "paragraph"
                    and not re.search(r"""[.!?:]["'’”)]?$""", events[-1][1]) and s[:1].islower()):
                events[-1] = ("paragraph", events[-1][1] + " " + s)
            else:
                events.append((kind, s))
            first = False
    return events, tables


def from_bytes(data, name):
    ext = Path(name).suffix.lower()
    tables = 0
    if ext == ".pdf":
        events, tables = pdf_events(data)
    elif ext == ".docx":
        from docx import Document
        doc = Document(BytesIO(data))
        tables = len(doc.tables)
        events = [("heading" if p.style.name.startswith("Heading") else "paragraph", p.text)
                  for p in doc.paragraphs if p.style.name not in ("Caption", "Title", "Subtitle")]
    elif ext == ".xml":
        events, tables = xml_events(data)
    elif ext in (".tex", ".md", ".txt"):
        text = data.decode("utf-8-sig")
        events = text_events(tex_text(text) if ext == ".tex" else text, ext == ".md")
    else:
        raise ValueError(f"Unsupported file type {ext}")
    return assemble(events, name, tables)


def read_document(path):
    path = Path(path)
    return from_bytes(path.read_bytes(), path.name)

