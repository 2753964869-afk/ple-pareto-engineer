"""Read-only Python probes sent as source to the task container.

The two entry functions are self-contained. Their source, plus a literal call
with repr-escaped arguments, is the entire program executed on the other side.
No task packages are imported by the serve container.
"""

from __future__ import annotations

import inspect
import re
from typing import Literal

from .domain_skills import classify_task

Complexity = Literal["trivial", "standard", "complex"]


def parse_task_complexity(instruction: str, workspace_info: dict, mcp_tool_count: int) -> Complexity:
    """Fail closed. Only explicit, tiny text transfers can skip engineering review."""
    files = workspace_info.get("files", [])
    count = workspace_info.get("file_count", len(files))
    tags = set(classify_task(instruction, workspace_info.get("extensions", {})))
    if (len(instruction) > 2400 or count > 12 or mcp_tool_count > 30 or
            "optimization" in tags or len(tags - {"mcp_world"}) >= 3):
        return "complex"
    if (not workspace_info or "files" not in workspace_info or workspace_info.get("error")
            or workspace_info.get("truncated")
            or workspace_info.get("errors") or len(instruction) > 440
            or max(count, len(files)) > 1 or mcp_tool_count > 2 or tags - {"mcp_world"}):
        return "standard"
    for item in files:
        if (not isinstance(item, dict) or item.get("size_bytes", item.get("size", 4097)) > 4096
                or not str(item.get("path", "")).lower().endswith(".txt")):
            return "standard"
    text = instruction.lower()
    if (re.search(r"\b(?:calculat\w*|comput\w*|unit\w*|design\w*|engineer\w*|model\w*|"
                  r"code|program\w*|python\w*|script\w*|algorithm\w*|implement\w*|"
                  r"analy[sz]\w*|simulate\w*|solve\w*|submission\w*|package\w*|"
                  r"deliverable\w*|constraint\w*|formula\w*|validat\w*|sizing|size|"
                  r"archive\w*|zip|geometry|routing|layout|load\w*|check\w*|convert\w*|"
                  r"test suite|quant\w*|deriv\w*|proof|evaluate\w*|safety|criteria|"
                  r"table|report\w*|spreadsheet\w*|workbook\w*|document\w*|measure\w*|"
                  r"estimate\w*|moment\w*|stress\w*|strain|mass|weight|force|power|capacity|"
                  r"temperature|pressure|loss\w*|efficiency|length|thickness|diameter|area|"
                  r"volume|peak|density|slope|resistance|torque|speed|dimension\w*)\b", text)
            or re.search(r"\.(?!txt\b)[a-z0-9]{1,9}\b|\d\s*[%+/*=-]|\d\s*[a-z°]+", text)):
        return "standard"
    # Absence of engineering words is insufficient. Require a positive transfer
    # cue, such as a specified literal or a single word from a task tool.
    unpathed = re.sub(r"\S*\.txt\b", "", instruction, flags=re.I)
    literal = (re.search(r"\b[A-Z]{2,24}\b", unpathed) or
               re.search(r"""["'`][\w .-]{1,64}["'`]""", unpathed) or
               re.search(r"\b(?:single (?:word|line)|word (?:requested|returned)|literal text)\b", text))
    transfer = (mcp_tool_count and re.search(r"\b(?:word|response|output|result)\b", text)
                and re.search(r"\b(?:tool|mcp)\b", text))
    if (len(re.findall(r"\.txt\b", text)) == 1 and (literal or transfer)
            and re.search(r"\b(?:create|write|save|copy|put)\b", text)):
        return "trivial"
    return "standard"


def _workspace(workdir, max_files):
    import importlib.util
    import json
    import os
    import shutil
    import stat
    from collections import Counter
    from pathlib import Path

    packages = ("numpy scipy pandas openpyxl pypdf docx pptx ezdxf ifcopenshell shapely "
                "networkx ortools pulp cvxpy sympy pint matplotlib yaml").split()
    tools = "libreoffice pdftoppm tesseract unzip python3 git".split()
    roots = list(dict.fromkeys([workdir, "/app/files", "/app/output", "/app", "/filesystem"]))
    folders = [root for root in roots if os.path.isdir(root)]
    seen, errors, files, histogram = set(), [], [], Counter()
    total = 0
    truncated = False

    def on_error(exc):
        if len(errors) < 8:
            errors.append(str(exc)[:180])

    for root in folders:
        if truncated or os.path.abspath(root) == "/" or os.path.islink(root):
            continue
        for base, dirs, names in os.walk(root, onerror=on_error):
            if base in seen:
                dirs.clear()
                continue
            seen.add(base)
            dirs[:] = sorted(x for x in dirs if x not in {
                ".git", ".venv", "__pycache__", "node_modules", ".cache"
            } and not os.path.islink(os.path.join(base, x)))
            if len(seen) > 2000:
                truncated = True
                break
            for name in sorted(names):
                path = os.path.join(base, name)
                try:
                    info = os.lstat(path)
                except OSError as exc:
                    on_error(exc)
                    continue
                if not stat.S_ISREG(info.st_mode):
                    continue
                if len(files) >= max_files:
                    truncated = True
                    break
                total += info.st_size
                histogram[Path(name).suffix.lower() or "(none)"] += 1
                files.append({"path": path, "size_bytes": info.st_size})
            if truncated:
                break
    result = {
        "workdir": workdir, "folders": folders, "files": files,
        "file_count": len(files), "total_bytes": total, "extensions": dict(histogram),
        "truncated": truncated, "errors": errors,
        "packages": [p for p in packages if importlib.util.find_spec(p) is not None],
        "cli": [t for t in tools if shutil.which(t)],
    }
    # Harbor caps exec output at 100,000 bytes. Preserve valid JSON for long paths.
    while len(json.dumps(result)) > 90000 and result["files"]:
        result["files"] = result["files"][:len(result["files"]) // 2]
        result["truncated"] = True
    print(json.dumps(result))


def build_inspect_workspace_script(workdir: str, max_files: int = 250) -> str:
    return (inspect.getsource(_workspace) +
            f"\n_workspace({workdir!r}, {max(1, min(2000, int(max_files)))})\n")


def _audit(paths):
    import ast
    import csv
    import hashlib
    import json
    import re
    import stat
    import zipfile
    from pathlib import Path, PurePosixPath
    from xml.etree import ElementTree as ET

    def archive(path, row, ext):
        with zipfile.ZipFile(path) as z:
            members = z.infolist()
            if len(members) > 25000 or sum(i.file_size for i in members) > 512 * 1024**2:
                raise ValueError("archive exceeds safe audit limits, inspect separately")
            bad = z.testzip()
            row["crc_ok"] = bad is None
            if bad:
                raise ValueError("bad CRC: " + bad)
            if not any(not i.is_dir() for i in members):
                raise ValueError("archive has no files")
            if ext == ".zip":
                row["members"] = [{"name": i.filename, "size_bytes": i.file_size} for i in members]
                row["nested_zips"] = [i.filename for i in members if i.filename.lower().endswith(".zip")]
                if row["nested_zips"]:
                    row["warnings"].append("nested ZIP: confirm intended packaging")
                seen = set()
                for i in members:
                    key = i.filename.replace("\\", "/")
                    if (key.startswith("/") or ".." in PurePosixPath(key).parts
                            or re.match(r"^[A-Za-z]:", key) or stat.S_ISLNK(i.external_attr >> 16)):
                        row["errors"].append("unsafe member: " + key)
                    if key.casefold() in seen:
                        row["errors"].append("duplicate member: " + key)
                    seen.add(key.casefold())
                    if "__MACOSX" in key or (not i.is_dir() and not i.file_size):
                        row["warnings"].append("metadata or empty member: " + key)
            elif ext in {".docx", ".pptx"}:
                main = "word/document.xml" if ext == ".docx" else "ppt/presentation.xml"
                for part in ("[Content_Types].xml", main):
                    ET.fromstring(z.read(part))
                parts = ([main] if ext == ".docx" else
                         sorted(k for k in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", k)))
                if not parts:
                    raise ValueError("no slides")
                words, sample = 0, ""
                for part in parts:
                    for node in ET.fromstring(z.read(part)).iter():
                        if node.tag.split("}")[-1] == "t" and node.text:
                            words += len(node.text.split())
                            sample = (sample + " " + node.text)[:240]
                row.update(text_sample=sample.strip(), word_count=words, text_parts=len(parts))
                if not words:
                    row["warnings"].append("no extractable body text")

    def workbook_xml(path, row, errors):
        # The underlying worksheets expose both <f> and <v>. Even a task
        # image without Office libraries can distinguish a formula from a cache.
        import posixpath

        with zipfile.ZipFile(path) as z:
            document = ET.fromstring(z.read("xl/workbook.xml"))
            rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            targets = {r.get("Id"): r.get("Target") for r in rels
                       if r.get("TargetMode") != "External"}
            for sheet in document.findall(".//{*}sheet"):
                name = sheet.attrib["name"]
                row["sheets"].append(name)
                rid = next(v for k, v in sheet.attrib.items() if k.endswith("}id"))
                member = posixpath.normpath(posixpath.join("xl", targets[rid])).lstrip("/")
                with z.open(member) as xml:
                    for _, cell in ET.iterparse(xml, events=("end",)):
                        if cell.tag.split("}")[-1] != "c":
                            continue
                        formula = cell.find("{*}f")
                        cached = cell.findtext("{*}v")
                        broken = cell.get("t") == "e" or cached in errors
                        if formula is not None:
                            row["formula_count"] += 1
                            row["missing_cached_values"] += int(not cached)
                            broken |= "#REF!" in (formula.text or "")
                        if broken:
                            row["formula_error_count"] += 1
                            if len(row["error_cells"]) < 30:
                                row["error_cells"].append(name + "!" + cell.get("r", "?"))
                        cell.clear()

    def workbook(path, row):
        errors = {"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!"}
        row.update(sheets=[], formula_count=0, missing_cached_values=0,
                   formula_error_count=0, error_cells=[])
        try:
            import openpyxl
        except ImportError:
            workbook_xml(path, row, errors)
            row["reader"] = "worksheet XML"
        else:
            scan_openpyxl(path, row, errors, openpyxl)
            row["reader"] = "openpyxl"
        if not row["sheets"]:
            raise ValueError("no spreadsheet sheets")
        if row["missing_cached_values"]:
            row["warnings"].append("missing formula caches: recalculate and save")
        if row["formula_error_count"]:
            row["errors"].append("spreadsheet error cells")

    def scan_openpyxl(path, row, errors, openpyxl):
        from contextlib import ExitStack
        with ExitStack() as cleanup:
            def load(values):
                book = openpyxl.load_workbook(path, read_only=True, data_only=values)
                cleanup.callback(book.close)
                return book
            formulas, values = load(False), load(True)
            row["sheets"] = formulas.sheetnames
            for sheet in formulas:
                cached = values[sheet.title]
                for left, right in zip(sheet.iter_rows(), cached.iter_rows(), strict=True):
                    for cell, val in zip(left, right, strict=True):
                        formula = cell.data_type == "f"
                        row["formula_count"] += int(formula)
                        row["missing_cached_values"] += int(formula and val.value is None)
                        if (val.data_type == "e" or str(val.value) in errors or
                                (formula and "#REF!" in str(cell.value))):
                            row["formula_error_count"] += 1
                            if len(row["error_cells"]) < 30:
                                row["error_cells"].append(f"{sheet.title}!{cell.coordinate}")

    def validate(path, row):
        ext = path.suffix.lower()
        if ext in {".zip", ".xlsx", ".docx", ".pptx"}:
            archive(path, row, ext)
            if ext == ".xlsx":
                workbook(path, row)
        elif ext == ".py":
            tree = ast.parse(path.read_bytes(), filename=str(path))
            compile(tree, str(path), "exec")
            row["compiled"] = True
        elif ext == ".json":
            def reject(value):
                raise ValueError("invalid JSON number: " + value)
            json.loads(path.read_text("utf-8-sig"), parse_constant=reject)
            row["parsed"] = True
        elif ext in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError:
                row["warnings"].append("PyYAML unavailable: YAML unverified")
            else:
                list(yaml.safe_load_all(path.read_text("utf-8-sig")))
                row["parsed"] = True
        elif ext == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f, strict=True)
                row.update(header=next(reader), row_count=0, nan_cells=0, empty_cells=0,
                           ragged_rows=0)
                for cells in reader:
                    row["row_count"] += 1
                    row["nan_cells"] += sum(x.strip().lower() == "nan" for x in cells)
                    row["empty_cells"] += sum(not x.strip() for x in cells)
                    row["ragged_rows"] += int(len(cells) != len(row["header"]))
                if not row["row_count"] or row["ragged_rows"] or row["nan_cells"] or row["empty_cells"]:
                    row["warnings"].append("review missing, NaN or ragged CSV data")
        elif ext == ".pdf":
            with path.open("rb") as f:
                if f.read(5) != b"%PDF-":
                    raise ValueError("bad PDF header")
                f.seek(max(0, row["size_bytes"] - 2048))
                if b"%%EOF" not in f.read():
                    raise ValueError("missing PDF end marker")
            try:
                from pypdf import PdfReader
            except ImportError:
                row["warnings"].append("pypdf unavailable: pages and text unverified")
            else:
                pdf = PdfReader(str(path))
                row["page_count"] = len(pdf.pages)
                if not pdf.pages:
                    raise ValueError("no pages")
                row["text_sample"] = (pdf.pages[0].extract_text() or "")[:300]
                if not row["text_sample"].strip():
                    row["warnings"].append("no text extracted on page one")
        elif ext == ".ifc":
            text = path.read_text("utf-8-sig").strip()
            schema = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", text, re.I)
            row["entity_count"] = len(re.findall(r"#\d+\s*=\s*IFC\w+\s*\(", text, re.I))
            if (not text.startswith("ISO-10303-21;") or not text.endswith("END-ISO-10303-21;")
                    or not schema or not row["entity_count"]):
                raise ValueError("incomplete IFC header, schema, entities or trailer")
            row["schema"] = schema.group(1)
            try:
                import ifcopenshell
            except ImportError:
                row["warnings"].append("ifcopenshell unavailable: structural check only")
            else:
                row["parsed_schema"] = ifcopenshell.open(str(path)).schema
        elif ext == ".dxf":
            text = path.read_text("latin-1").upper()
            for section in ("HEADER", "ENTITIES"):
                if not re.search(r"\bSECTION\s+2\s+" + section + r"\b", text):
                    raise ValueError("missing DXF section " + section)
            if not text.rstrip().endswith("EOF"):
                raise ValueError("missing DXF end marker")
            try:
                import ezdxf
            except ImportError:
                row["warnings"].append("ezdxf unavailable: structural check only")
            else:
                audit = ezdxf.readfile(path).audit()
                row.update(audit_errors=len(audit.errors), audit_fixes=len(audit.fixes))
                if audit.errors or audit.fixes:
                    row["errors"].append("DXF audit reports errors or required fixes")
        elif ext in {".md", ".txt", ".html", ".xml"}:
            text = path.read_text("utf-8-sig")
            if ext == ".xml":
                ET.fromstring(text)
            row["word_count"] = len(text.split())
            row["placeholders"] = re.findall(r"\b(?:TODO|TBD)\b", text, re.I)[:20]
            if row["placeholders"] or not row["word_count"]:
                row["warnings"].append("check placeholders or blank text")
        else:
            row["warnings"].append("no format-specific validator")

    results = []
    for raw in paths:
        path = Path(raw)
        row = {"path": raw, "exists": False, "regular_file": False, "symlink": False,
               "size_bytes": None, "errors": [], "warnings": []}
        try:
            info = path.lstat()
            row.update(exists=True, regular_file=stat.S_ISREG(info.st_mode),
                       symlink=stat.S_ISLNK(info.st_mode), size_bytes=info.st_size)
            if not row["regular_file"] or any(p.is_symlink() for p in path.parents):
                raise ValueError("not a regular file or path contains a symlink")
            if not info.st_size:
                raise ValueError("empty file")
            with path.open("rb") as f:
                digest = hashlib.sha256()
                for chunk in iter(lambda: f.read(262144), b""):
                    digest.update(chunk)
                row["sha256"] = digest.hexdigest()
            validate(path, row)
        except Exception as exc:
            row["errors"].append(f"{type(exc).__name__}: {str(exc)[:300]}")
        row["ok"] = not row["errors"]
        results.append(row)
    print(json.dumps(results, separators=(",", ":")))


def build_verify_deliverables_script(paths: list[str]) -> str:
    return inspect.getsource(_audit) + f"\n_audit({list(paths)!r})\n"
