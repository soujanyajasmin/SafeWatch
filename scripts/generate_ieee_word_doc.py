"""
Generates publication-ready Microsoft Word (.docx and .doc) manuscripts
of the 15-page SafeWatch IEEE Research Paper with IEEE Times New Roman
formatting, embedded architecture/dataflow figures, formatted tables,
algorithms, and clean mathematical notation.
"""
import base64
import html
import pathlib
import re
import zipfile
from xml.sax.saxutils import escape as xml_escape

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
MD_PATH = ROOT_DIR / "SafeWatch_IEEE_Paper.md"
ARTIFACT_DIR = pathlib.Path(r"C:\Users\manis\.gemini\antigravity\brain\123a863f-f1c4-4843-8b42-364f002ae0ab")
ARCH_PNG = ARTIFACT_DIR / "safewatch_architecture.png"
FLOW_PNG = ARTIFACT_DIR / "safewatch_dataflow.png"


def latex_to_readable_math(text: str) -> str:
    """Converts inline and display LaTeX math into clean Unicode mathematical typography for Word."""
    replacements = [
        (r"\times", "×"),
        (r"\cdot", "·"),
        (r"\pm", "±"),
        (r"\mp", "∓"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\neq", "≠"),
        (r"\ne", "≠"),
        (r"\approx", "≈"),
        (r"\sim", "~"),
        (r"\to", "→"),
        (r"\rightarrow", "→"),
        (r"\leftarrow", "←"),
        (r"\in", "∈"),
        (r"\notin", "∉"),
        (r"\subset", "⊂"),
        (r"\cup", "∪"),
        (r"\cap", "∩"),
        (r"\land", "∧"),
        (r"\lor", "∨"),
        (r"\oplus", "⊕"),
        (r"\Vert", "‖"),
        (r"\|", "‖"),
        (r"\infty", "∞"),
        (r"\partial", "∂"),
        (r"\nabla^2", "∇²"),
        (r"\nabla", "∇"),
        (r"\sum", "∑"),
        (r"\prod", "∏"),
        (r"\int", "∫"),
        (r"\sqrt", "√"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\gamma", "γ"),
        (r"\delta", "δ"),
        (r"\Delta", "Δ"),
        (r"\epsilon", "ε"),
        (r"\eta", "η"),
        (r"\theta", "θ"),
        (r"\vartheta", "ϑ"),
        (r"\Theta", "Θ"),
        (r"\lambda", "λ"),
        (r"\mu", "μ"),
        (r"\pi", "π"),
        (r"\rho", "ρ"),
        (r"\sigma", "σ"),
        (r"\Sigma", "Σ"),
        (r"\tau", "τ"),
        (r"\phi", "φ"),
        (r"\omega", "ω"),
        (r"\ell", "ℓ"),
        (r"\mathbb{R}", "ℝ"),
        (r"\mathbb{I}", "𝕀"),
        (r"\mathcal{S}", "𝒮"),
        (r"\mathcal{P}", "𝒫"),
        (r"\mathcal{Q}", "𝒬"),
        (r"\mathcal{U}", "𝒰"),
        (r"\mathcal{L}", "ℒ"),
        (r"\mathcal{D}", "𝒟"),
        (r"\mathcal{B}", "ℬ"),
        (r"\mathcal{T}", "𝒯"),
        (r"\mathcal{V}", "𝒱"),
        (r"\mathcal{K}", "𝒦"),
        (r"\mathcal{Z}", "𝒵"),
        (r"\mathcal{M}", "ℳ"),
        (r"\mathcal{N}", "𝒩"),
        (r"\mathcal{Y}", "𝒴"),
        (r"\lfloor", "⌊"),
        (r"\rfloor", "⌋"),
        (r"\lceil", "⌈"),
        (r"\rceil", "⌉"),
        (r"\!", ""),
        (r"\,", " "),
        (r"\;", " "),
        (r"\quad", "   "),
        (r"\left", ""),
        (r"\right", ""),
        (r"\%", "%"),
        (r"^\circ", "°"),
    ]
    out = text
    out = re.sub(r"\\tag\{([^}]+)\}", r"   (\1)", out)
    out = re.sub(r"\\text\{([^}]+)\}", r"\1", out)
    out = re.sub(r"\\mathbf\{([^}]+)\}", r"\1", out)
    out = re.sub(r"\\boldsymbol\{([^}]+)\}", r"\1", out)
    out = re.sub(r"\\hat\{([^}]+)\}", r"\1̂", out)
    out = re.sub(r"\\bar\{([^}]+)\}", r"\1̄", out)
    out = re.sub(r"\\tilde\{([^}]+)\}", r"\1̃", out)
    out = re.sub(r"\\dot\{([^}]+)\}", r"\1̇", out)
    out = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1)/(\2)", out)
    for k, v in replacements:
        out = out.replace(k, v)
    out = re.sub(r"_\{([^}]+)\}", r"_\1", out)
    out = re.sub(r"\^\{([^}]+)\}", r"^\1", out)
    out = out.replace("$$", "").replace("$", "")
    return out


def build_docx(md_text: str, output_paths: list[pathlib.Path]):
    """Builds a valid ECMA-376 OpenXML .docx file with IEEE formatting, tables, and embedded PNG figures."""
    content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""

    rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

    doc_rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rIdImg1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image1.png"/>
  <Relationship Id="rIdImg2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image2.png"/>
</Relationships>"""

    styles_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="20"/>
        <w:szCs w:val="20"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="120" w:line="260" w:lineRule="auto"/>
        <w:jc w:val="both"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>
</w:styles>"""

    def make_runs(line_str: str, default_bold=False, default_italic=False, font_size="20", font_name="Times New Roman", color="000000"):
        cleaned = latex_to_readable_math(line_str)
        # Split by **bold** and *italic* and `code`
        tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", cleaned)
        runs_xml = []
        for tok in tokens:
            if not tok:
                continue
            b = default_bold
            i = default_italic
            fn = font_name
            sz = font_size
            txt = tok
            if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
                b = True
                txt = tok[2:-2]
            elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
                i = True
                txt = tok[1:-1]
            elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
                fn = "Consolas"
                sz = "18"
                txt = tok[1:-1]
            rpr = [f'<w:rFonts w:ascii="{fn}" w:hAnsi="{fn}" w:cs="{fn}"/>', f'<w:sz w:val="{sz}"/>', f'<w:szCs w:val="{sz}"/>']
            if b:
                rpr.append("<w:b/>")
            if i:
                rpr.append("<w:i/>")
            if color != "000000":
                rpr.append(f'<w:color w:val="{color}"/>')
            runs_xml.append(f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{xml_escape(txt)}</w:t></w:r>')
        return "".join(runs_xml)

    def make_paragraph(text: str, align="both", bold=False, italic=False, size="20", space_before="60", space_after="120", font="Times New Roman", shading=None):
        shd_xml = f'<w:shd w:val="clear" w:color="auto" w:fill="{shading}"/>' if shading else ""
        ppr = f'<w:pPr><w:spacing w:before="{space_before}" w:after="{space_after}" w:line="260" w:lineRule="auto"/><w:jc w:val="{align}"/>{shd_xml}</w:pPr>'
        return f"<w:p>{ppr}{make_runs(text, default_bold=bold, default_italic=italic, font_size=size, font_name=font)}</w:p>"

    def make_image_paragraph(r_id: str, caption: str, doc_pr_id: int):
        # 5.8 inches wide x 3.2 inches high in EMUs (1 inch = 914400 EMUs)
        cx, cy = 5303520, 2926080
        drawing = f"""<w:p>
  <w:pPr><w:spacing w:before="160" w:after="80"/><w:jc w:val="center"/></w:pPr>
  <w:r>
    <w:drawing>
      <wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" distT="0" distB="0" distL="0" distR="0">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:docPr id="{doc_pr_id}" name="Picture {doc_pr_id}"/>
        <a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
              <pic:nvPicPr>
                <pic:cNvPr id="{doc_pr_id}" name="image{doc_pr_id}.png"/>
                <pic:cNvPicPr/>
              </pic:nvPicPr>
              <pic:blipFill>
                <a:blip xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:embed="{r_id}"/>
                <a:stretch><a:fillRect/></a:stretch>
              </pic:blipFill>
              <pic:spPr>
                <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
              </pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
  </w:r>
</w:p>"""
        cap_p = make_paragraph(caption, align="center", bold=True, italic=True, size="18", space_before="40", space_after="180")
        return drawing + cap_p

    def make_table(rows: list[list[str]]):
        if not rows:
            return ""
        tbl_pr = """<w:tblPr>
  <w:tblW w:w="5000" w:type="pct"/>
  <w:tblBorders>
    <w:top w:val="single" w:sz="8" w:space="0" w:color="222222"/>
    <w:bottom w:val="single" w:sz="8" w:space="0" w:color="222222"/>
    <w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>
    <w:insideV w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>
  </w:tblBorders>
</w:tblPr>"""
        tr_xmls = []
        for r_idx, row in enumerate(rows):
            is_header = (r_idx == 0)
            tc_xmls = []
            for cell in row:
                shd = '<w:shd w:val="clear" w:color="auto" w:fill="EAEFF7"/>' if is_header else ""
                tc_pr = f'<w:tcPr><w:tcMar><w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tcMar>{shd}</w:tcPr>'
                p_xml = make_paragraph(cell.strip(), align="left", bold=is_header, size="17", space_before="20", space_after="20")
                tc_xmls.append(f"<w:tc>{tc_pr}{p_xml}</w:tc>")
            tr_xmls.append(f"<w:tr>{''.join(tc_xmls)}</w:tr>")
        return f"<w:tbl>{tbl_pr}{''.join(tr_xmls)}</w:tbl>" + make_paragraph("", space_before="40", space_after="80")

    body_elements = []
    lines = md_text.splitlines()
    i = 0
    in_code = False
    code_lines = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Code / Algorithm blocks
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_lines = []
            else:
                in_code = False
                for cl in code_lines:
                    body_elements.append(
                        make_paragraph(cl, align="left", size="16", space_before="0", space_after="0", font="Consolas", shading="F5F7FA")
                    )
                body_elements.append(make_paragraph("", space_before="40", space_after="80"))
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not stripped or stripped == "---":
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and stripped.endswith("|"):
            table_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tline = lines[i].strip()
                cells = [c.strip() for c in tline.strip("|").split("|")]
                # Skip separator row like | :--- | :---: |
                if not all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    table_rows.append(cells)
                i += 1
            body_elements.append(make_table(table_rows))
            continue

        # Images
        if stripped.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
            if m:
                cap, path_str = m.group(1), m.group(2)
                if "architecture" in path_str.lower() and ARCH_PNG.exists():
                    body_elements.append(make_image_paragraph("rIdImg1", cap, 1))
                elif "dataflow" in path_str.lower() and FLOW_PNG.exists():
                    body_elements.append(make_image_paragraph("rIdImg2", cap, 2))
            i += 1
            continue

        # Title (# )
        if stripped.startswith("# "):
            body_elements.append(make_paragraph(stripped[2:].strip(), align="center", bold=True, size="30", space_before="120", space_after="180"))
            i += 1
            continue

        # Section (## )
        if stripped.startswith("## "):
            body_elements.append(make_paragraph(stripped[3:].strip().upper(), align="center", bold=True, size="22", space_before="240", space_after="120"))
            i += 1
            continue

        # Subsection (### )
        if stripped.startswith("### "):
            body_elements.append(make_paragraph(stripped[4:].strip(), align="left", bold=True, italic=True, size="21", space_before="180", space_after="90"))
            i += 1
            continue

        # Subsubsection (#### )
        if stripped.startswith("#### "):
            body_elements.append(make_paragraph(stripped[5:].strip(), align="left", bold=True, size="20", space_before="140", space_after="60"))
            i += 1
            continue

        # Display Equation ($$ ... $$)
        if stripped.startswith("$$") and stripped.endswith("$$"):
            body_elements.append(make_paragraph(stripped, align="center", italic=True, size="20", space_before="100", space_after="100"))
            i += 1
            continue

        # Bullet or numbered list
        if stripped.startswith("- ") or re.match(r"^\d+\.\s+", stripped):
            body_elements.append(make_paragraph(stripped, align="both", size="20", space_before="40", space_after="60"))
            i += 1
            continue

        # Standard paragraph
        body_elements.append(make_paragraph(stripped, align="both", size="20", space_before="40", space_after="100"))
        i += 1

    # Page setup: Letter size, 0.75 inch (1080 dxa) margins
    sect_pr = """<w:sectPr>
  <w:pgSz w:w="12240" w:h="15840"/>
  <w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="720" w:footer="720" w:gutter="0"/>
</w:sectPr>"""

    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    {"".join(body_elements)}
    {sect_pr}
  </w:body>
</w:document>"""

    for out_path in output_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types_xml)
            zf.writestr("_rels/.rels", rels_xml)
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            zf.writestr("word/styles.xml", styles_xml)
            zf.writestr("word/document.xml", document_xml)
            if ARCH_PNG.exists():
                zf.writestr("word/media/image1.png", ARCH_PNG.read_bytes())
            if FLOW_PNG.exists():
                zf.writestr("word/media/image2.png", FLOW_PNG.read_bytes())
        print(f"Saved Word .docx: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def build_word_html_doc(md_text: str, output_paths: list[pathlib.Path]):
    """Builds a classic Microsoft Word .doc file with IEEE styling and base64-embedded images."""
    arch_b64 = base64.b64encode(ARCH_PNG.read_bytes()).decode("ascii") if ARCH_PNG.exists() else ""
    flow_b64 = base64.b64encode(FLOW_PNG.read_bytes()).decode("ascii") if FLOW_PNG.exists() else ""

    def format_inline(s: str) -> str:
        s = html.escape(latex_to_readable_math(s))
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return s

    html_parts = ["""<html xmlns:o='urn:schemas-microsoft-com:office:office' xmlns:w='urn:schemas-microsoft-com:office:word' xmlns='http://www.w3.org/TR/REC-html40'>
<head><meta charset='utf-8'><title>SafeWatch IEEE Paper</title>
<style>
  @page { size: 8.5in 11.0in; margin: 0.75in; }
  body { font-family: 'Times New Roman', serif; font-size: 10pt; line-height: 1.35; text-align: justify; color: #000; }
  h1 { font-size: 16pt; text-align: center; font-weight: bold; margin-bottom: 10pt; }
  h2 { font-size: 11pt; text-align: center; font-weight: bold; text-transform: uppercase; margin-top: 14pt; margin-bottom: 6pt; }
  h3 { font-size: 10.5pt; font-weight: bold; font-style: italic; margin-top: 10pt; margin-bottom: 4pt; }
  h4 { font-size: 10pt; font-weight: bold; margin-top: 8pt; margin-bottom: 3pt; }
  p { margin-top: 3pt; margin-bottom: 6pt; }
  .eq { text-align: center; font-style: italic; margin: 8pt 0; }
  table { border-collapse: collapse; width: 100%; margin: 10pt 0; font-size: 8.5pt; }
  th, td { border: 1px solid #333; padding: 4pt 5pt; text-align: left; vertical-align: top; }
  th { background-color: #EAEFF7; font-weight: bold; }
  pre { font-family: Consolas, 'Courier New', monospace; font-size: 8pt; background: #F5F7FA; border: 1px solid #CCC; padding: 6pt; white-space: pre-wrap; }
  .fig { text-align: center; margin: 12pt 0; }
  .fig-cap { font-size: 9pt; font-weight: bold; font-style: italic; margin-top: 4pt; }
</style></head><body>"""]

    lines = md_text.splitlines()
    i = 0
    in_code = False
    code_buf = []
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                html_parts.append("<pre>" + html.escape("\n".join(code_buf)) + "</pre>")
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue
        if not stripped or stripped == "---":
            i += 1
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            html_parts.append("<table>")
            r_idx = 0
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    tag = "th" if r_idx == 0 else "td"
                    html_parts.append("<tr>" + "".join(f"<{tag}>{format_inline(c)}</{tag}>" for c in cells) + "</tr>")
                    r_idx += 1
                i += 1
            html_parts.append("</table>")
            continue
        if stripped.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
            if m:
                cap, pstr = m.group(1), m.group(2)
                b64 = arch_b64 if "architecture" in pstr.lower() else flow_b64
                if b64:
                    html_parts.append(f"<div class='fig'><img src='data:image/png;base64,{b64}' width='540'/><div class='fig-cap'>{html.escape(cap)}</div></div>")
            i += 1
            continue
        if stripped.startswith("# "):
            html_parts.append(f"<h1>{format_inline(stripped[2:])}</h1>")
        elif stripped.startswith("## "):
            html_parts.append(f"<h2>{format_inline(stripped[3:])}</h2>")
        elif stripped.startswith("### "):
            html_parts.append(f"<h3>{format_inline(stripped[4:])}</h3>")
        elif stripped.startswith("#### "):
            html_parts.append(f"<h4>{format_inline(stripped[5:])}</h4>")
        elif stripped.startswith("$$") and stripped.endswith("$$"):
            html_parts.append(f"<p class='eq'>{format_inline(stripped)}</p>")
        else:
            html_parts.append(f"<p>{format_inline(stripped)}</p>")
        i += 1

    html_parts.append("</body></html>")
    doc_content = "\n".join(html_parts)
    for out_path in output_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc_content, encoding="utf-8")
        print(f"Saved Word .doc:  {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    md_text = MD_PATH.read_text(encoding="utf-8")
    build_docx(md_text, [
        ROOT_DIR / "SafeWatch_IEEE_Paper.docx",
        ROOT_DIR / "docs" / "SafeWatch_IEEE_Paper.docx",
    ])
    build_word_html_doc(md_text, [
        ROOT_DIR / "SafeWatch_IEEE_Paper.doc",
        ROOT_DIR / "docs" / "SafeWatch_IEEE_Paper.doc",
    ])
