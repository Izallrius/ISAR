"""
styles.py - Document Formatting Module
======================================
Handles all formatting for ISRO-standard research proposal documents.
- Times New Roman, 12pt body text
- Justified alignment
- 1.5 line spacing
- Professional headings with hierarchical styling
"""

from docx import Document
from docx.shared import Pt, Inches, RGBColor, Twips
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# =============================================================================
# CONSTANTS
# =============================================================================
FONT_NAME = 'Times New Roman'
BODY_FONT_SIZE = Pt(12)
HEADING1_SIZE = Pt(16)
HEADING2_SIZE = Pt(14)
HEADING3_SIZE = Pt(12)
LINE_SPACING = 1.5
PAGE_MARGINS = Inches(1)

# Colors
ISRO_BLUE = RGBColor(0, 51, 102)
DARK_GRAY = RGBColor(51, 51, 51)
BLACK = RGBColor(0, 0, 0)


# =============================================================================
# DOCUMENT SETUP FUNCTIONS
# =============================================================================
def create_document():
    """
    Creates a new Document with ISRO-standard formatting.
    Returns the configured Document object.
    """
    doc = Document()
    
    # Set page margins
    for section in doc.sections:
        section.top_margin = PAGE_MARGINS
        section.bottom_margin = PAGE_MARGINS
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1)
    
    # Configure default styles
    _setup_styles(doc)
    
    return doc


def _setup_styles(doc):
    """
    Configures all document styles for professional formatting.
    """
    styles = doc.styles
    
    # --- Normal/Body Style ---
    normal_style = styles['Normal']
    normal_font = normal_style.font
    normal_font.name = FONT_NAME
    normal_font.size = BODY_FONT_SIZE
    normal_font.color.rgb = BLACK
    
    normal_para = normal_style.paragraph_format
    normal_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal_para.line_spacing = LINE_SPACING
    normal_para.space_after = Pt(6)
    
    # Set font for East Asian text
    normal_style._element.rPr.rFonts.set(qn('w:eastAsia'), FONT_NAME)
    
    # --- Heading 1 Style ---
    h1_style = styles['Heading 1']
    h1_font = h1_style.font
    h1_font.name = FONT_NAME
    h1_font.size = HEADING1_SIZE
    h1_font.bold = True
    h1_font.color.rgb = ISRO_BLUE
    
    h1_para = h1_style.paragraph_format
    h1_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h1_para.space_before = Pt(18)
    h1_para.space_after = Pt(12)
    h1_para.line_spacing = 1.0
    
    # --- Heading 2 Style ---
    h2_style = styles['Heading 2']
    h2_font = h2_style.font
    h2_font.name = FONT_NAME
    h2_font.size = HEADING2_SIZE
    h2_font.bold = True
    h2_font.color.rgb = DARK_GRAY
    
    h2_para = h2_style.paragraph_format
    h2_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2_para.space_before = Pt(14)
    h2_para.space_after = Pt(8)
    h2_para.line_spacing = 1.0
    
    # --- Heading 3 Style ---
    h3_style = styles['Heading 3']
    h3_font = h3_style.font
    h3_font.name = FONT_NAME
    h3_font.size = HEADING3_SIZE
    h3_font.bold = True
    h3_font.italic = True
    h3_font.color.rgb = DARK_GRAY
    
    h3_para = h3_style.paragraph_format
    h3_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3_para.space_before = Pt(10)
    h3_para.space_after = Pt(6)
    h3_para.line_spacing = 1.0


# =============================================================================
# PARAGRAPH FORMATTING FUNCTIONS
# =============================================================================
def add_title(doc, text, size=Pt(18)):
    """
    Adds a centered title with specified size.
    """
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = size
    run.font.bold = True
    run.font.color.rgb = ISRO_BLUE
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_after = Pt(6)
    para.paragraph_format.line_spacing = 1.0
    return para


def add_subtitle(doc, text, size=Pt(14)):
    """
    Adds a centered subtitle.
    """
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = size
    run.font.italic = True
    run.font.color.rgb = DARK_GRAY
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_after = Pt(12)
    return para


def add_heading(doc, text, level=1):
    """
    Adds a numbered heading at the specified level.
    """
    heading = doc.add_heading(text, level=level)
    # Ensure Times New Roman font
    for run in heading.runs:
        run.font.name = FONT_NAME
        run._element.rPr.rFonts.set(qn('w:eastAsia'), FONT_NAME)
    return heading


def add_paragraph(doc, text, bold=False, italic=False, indent=False):
    """
    Adds a justified paragraph with optional formatting.
    """
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = BODY_FONT_SIZE
    run.bold = bold
    run.italic = italic
    
    para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    para.paragraph_format.line_spacing = LINE_SPACING
    
    if indent:
        para.paragraph_format.left_indent = Inches(0.5)
    
    return para


def add_mixed_paragraph(doc, content_list):
    """
    Adds a paragraph with mixed formatting.
    content_list: List of tuples (text, bold, italic)
    Example: [("Normal text ", False, False), ("bold text", True, False)]
    """
    para = doc.add_paragraph()
    
    for item in content_list:
        if len(item) == 2:
            text, bold = item
            italic = False
        else:
            text, bold, italic = item
        
        run = para.add_run(text)
        run.font.name = FONT_NAME
        run.font.size = BODY_FONT_SIZE
        run.bold = bold
        run.italic = italic
    
    para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    para.paragraph_format.line_spacing = LINE_SPACING
    
    return para


# =============================================================================
# SPECIAL ELEMENT FUNCTIONS
# =============================================================================
def add_equation(doc, equation_text, label=None):
    """
    Adds a formatted equation with optional label.
    Equations are centered and use a slightly different style.
    """
    para = doc.add_paragraph()
    
    if label:
        run = para.add_run(f"{equation_text}    ({label})")
    else:
        run = para.add_run(equation_text)
    
    run.font.name = 'Cambria Math'
    run.font.size = Pt(11)
    run.font.italic = True
    
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(6)
    para.paragraph_format.space_after = Pt(6)
    para.paragraph_format.line_spacing = 1.0
    
    return para


def add_calculation_block(doc, lines):
    """
    Adds a block of calculation steps with monospace-like formatting.
    lines: List of strings, each representing a calculation step.
    """
    for line in lines:
        para = doc.add_paragraph()
        run = para.add_run(line)
        run.font.name = 'Consolas'
        run.font.size = Pt(10)
        
        para.paragraph_format.left_indent = Inches(0.5)
        para.paragraph_format.space_after = Pt(2)
        para.paragraph_format.line_spacing = 1.0
    
    # Add spacing after block
    doc.add_paragraph().paragraph_format.space_after = Pt(6)


def add_bullet_point(doc, text, level=0):
    """
    Adds a bullet point at specified indentation level.
    """
    para = doc.add_paragraph(style='List Bullet')
    run = para.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = BODY_FONT_SIZE
    
    if level > 0:
        para.paragraph_format.left_indent = Inches(0.25 * (level + 1))
    
    para.paragraph_format.line_spacing = LINE_SPACING
    
    return para


def add_numbered_item(doc, text, level=0):
    """
    Adds a numbered list item.
    """
    para = doc.add_paragraph(style='List Number')
    run = para.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = BODY_FONT_SIZE
    
    if level > 0:
        para.paragraph_format.left_indent = Inches(0.25 * (level + 1))
    
    para.paragraph_format.line_spacing = LINE_SPACING
    
    return para


def add_diagram_placeholder(doc, diagram_name, width=5, height=3):
    """
    Adds a placeholder box for diagrams with caption.
    """
    # Add spacing before
    doc.add_paragraph()
    
    # Create placeholder text
    para = doc.add_paragraph()
    run = para.add_run(f"[INSERT DIAGRAM: {diagram_name}]")
    run.font.name = FONT_NAME
    run.font.size = Pt(11)
    run.font.italic = True
    run.font.color.rgb = RGBColor(128, 128, 128)
    
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(24)
    para.paragraph_format.space_after = Pt(24)
    
    # Add figure caption
    caption = doc.add_paragraph()
    caption_run = caption.add_run(f"Figure: {diagram_name}")
    caption_run.font.name = FONT_NAME
    caption_run.font.size = Pt(10)
    caption_run.font.italic = True
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_after = Pt(12)
    
    return para


def add_table(doc, headers, data, col_widths=None):
    """
    Adds a formatted table with headers and data.
    headers: List of header strings
    data: List of lists containing row data
    col_widths: Optional list of column widths in inches
    """
    num_cols = len(headers)
    num_rows = len(data) + 1  # +1 for header row
    
    table = doc.add_table(rows=num_rows, cols=num_cols)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    
    # Set column widths if provided
    if col_widths:
        for i, width in enumerate(col_widths):
            for cell in table.columns[i].cells:
                cell.width = Inches(width)
    
    # Add header row
    header_row = table.rows[0]
    for i, header_text in enumerate(headers):
        cell = header_row.cells[i]
        cell.text = header_text
        
        # Format header
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.runs[0]
        run.font.name = FONT_NAME
        run.font.size = Pt(11)
        run.font.bold = True
        
        # Add shading to header
        shading = OxmlElement('w:shd')
        shading.set(qn('w:fill'), '003366')
        cell._tc.get_or_add_tcPr().append(shading)
        run.font.color.rgb = RGBColor(255, 255, 255)
    
    # Add data rows
    for row_idx, row_data in enumerate(data):
        row = table.rows[row_idx + 1]
        for col_idx, cell_text in enumerate(row_data):
            cell = row.cells[col_idx]
            cell.text = str(cell_text)
            
            # Format cell
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if para.runs:
                run = para.runs[0]
                run.font.name = FONT_NAME
                run.font.size = Pt(10)
    
    # Add spacing after table
    doc.add_paragraph()
    
    return table


def add_page_break(doc):
    """
    Adds a page break to the document.
    """
    doc.add_page_break()


def add_horizontal_line(doc):
    """
    Adds a horizontal line separator.
    """
    para = doc.add_paragraph()
    para.paragraph_format.space_before = Pt(6)
    para.paragraph_format.space_after = Pt(6)
    
    # Add bottom border to paragraph
    pPr = para._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '6')
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), '003366')
    pBdr.append(bottom)
    pPr.append(pBdr)
    
    return para


def add_specification_item(doc, label, value, unit=""):
    """
    Adds a formatted specification item (label: value unit).
    """
    para = doc.add_paragraph()
    
    # Label (bold)
    label_run = para.add_run(f"{label}: ")
    label_run.font.name = FONT_NAME
    label_run.font.size = BODY_FONT_SIZE
    label_run.bold = True
    
    # Value
    value_run = para.add_run(f"{value}")
    value_run.font.name = FONT_NAME
    value_run.font.size = BODY_FONT_SIZE
    
    # Unit (if provided)
    if unit:
        unit_run = para.add_run(f" {unit}")
        unit_run.font.name = FONT_NAME
        unit_run.font.size = BODY_FONT_SIZE
    
    para.paragraph_format.left_indent = Inches(0.25)
    para.paragraph_format.space_after = Pt(3)
    para.paragraph_format.line_spacing = 1.2
    
    return para


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def save_document(doc, filename):
    """
    Saves the document with the specified filename.
    """
    if not filename.endswith('.docx'):
        filename += '.docx'
    
    doc.save(filename)
    print(f"Document saved successfully: {filename}")
    return filename


def apply_font_to_paragraph(para, font_name=FONT_NAME, font_size=BODY_FONT_SIZE):
    """
    Applies consistent font formatting to all runs in a paragraph.
    """
    for run in para.runs:
        run.font.name = font_name
        run.font.size = font_size
        run._element.rPr.rFonts.set(qn('w:eastAsia'), font_name)


if __name__ == "__main__":
    # Test the styles module
    doc = create_document()
    add_title(doc, "Test Document")
    add_subtitle(doc, "Testing Styles Module")
    add_heading(doc, "1. Test Heading", level=1)
    add_paragraph(doc, "This is a test paragraph with justified alignment and 1.5 line spacing.")
    add_diagram_placeholder(doc, "Test Diagram")
    save_document(doc, "test_styles.docx")
    print("Styles module test completed successfully.")
