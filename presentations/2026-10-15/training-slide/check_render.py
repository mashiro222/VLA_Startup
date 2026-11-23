"""Verify one rendered English slide and export its preview."""
from pathlib import Path
import json
import re
import unicodedata
import pymupdf
from pptx import Presentation

root = Path(__file__).resolve().parent
prs = Presentation(root / 'Training_pi05_EN.pptx')
doc = pymupdf.open(root / 'Training_pi05_EN.pdf')
assert len(prs.slides) == len(doc) == 1

def normalize(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).replace('\u00ad', '')

paragraphs = []
for shape in prs.slides[0].shapes:
    if shape.has_text_frame:
        paragraphs.extend(p.text for p in shape.text_frame.paragraphs if p.text)
    if shape.has_table:
        for row in shape.table.rows:
            for cell in row.cells:
                paragraphs.extend(p.text for p in cell.text_frame.paragraphs if p.text)

rendered = doc[0].get_text()
assert not re.search('[\u3400-\u9fff]', rendered)
missing = [p for p in paragraphs if normalize(p) not in normalize(rendered)]
result = {'slides': 1, 'all_visible_text_english': True,
          'missing_rendered_paragraphs': missing, 'render_engine': 'LibreOffice 25.2.7.2'}
(root / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(root / 'Training_pi05_EN.png')
print(json.dumps(result, indent=2))
assert not missing, missing
