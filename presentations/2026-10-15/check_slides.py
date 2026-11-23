"""Render all PDF pages and check slide text for truncation and non-English remnants."""
from pathlib import Path
import json
import re
import unicodedata
import fitz
from PIL import Image, ImageDraw, ImageOps
from pptx import Presentation

ROOT = Path(__file__).resolve().parent
PDF = ROOT / 'Startup_1015_completed_EN.pdf'
PPTX = ROOT / 'Startup_1015_completed_EN.pptx'
PREVIEWS = ROOT / 'previews'
PREVIEWS.mkdir(exist_ok=True)
doc=fitz.open(PDF)
prs=Presentation(PPTX)
assert len(doc) == len(prs.slides) == 18
def normalized(s):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC',s)).replace('\u00ad','')
missing=[]
for i,(slide,page) in enumerate(zip(prs.slides,doc),1):
    pdftext=page.get_text()
    assert not re.search('[\u3400-\u9fff]', pdftext), i
    paragraphs=[]
    for sh in slide.shapes:
        if sh.has_text_frame:
            paragraphs.extend(p.text for p in sh.text_frame.paragraphs if p.text)
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells:
                    paragraphs.extend(p.text for p in cell.text_frame.paragraphs if p.text)
    for para in paragraphs:
        if normalized(para) not in normalized(pdftext):
            missing.append({'slide':i,'text':para})
    pix=page.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False)
    pix.save(PREVIEWS/f'slide-{i:02}.png')
for start in (0,9):
    canvas=Image.new('RGB',(1800,3*364),'#dadde0')
    for j in range(9):
        i=start+j+1
        thumb=ImageOps.contain(Image.open(PREVIEWS/f'slide-{i:02}.png'),(590,332))
        x=(j%3)*600; y=(j//3)*364
        canvas.paste(thumb,(x+5,y+25))
        ImageDraw.Draw(canvas).text((x+8,y+6),f'{i:02}',fill='#003057')
    canvas.save(PREVIEWS/f'contact-{start//9+1}.jpg',quality=92)
notes=json.loads((ROOT/'slide-notes.json').read_text())
notes_text='ENGLISH SPEAKER NOTES\nStartup Experiments | Guorui Liu | October 15, 2026\n'
for row in notes:
    notes_text+=f"\n\n{row['slide']:02}. {row['title']}\n"+'='*65+'\n'+row['notes']+'\n\nSources:\n'+'\n'.join(row['sources'])
(ROOT/'Speaker_notes_EN.txt').write_text(notes_text+'\n')
result={'slides':len(doc),'all_visible_text_english':True,'missing_rendered_paragraphs':missing,'render_engine':'LibreOffice 25.2.7.2','rendered_pages':len(doc)}
(ROOT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
