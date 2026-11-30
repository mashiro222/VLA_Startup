from pathlib import Path
import hashlib, html.parser, json, urllib.request, urllib.parse, zipfile, email.parser, time
ROOT=Path('/storage/scratch1/1/gliu386/VLA_Startup')
REPORT=ROOT/'reports/rss-official-default-reference-20261123'
OVERLAY=ROOT/'.runtime/reference_torchvision0201_cpu_20261123'
INDEX='https://download.pytorch.org/whl/cpu/torchvision/'
TARGET='torchvision-0.20.1+cpu-cp311-cp311-linux_x86_64.whl'
class Links(html.parser.HTMLParser):
 def __init__(self):super().__init__();self.links=[]
 def handle_starttag(self,tag,attrs):
  if tag=='a':self.links.extend(v for k,v in attrs if k=='href')
p=Links()
with urllib.request.urlopen(INDEX,timeout=120) as r:body=r.read();p.feed(body.decode())
found=[urllib.parse.urljoin(INDEX,h) for h in p.links if urllib.parse.unquote(urllib.parse.urlsplit(h).path.rsplit('/',1)[-1])==TARGET]
if len(found)!=1:raise ValueError(('Nonunique wheel',found))
url=found[0];expected=urllib.parse.parse_qs(urllib.parse.urlsplit(url).fragment)['sha256'][0]
if OVERLAY.exists():raise FileExistsError(OVERLAY)
OVERLAY.mkdir();wheel=REPORT/TARGET
with urllib.request.urlopen(url.split('#')[0],timeout=120) as r:payload=r.read();resolved=r.url
actual=hashlib.sha256(payload).hexdigest()
if actual!=expected:raise ValueError('Official wheel digest mismatch')
wheel.write_bytes(payload)
with zipfile.ZipFile(wheel) as z:
 for name in z.namelist():
  pth=Path(name)
  if pth.is_absolute() or '..' in pth.parts:raise ValueError('Invalid wheel member')
 metadata_name=next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))
 md=email.parser.BytesParser().parsebytes(z.read(metadata_name))
 if md['Version']!='0.20.1+cpu' or 'torch (==2.5.1)' not in md.get_all('Requires-Dist'):raise ValueError(dict(md))
 z.extractall(OVERLAY)
files=[{'path':str(p.relative_to(OVERLAY)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(OVERLAY.rglob('*')) if p.is_file()]
record={'time':time.time(),'compatibility_source':'https://pytorch.org/get-started/previous-versions/','index_url':INDEX,'wheel_url':url,'resolved_url':resolved,'wheel_path':str(wheel),'wheel_bytes':len(payload),'wheel_sha256':actual,'official_index_sha256':expected,'index_html_sha256':hashlib.sha256(body).hexdigest(),'overlay':str(OVERLAY),'version':md['Version'],'requires_dist':md.get_all('Requires-Dist'),'files':files,'existing_environment_changes':False,'dependency_resolution':False}
(REPORT/'torchvision-overlay.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:v for k,v in record.items() if k!='files'},indent=2),flush=True)
