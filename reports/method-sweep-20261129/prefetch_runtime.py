"""Read-only sequential prefetch of mapped policy libraries inside an allocation."""
import collections,json,os,pathlib,sys,time
if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Allocation required')
run=str(pathlib.Path(sys.argv[1]).resolve());pid=None
for p in pathlib.Path('/proc').glob('[0-9]*'):
    try:
        command=(p/'cmdline').read_bytes().split(b'\0')
        if b'cbf_dsrl.server' in command and run.encode() in command:pid=p;break
    except (PermissionError,FileNotFoundError,ProcessLookupError):pass
if pid is None:raise RuntimeError('No matching policy server')
sizes=collections.Counter()
for line in (pid/'maps').read_text().splitlines():
    row=line.split()
    if len(row)>=6 and row[-1].startswith('/storage/') and '.so' in row[-1]:
        a,b=row[0].split('-');sizes[row[-1]]+=int(b,16)-int(a,16)
start=time.monotonic();total=0
for path,size in sizes.most_common(16):
    if size<8*1024*1024:continue
    begin=time.monotonic();read=0
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(16*1024*1024),b''):read+=len(chunk)
    total+=read
    print(json.dumps({'file':path,'bytes':read,'seconds':time.monotonic()-begin}),flush=True)
print(json.dumps({'job':os.environ['SLURM_JOB_ID'],'prefetched_bytes':total,'elapsed_seconds':time.monotonic()-start}),flush=True)
