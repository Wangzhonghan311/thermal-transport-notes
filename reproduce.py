"""Run all computations, or select one paper by its directory name."""
from pathlib import Path
import os,sys,json,subprocess,hashlib,concurrent.futures
base=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',
         OMP_NUM_THREADS='1',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
if not __debug__ or env.get('PYTHONOPTIMIZE'):
    raise SystemExit('Run with assertions enabled')
if (base/'SHA256SUMS').is_file():
    for line in (base/'SHA256SUMS').read_text().splitlines():
        digest,relpath=line.split('  ',1)
        if hashlib.sha256((base/relpath).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Hash mismatch for '+relpath)
papers={p.parent.parent.name:p.parent for p in base.glob('*/checks/run.json')}
def check(name):
    d=papers[name]
    files=json.loads((d/'run.json').read_text(encoding='utf-8'))
    for f in files:
        result=subprocess.run([sys.executable,'-B',f],cwd=d,env=env,stdout=subprocess.PIPE,check=True)
        saved=(d/Path(f).with_suffix('.out')).read_bytes()
        if saved!=result.stdout:
            out=base/'rerun'/name
            out.mkdir(exist_ok=True,parents=True)
            (out/Path(f).with_suffix('.out')).write_bytes(result.stdout)
            print(name,f,'output differs, inspect rerun directory (floating point may vary)')
        else:print(name,f,'matched',flush=True)
    return len(files)
if __name__=='__main__':
    names=sys.argv[1:] or sorted(papers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as e:
        print(sum(e.map(check,names)),'calculations completed')
