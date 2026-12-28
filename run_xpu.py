"""Run a fresh seed-42 experiment. Run in a separate folder from archived results."""
from pathlib import Path
import subprocess,sys,argparse
root=Path(__file__).resolve().parent
def run(i,*options):
    path,=(root/'scripts').glob('%02d_*.py'%i)
    cmd=[sys.executable,str(path),*options]
    print(subprocess.list2cmdline(cmd),flush=True)
    if not args.dry_run:subprocess.run(cmd,cwd=root,check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dry-run',action='store_true',help='Print the execution order without writing results.')
    args=p.parse_args()
    if not args.dry_run and (root/'results').exists():
        raise FileExistsError('Use a fresh project directory. To resume a partial run, execute only missing stages individually.')
    run(0)
    if not args.dry_run:
        import torch
        if not torch.xpu.is_available():raise SystemExit('Intel XPU not detected. Use scripts/replay.py for CPU verification.')
    run(1)
    run(2,'--seed','42')
    for category in ['carpet','grid','leather','tile','wood']:
        run(3,'--category',category,'--seed','42','--ablation','lbp_direction')
    run(4,'--seed','42','--category','all')
    run(5,'--seed','42')
    run(6,'--seed','42','--save-maps')
