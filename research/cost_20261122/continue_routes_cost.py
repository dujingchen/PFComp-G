"""Run the remaining fixed roster, then analyze; explicitly record any failure."""
from pathlib import Path
import datetime,json,subprocess,sys,traceback

HERE=Path(__file__).resolve().parent
OUT=Path('D:/PFComp-G/local_archive/routes_cost_20261123')

def state(status,**fields):
    (OUT/'run_state.json').write_text(json.dumps(dict(status=status,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**fields),indent=2),encoding='utf8')

def main():
    log=OUT/'continued_run.log'
    state('running',log=str(log))
    with log.open('a',encoding='utf8') as stream:
        code=subprocess.run([sys.executable,str(HERE/'run_routes_cost.py')],stdout=stream,stderr=subprocess.STDOUT).returncode
    if code:
        state('failed',exit_code=code,log=str(log),log_tail=log.read_text(encoding='utf8',errors='replace')[-4000:])
        raise SystemExit(code)
    state('analyzing',log=str(log))
    with log.open('a',encoding='utf8') as stream:
        code=subprocess.run([sys.executable,str(HERE/'analyze_routes_cost.py')],stdout=stream,stderr=subprocess.STDOUT).returncode
    state('complete' if code==0 else 'analysis_failed',exit_code=code,log=str(log))
    raise SystemExit(code)

if __name__=='__main__':main()
