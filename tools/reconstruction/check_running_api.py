"""Send local photographs to the running web API without loading another GPU model."""
import argparse
from pathlib import Path
import time
import json
import httpx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--photos',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--url',default='http://127.0.0.1:8000')
    p.add_argument('--skip-base',action='store_true')
    args = p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    files = {}
    for path in args.photos.iterdir():
        if path.suffix.lower() not in ('.png','.jpg','.jpeg'):continue
        slot = 'base' if path.stem == 'below' else path.stem
        if args.skip_base and slot == 'base':continue
        files[slot] = (path.name,path.read_bytes(),'image/png' if path.suffix.lower()=='.png' else 'image/jpeg')
    with httpx.Client(timeout=600,trust_env=False) as client:
        health = client.get(args.url+'/health').json()
        started = time.perf_counter()
        response = client.post(args.url+'/reconstructions',files=files)
    report = {'health':health,'status':response.status_code,'headers':dict(response.headers),
        'seconds':time.perf_counter()-started,'photos':list(files),'inference_reused':False}
    if response.status_code == 200:(args.output/'EHA_V20_Web.glb').write_bytes(response.content)
    else:report['error'] = response.text
    (args.output/'web_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    response.raise_for_status()


if __name__ == '__main__':main()
