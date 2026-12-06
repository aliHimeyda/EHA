import sys, os, uuid, json
repo = sys.argv[1]; sys.path.insert(0, repo); os.chdir(repo)
from pathlib import Path
from backend.api.config import Settings
from backend.api.contracts import CaptureSet, MediaFile
from backend.api.pipeline.team import create_team_pipeline
from backend.api.glb import parse_glb, head_node
job = Path(sys.argv[3]); out = Path(sys.argv[2])
service, builder = create_team_pipeline(Settings.from_env())
m = {'front':'front','right_45':'right_45','left_45':'left_45','right_90':'right_90','left_90':'left_90','below':'base'}
photos = {m[f.stem]: MediaFile(f.read_bytes(), 'image/jpeg') for f in job.iterdir() if f.stem in m}
b = service.reconstruct(CaptureSet(str(uuid.uuid5(uuid.NAMESPACE_URL, job.parent.name + '-direct')), photos))
glb = builder.build_glb(b); out.write_bytes(glb)
meta = head_node(parse_glb(glb))['extras']['eha_reconstruction']
print(json.dumps({k: meta['quality'].get(k) for k in ('display_mode','display_finish','texture_mode','triangle_counts')}, default=str))
