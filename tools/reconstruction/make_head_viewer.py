"""Fotoğraflardan VGGT-Ω nokta bulutu üretir ve döndürülebilir tek dosya HTML + PLY yazar.

Çalıştırma (Windows host, repo kökünde):
    .venv\\Scripts\\python.exe tools\\reconstruction\\make_head_viewer.py --dir <foto_klasoru> --out out\\kisi1

Klasördeki dosyalar: front, right_45, left_45 zorunlu; right_90, left_90 isteğe bağlı (.jpg/.jpeg/.png).
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo kökü

from backend.contracts import PHOTO_SLOT_ORDER, CaptureSet, MediaFile, PipelineError  # noqa: E402
from backend.reconstruction.config import ReconstructionConfig  # noqa: E402
from backend.reconstruction.service import VggtOmegaService  # noqa: E402

CONTENT_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def find_photos(folder: Path) -> dict[str, MediaFile]:
    photos = {}
    for slot in PHOTO_SLOT_ORDER:
        for path in folder.iterdir():
            if path.stem.lower() == slot and path.suffix.lower() in CONTENT_TYPES:
                photos[slot] = MediaFile(path.read_bytes(), CONTENT_TYPES[path.suffix.lower()])
                break
    return photos


def collect_points(bundle, model_images: np.ndarray, conf_percentile: float, max_points: int):
    """Baş pikselleri (beyaz arka plan dışı) + güven filtresi. Renk model girdisinden."""
    positions, colors, view_ids = [], [], []
    for i, view in enumerate(bundle.views):
        rgb = model_images[i]
        head = ~np.all(rgb >= 250, axis=-1)
        finite = np.isfinite(view.world_points).all(axis=-1)
        conf = view.point_confidence
        threshold = np.percentile(conf[head & finite], conf_percentile) if (head & finite).any() else np.inf
        keep = head & finite & (conf >= threshold)
        positions.append(view.world_points[keep])
        colors.append(rgb[keep])
        view_ids.append(np.full(int(keep.sum()), i, dtype=np.uint8))
    positions = np.concatenate(positions).astype(np.float32)
    colors = np.concatenate(colors).astype(np.uint8)
    view_ids = np.concatenate(view_ids)
    if len(positions) > max_points:
        index = np.random.default_rng(0).choice(len(positions), max_points, replace=False)
        positions, colors, view_ids = positions[index], colors[index], view_ids[index]
    to_viewer = viewer_transform(bundle, positions)
    return to_viewer(positions), colors, view_ids


def viewer_transform(bundle, reference_points: np.ndarray):
    """Ön kameraya göre hizala: OpenCV (x sağ, y aşağı, z ileri) → görüntüleyici (y yukarı, kameraya doğru +z).
    Merkez ve ölçek ``reference_points``'ten bir kez hesaplanır; aynı dönüşüm mesh'e de uygulanır."""
    front_r = bundle.views[0].world_to_camera[:3, :3].astype(np.float64)
    front_t = bundle.views[0].world_to_camera[:3, 3].astype(np.float64)
    flip = np.array([1.0, -1.0, -1.0])
    ref = (reference_points.astype(np.float64) @ front_r.T + front_t) * flip
    center = np.median(ref, axis=0)
    scale = max(float(np.percentile(np.linalg.norm(ref - center, axis=1), 95)), 1e-6)

    def apply(points: np.ndarray) -> np.ndarray:
        return (((points.astype(np.float64) @ front_r.T + front_t) * flip - center) / scale).astype(np.float32)

    return apply


def write_ply(path: Path, positions: np.ndarray, colors: np.ndarray) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(positions)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode("ascii")
    record = np.empty(len(positions), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    record["p"], record["c"] = positions, colors
    path.write_bytes(header + record.tobytes())


HTML = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>VGGT-Ω baş nokta bulutu</title>
<style>
html,body{margin:0;height:100%;background:#111;color:#ddd;font:13px system-ui,sans-serif;overflow:hidden}
#panel{position:absolute;top:10px;left:10px;background:#000a;padding:10px 12px;border-radius:8px;max-width:340px}
#panel label{display:block;margin:6px 0}
button{background:#333;color:#eee;border:1px solid #555;border-radius:5px;padding:4px 8px;cursor:pointer;margin:2px}
</style></head><body>
<div id="panel">
<b>VGGT-Ω-1B-512 · __VERSION__ · __RID__</b><br>
__NPOINTS__ nokta · __NTRI__ üçgen · görünümler: __SLOTS__<br>
Sürükle: döndür · tekerlek: yakınlaş · sağ tık: kaydır
<label>Nokta boyutu <input id="size" type="range" min="1" max="10" value="3"></label>
<label><input id="byview" type="checkbox"> __VIEWCOLORLABEL__</label>
<label><input id="spin" type="checkbox"> Kendi kendine dön</label>
<div id="modes"><button data-m="points">Noktalar</button><button data-m="mesh">Yüzey</button><button data-m="shaded">Gölgeli yüzey</button></div>
<div><button data-v="front">Ön</button><button data-v="right">Kişinin sağı</button>
<button data-v="left">Kişinin solu</button><button data-v="top">Üst</button><button data-v="base">Alt</button>__REARBUTTON____NOSEBUTTON__</div>
<div id="legend"></div>
</div>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.170.0/build/three.module.js",
"three/addons/":"https://unpkg.com/three@0.170.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
const b64=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const pos=new Float32Array(b64("__POS__").buffer), rgb=b64("__RGB__"), vid=b64("__VID__");
const slots=__SLOTJSON__, palette=[[1,1,1],[1,.3,.3],[.3,.6,1],[1,.8,.2],[.4,1,.4],[1,.4,1],[.4,1,1],[1,.6,.3],[.7,.5,1],[.6,.6,.6],[.2,.8,.6]];
const renderer=new THREE.WebGLRenderer({antialias:true}); renderer.setPixelRatio(devicePixelRatio);
renderer.setSize(innerWidth,innerHeight); document.body.appendChild(renderer.domElement);
const scene=new THREE.Scene(), camera=new THREE.PerspectiveCamera(35,innerWidth/innerHeight,.01,100);
camera.position.set(0,0,4.2);
const controls=new OrbitControls(camera,renderer.domElement); controls.enableDamping=true;
const geo=new THREE.BufferGeometry(); geo.setAttribute("position",new THREE.BufferAttribute(pos,3));
const natural=new Float32Array(rgb.length), byView=new Float32Array(rgb.length);
for(let i=0;i<rgb.length;i++) natural[i]=rgb[i]/255;
for(let i=0;i<vid.length;i++){const c=palette[vid[i]%11]; byView.set(c,3*i);}
const colorAttr=new THREE.BufferAttribute(natural.slice(),3); geo.setAttribute("color",colorAttr);
const mat=new THREE.PointsMaterial({size:3,sizeAttenuation:false,vertexColors:true});
if(__ROUNDPOINTS__){
  const side=32, pixels=new Uint8Array(side*side*4);
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const edge=side*.47-Math.hypot(x+.5-side/2,y+.5-side/2);
    const opacity=Math.round(255*THREE.MathUtils.clamp(edge+.5,0,1));
    pixels.set([opacity,opacity,opacity,255],4*(y*side+x));
  }
  const disc=new THREE.DataTexture(pixels,side,side);
  disc.magFilter=disc.minFilter=THREE.LinearFilter; disc.needsUpdate=true;
  mat.alphaMap=disc; mat.alphaTest=.45;
}
const cloud=new THREE.Points(geo,mat); scene.add(cloud);
const mv=new Float32Array(b64("__MV__").buffer), mf=new Uint32Array(b64("__MF__").buffer), mc=b64("__MC__");
let surface=null;
if(mf.length){
  const mg=new THREE.BufferGeometry(); mg.setAttribute("position",new THREE.BufferAttribute(mv,3));
  const mcol=new Float32Array(mc.length); for(let i=0;i<mc.length;i++) mcol[i]=mc[i]/255;
  mg.setAttribute("color",new THREE.BufferAttribute(mcol,3)); mg.setIndex(new THREE.BufferAttribute(mf,1));
  mg.computeVertexNormals();
  const faceSide=__FRONTSIDE__?THREE.FrontSide:THREE.DoubleSide;
  const colored=new THREE.MeshBasicMaterial({vertexColors:true,side:faceSide});
  const shaded=new THREE.MeshStandardMaterial({color:0xd9c2b0,roughness:.85,side:faceSide});
  surface=new THREE.Mesh(mg,colored); surface.visible=false; scene.add(surface);
  scene.add(new THREE.HemisphereLight(0xffffff,0x444444,1.2)); const key=new THREE.DirectionalLight(0xffffff,1.6);
  camera.add(key); key.position.set(1,1,2); scene.add(camera);
  surface.userData={colored,shaded};
}
const setMode=m=>{cloud.visible=(m==="points"||!surface); if(surface){surface.visible=!cloud.visible;
  surface.material=m==="shaded"?surface.userData.shaded:surface.userData.colored;}};
document.querySelectorAll("button[data-m]").forEach(b=>b.onclick=()=>setMode(b.dataset.m));
if(!surface) document.getElementById("modes").style.display="none"; else setMode("mesh");
let pointSize=+document.getElementById("size").value;
document.getElementById("size").oninput=e=>{pointSize=+e.target.value;mat.size=pointSize};
document.getElementById("byview").onchange=e=>{colorAttr.array.set(e.target.checked?byView:natural);colorAttr.needsUpdate=true};
document.getElementById("spin").onchange=e=>controls.autoRotate=e.target.checked;
document.getElementById("legend").innerHTML=slots.map((s,i)=>`<span style="color:rgb(${palette[i%11].map(v=>v*255)})">■ ${s}</span>`).join(" ");
const views={front:[0,0,4.2],right:[-4.2,0,0],left:[4.2,0,0],rear:[0,0,-4.2],top:[0,4.2,.01],base:[0,-4.2,.01]};
const nose=__NOSEFOCUS__;
document.querySelectorAll("button[data-v]").forEach(b=>b.onclick=()=>{
  if(b.dataset.v==="nose-base" && nose){
    controls.target.set(...nose);
    camera.position.set(nose[0],nose[1]-1.00,nose[2]+1.36);
  } else {
    camera.position.set(...views[b.dataset.v]);controls.target.set(0,0,0);
  }
  controls.update();
});
addEventListener("resize",()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight)});
renderer.setAnimationLoop(()=>{
  controls.update();
  if(__SURFACEPOINTS__ && cloud.visible){
    const distance=camera.position.distanceTo(controls.target);
    const size=pointSize*THREE.MathUtils.clamp(4.2/Math.max(distance,.2),.65,2.8);
    mat.size=__ROUNDPOINTS__?Math.min(size,13):size;
  }
  renderer.render(scene,camera);
});
</script></body></html>
"""


def write_mesh_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    vrec = np.empty(len(vertices), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    vrec["p"], vrec["c"] = vertices, colors
    frec = np.empty(len(faces), dtype=[("n", "u1"), ("i", "<i4", 3)])
    frec["n"], frec["i"] = 3, faces
    path.write_bytes(header + vrec.tobytes() + frec.tobytes())


def write_html(path: Path, rid: str, positions, colors, view_ids, slots, mesh=None, version="v2", *,
               nose_focus=None) -> None:
    mesh_v, mesh_f, mesh_c = mesh if mesh is not None else (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32),
                                                             np.zeros((0, 3), np.uint8))
    html = (HTML.replace("__RID__", rid[:8]).replace("__VERSION__", version)
            .replace("__NOSEFOCUS__", json.dumps(nose_focus))
            .replace("__NOSEBUTTON__", '<button data-v="nose-base">Burun altı</button>' if nose_focus else "")
            .replace("__REARBUTTON__", '<button data-v="rear">Arka</button>' if version in ("v12", "v13", "v14", "v15") else "")
            .replace("__SURFACEPOINTS__", json.dumps(version in ("v10", "v11", "v12", "v13", "v14", "v15")))
            .replace("__FRONTSIDE__", json.dumps(version in ("v13", "v14", "v15")))
            .replace("__ROUNDPOINTS__", json.dumps(version in ("v14", "v15")))
            .replace("__VIEWCOLORLABEL__", "En yakın kaynak görünüme göre renklendir" if version in ("v10", "v11", "v12", "v13", "v14", "v15")
                     else "Görünüme göre renklendir")
            .replace("__NPOINTS__", f"{len(positions):,}").replace("__NTRI__", f"{len(mesh_f):,}")
            .replace("__MV__", base64.b64encode(np.ascontiguousarray(mesh_v, np.float32).tobytes()).decode())
            .replace("__MF__", base64.b64encode(np.ascontiguousarray(mesh_f, np.uint32).tobytes()).decode())
            .replace("__MC__", base64.b64encode(np.ascontiguousarray(mesh_c, np.uint8).tobytes()).decode())
            .replace("__SLOTS__", ", ".join(slots)).replace("__SLOTJSON__", json.dumps(slots))
            .replace("__POS__", base64.b64encode(positions.tobytes()).decode())
            .replace("__RGB__", base64.b64encode(colors.tobytes()).decode())
            .replace("__VID__", base64.b64encode(view_ids.tobytes()).decode()))
    path.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--background", choices=["white", "keep"], default="white")
    parser.add_argument("--conf-percentile", type=float, default=20.0)
    parser.add_argument("--max-points", type=int, default=500_000)
    parser.add_argument("--version", choices=["v2", "v3", "v4"], default="v4",
                        help="v2: görünüm başına ham noktalar; v3: kenar temizleme + güvene göre seçim + renk eşitleme + yüzey; "
                             "v4: v3 + ön/45° görünümlerde dar yüz kırpması + profil silüetiyle burun ölçümü")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    photos = find_photos(args.dir)
    print("bulunan fotoğraflar:", list(photos))
    service = VggtOmegaService(ReconstructionConfig(background_mode=args.background))
    rid = str(uuid.uuid4())
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        bundle = service.reconstruct(CaptureSet(rid, photos))
    except PipelineError as error:
        print(json.dumps({"error": {"code": error.code, "message": error.message, "field": error.field},
                          "diagnostics": vars(service.last_diagnostics)}, ensure_ascii=False, indent=2, default=str))
        return 1

    mesh = None
    if args.version in ("v3", "v4"):
        from backend.reconstruction.fusion import FusionConfig, fuse_head

        detail = None
        if args.version == "v4":
            main_images = service.last_model_images
            result = service.reconstruct_face_detail(CaptureSet(rid, photos), bundle)
            service.last_model_images = main_images
            detail = result[:2] if result is not None else None
            print("ayrıntı geçişi:", json.dumps(service.last_diagnostics.face_detail, ensure_ascii=False))
        fused = fuse_head(bundle, service.last_model_images, FusionConfig(conf_percentile=args.conf_percentile),
                          segment_categories=service._segmenter.segment_categories if args.version == "v4" else None,
                          detail=detail)
        to_viewer = viewer_transform(bundle, fused.points)
        positions, colors, view_ids = to_viewer(fused.points), fused.colors, fused.view_ids
        if fused.mesh_vertices is not None and len(fused.mesh_faces):
            mesh = (to_viewer(fused.mesh_vertices), fused.mesh_faces, fused.mesh_colors)
            write_mesh_ply(args.out / "head_mesh.ply", *mesh)
        (args.out / "fusion_stats.json").write_text(json.dumps(fused.stats, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    else:
        positions, colors, view_ids = collect_points(bundle, service.last_model_images, args.conf_percentile,
                                                     args.max_points)
    slots = fused.stats["view_slots"] if args.version in ("v3", "v4") else [view.slot for view in bundle.views]
    from PIL import Image

    Image.fromarray(np.concatenate(list(service.last_model_images), axis=1)).save(args.out / "model_inputs.jpg")
    write_html(args.out / "head_360.html", rid, positions, colors, view_ids, slots, mesh, args.version)
    write_ply(args.out / "head_points.ply", positions, colors)
    (args.out / "diagnostics.json").write_text(
        json.dumps(vars(service.last_diagnostics), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(vars(service.last_diagnostics), ensure_ascii=False, indent=2, default=str))
    print(f"{len(positions):,} nokta → {(args.out / 'head_360.html').resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
