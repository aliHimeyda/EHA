"""Local-only GLB comparison with bundled Three.js; no upload or CDN required."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import mimetypes
import json

ROOT=Path(__file__).resolve().parents[2]
HTML='''<!doctype html><html lang="tr"><meta charset="utf-8"><title>EHA · V20 / FLAME</title>
<style>body{margin:0;background:#15191f;color:#f3f5f7;font:14px system-ui;overflow:hidden}canvas{display:block}
#panel{position:absolute;top:16px;left:16px;background:#202630ed;padding:16px;border-radius:12px;max-width:370px}
button,a{display:inline-block;background:#3b4657;border:0;color:white;border-radius:6px;padding:9px;margin:3px;cursor:pointer;text-decoration:none}
button.active{background:#1666c5}small{display:block;color:#bdc9d9;margin:9px 0;line-height:1.5}#status{margin:8px 0}
summary{cursor:pointer;margin-top:8px}@media(max-width:700px){#panel{position:relative;top:0;left:0;max-width:none;padding:10px;border-radius:0}}</style>
<div id="panel"><b>V20 / FLAME — aynı kamera ile karşılaştırma</b><details><summary>Görünüm ve indirme</summary><p>
<button id="raw">V20 tek başına</button><button id="combined" class="active">V20 + FLAME</button><button id="photo">Fotoğraf renkleri · deneme</button><button id="textured" hidden>Fotoğraf dokusu</button><button id="alternative" hidden>Diğer aday</button></p>
<button data-view="front">Ön</button><button data-view="right">Sağ</button><button data-view="left">Sol</button>
<button data-view="base">Burun altı</button><button data-view="rear">Arka</button><br>
<label><input id="shade" type="checkbox">Işık ve gölge</label>
<small>Sürükle: döndür · Tekerlek: yakınlaştır · Sağ tuş: kaydır.<br>
Kafa oranları ve doğal asimetri korunur. FLAME desteği tahminidir. Fotoğrafla birebir doğruluk doğrulanmadı.</small>
<a id="download" href="/models/combined" download="EHA_V20_FLAME.glb">Görünen GLB’yi indir</a>
<div id="status">Modeller yükleniyor…</div></details></div>
<script type="importmap">{"imports":{"three":"/vendor/build/three.module.js","three/addons/":"/vendor/examples/jsm/"}}</script>
<script type="module">
import * as T from 'three';import{OrbitControls}from'three/addons/controls/OrbitControls.js';
import{GLTFLoader}from'three/addons/loaders/GLTFLoader.js';
const renderer=new T.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.setSize(innerWidth,innerHeight);renderer.outputColorSpace=T.SRGBColorSpace;document.body.append(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color('#15191f');
const camera=new T.PerspectiveCamera(35,innerWidth/innerHeight,.001,100);const controls=new OrbitControls(camera,renderer.domElement);
controls.enableDamping=true;scene.add(new T.HemisphereLight(0xffffff,0x79889c,2));
const light=new T.DirectionalLight(0xffffff,2);light.position.set(1,2,3);scene.add(light);
const loader=new GLTFLoader();const models={};const routes=MODEL_ROUTES;let target=new T.Vector3(),radius=.25,active=routes.textured?'textured':'combined';
function materialize(root){root.traverse(m=>{if(m.userData.eha_edit_proxy){m.visible=false;return;}if(!m.isMesh)return;const old=m.material;
if(old.map)old.map.anisotropy=8;
m.userData.lit=old;m.userData.photo=new T.MeshBasicMaterial({map:old.map||null,vertexColors:!!m.geometry.attributes.color,
color:old.color||0xffffff,side:T.DoubleSide});m.material=m.userData.photo;});}
function setView(v){const d={front:[0,0,1],right:[1,0,0],left:[-1,0,0],base:[0,-.75,1],rear:[0,0,-1]}[v];
camera.position.copy(target).add(new T.Vector3(...d).normalize().multiplyScalar(radius*3.4));controls.target.copy(target);controls.update();}
function select(k){active=k;Object.entries(models).forEach(([name,m])=>m.visible=name===k);
document.querySelectorAll('#raw,#combined,#photo,#textured,#alternative').forEach(b=>b.classList.toggle('active',b.id===k));
document.querySelector('#download').href=routes[k];document.querySelector('#download').download='EHA_V20_'+k+'.glb';}
try{for(const [name,url]of Object.entries(routes)){
const gltf=await loader.loadAsync(url);models[name]=gltf.scene;materialize(gltf.scene);scene.add(gltf.scene);}
const bounds=new T.Box3().setFromObject(models.raw);bounds.getCenter(target);radius=bounds.getSize(new T.Vector3()).length()/2;
document.querySelector('#textured').hidden=!models.textured;
document.querySelector('#alternative').hidden=!models.alternative;
setView('front');select(active);document.querySelector('#status').textContent='Hazır · Aynı kamera ile karşılaştırma';
}catch(e){document.querySelector('#status').textContent='Yükleme hatası: '+e.message;console.error(e);}
document.querySelector('#raw').onclick=()=>select('raw');document.querySelector('#combined').onclick=()=>select('combined');
document.querySelector('#photo').onclick=()=>select('photo');
document.querySelector('#textured').onclick=()=>select('textured');
document.querySelector('#alternative').onclick=()=>select('alternative');
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>setView(b.dataset.view));
document.querySelector('#shade').onchange=e=>Object.values(models).forEach(root=>root.traverse(m=>{
if(m.isMesh)m.material=e.target.checked?m.userData.lit:m.userData.photo;}));
function resize(){const h=innerHeight-(innerWidth<700?document.querySelector('#panel').offsetHeight:0);
camera.aspect=innerWidth/Math.max(h,100);camera.updateProjectionMatrix();renderer.setSize(innerWidth,Math.max(h,100));}
addEventListener('resize',resize);document.querySelector('details').addEventListener('toggle',resize);resize();
renderer.setAnimationLoop(()=>{controls.update();renderer.render(scene,camera);});
</script></html>'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison',type=Path,required=True);p.add_argument('--port',type=int,default=8877)
    p.add_argument('--textured',type=Path)
    p.add_argument('--alternative',type=Path)
    args=p.parse_args()
    models={'/models/raw':args.comparison/'V20_aligned_preserved.glb',
            '/models/combined':args.comparison/'EHA_V20_FLAME_DetailComposite.glb',
            '/models/photo':args.comparison/'EHA_V20_FLAME_PhotoColor.glb'}
    if args.textured:models['/models/textured']=args.textured
    if args.alternative:models['/models/alternative']=args.alternative
    vendor=(ROOT/'frontend/node_modules/three').resolve()
    for path in models.values():
        if not path.is_file():raise FileNotFoundError(path)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            route=self.path.split('?',1)[0]
            if route=='/':
                routes={key.rsplit('/',1)[1]:key for key in models}
                data=HTML.replace('MODEL_ROUTES',json.dumps(routes)).encode();mime='text/html; charset=utf-8'
            elif route=='/editor-check':data=(Path(__file__).with_name('editor_check.html')).read_bytes();mime='text/html; charset=utf-8'
            elif route in models:data=models[route].read_bytes();mime='model/gltf-binary'
            elif route.startswith('/vendor/'):
                path=(vendor/route[len('/vendor/'):]).resolve()
                if not path.is_relative_to(vendor) or not path.is_file():self.send_error(404);return
                data=path.read_bytes();mime=mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
                if path.suffix=='.js':mime='text/javascript'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
    print(f'http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
