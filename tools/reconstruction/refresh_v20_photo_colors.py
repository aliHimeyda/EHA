"""Fast original-photo color candidate. Never changes geometry or nasal colors."""
import argparse,pickle,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import open3d as o3d
import trimesh
from backend.reconstruction.face_analysis import MediaPipeHeadSegmenter
from backend.reconstruction.nose_silhouette import face_frame
from tools.reconstruction.bake_capture_texture import sample
from tools.reconstruction.assemble_head_hair import assemble,write_glb
from tools.reconstruction.compare_flame_v12 import save_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--v20',type=Path,required=True)
    p.add_argument('--comparison',type=Path,required=True);args=p.parse_args()
    source=np.load(args.v20/'surface_world.npz');v,f,c=source['vertices'],source['faces'],source['colors']
    with (args.v20/'vggt_bundle.pkl').open('rb') as stream:b=pickle.load(stream)
    frame=face_frame(b.views[0]);local=frame.to_face(v)/frame.interocular;tip=frame.tip/frame.interocular
    protected=((np.abs(local[:,0]-tip[0])<.48)&(local[:,1]>-.25)&(local[:,1]<tip[1]+.45)&(local[:,2]>tip[2]-.6))
    mesh=trimesh.Trimesh(v,f,process=False);normals=np.asarray(mesh.vertex_normals)
    ray=o3d.t.geometry.RaycastingScene();ray.add_triangles(o3d.core.Tensor(v),o3d.core.Tensor(f.astype(np.uint32)))
    segmenter=MediaPipeHeadSegmenter(ROOT/'models/selfie_multiclass_256x256.tflite')
    colors=c.copy();best=np.zeros(len(v));counts={}
    for view in b.views:
        R,t=view.world_to_camera[:,:3],view.world_to_camera[:,3];center=-R.T@t
        direction=center-v;distance=np.linalg.norm(direction,axis=1)
        facing=np.einsum('ij,ij->i',normals,direction/np.maximum(distance[:,None],1e-9))
        q=(v@R.T+t)@view.camera_k.T;uv=q[:,:2]/q[:,2:3]
        xy=np.c_[uv,np.ones(len(v))]@np.linalg.inv(view.original_to_model_px).T;xy=xy[:,:2]/xy[:,2:3]
        h,w=view.original_rgb.shape[:2]
        valid=(~protected)&(facing>.3)&(facing>best)&np.isfinite(xy).all(axis=1)&(xy[:,0]>1)&(xy[:,0]<w-2)&(xy[:,1]>1)&(xy[:,1]<h-2)
        ids=np.flatnonzero(valid)
        hit=ray.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(center,(len(ids),3)),v[ids]-center].astype(np.float32)))['t_hit'].numpy()
        ids=ids[np.isfinite(hit)&(np.abs(hit-1)*distance[ids]<.004)]
        cats=segmenter.segment_categories(view.original_rgb).astype(np.float32)
        labels=sample(cats,xy[ids])[:,0];ids=ids[np.isin(labels,[1,2,3])]
        colors[ids]=sample(view.original_rgb,xy[ids]).astype(np.uint8);best[ids]=facing[ids];counts[view.slot]=len(ids)
    segmenter.close()
    aligned=trimesh.load(args.comparison/'V20_aligned_preserved.glb',force='mesh',process=False)
    refreshed=trimesh.Trimesh(aligned.vertices,aligned.faces,vertex_colors=colors,process=False)
    photo=args.comparison/'V20_photo_color_candidate.glb'
    photo.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene({'V20ObservedSurface':refreshed}),include_normals=True))
    document,payload=assemble(photo,args.comparison/'FLAME_neck_posterior.glb',component_name='EstimatedFLAMEBacking')
    output=args.comparison/'EHA_V20_FLAME_PhotoColor.glb';write_glb(output,document,payload)
    assert np.array_equal(colors[protected],c[protected])
    assert np.array_equal(aligned.vertices,refreshed.vertices) and np.array_equal(aligned.faces,refreshed.faces)
    save_json(args.comparison/'photo_color_report.json',{'geometry_exact':True,'nasal_colors_exact':True,
        'protected_nasal_vertices':int(protected.sum()),'changed_color_vertices':int(np.any(colors!=c,axis=1).sum()),
        'source_views':counts,'candidate_glb':str(output),'quality_scope':'appearance candidate, not anatomical accuracy'})
    print(output)


if __name__=='__main__':main()
