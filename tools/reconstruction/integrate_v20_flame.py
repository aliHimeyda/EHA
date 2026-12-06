"""Preserve V20 observed detail; use FLAME only as posterior/neck backing.

Exports both the canonical editable FLAME model and a detailed display composite.
The composite has V20 topology and must not be advertised as a FLAME nose rig.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pickle
import sys
import hashlib
import json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import trimesh
import open3d as o3d
from scipy.spatial import cKDTree
from backend.reconstruction.face_analysis import MediaPipeFaceAnalyzer, profile_from_segmentation, MediaPipeHeadSegmenter
from backend.reconstruction.service import VggtOmegaService, ReconstructionDiagnostics
from backend.reconstruction.config import ReconstructionConfig
from backend.head_builder.builder import HeadBuilder
from backend.head_builder.config import HeadBuilderConfig
from tools.reconstruction.build_full_head import head_arrays, neck_base_cap
from tools.reconstruction.assemble_head_hair import read_glb,write_glb,accessor_array,append_array,assemble
from tools.reconstruction.compare_flame_v12 import save_json,digest,geometry_report


def support_face_mask(vertices,faces):
    center=vertices[faces].mean(axis=1)
    tip=vertices[3564]
    nose=((np.abs(center[:,0]-tip[0])<.04)&(center[:,1]>tip[1]-.04)
          &(center[:,1]<tip[1]+.06)&(center[:,2]>tip[2]-.04))
    return ~nose


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v20',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    result=json.loads((args.v20/'result.json').read_text(encoding='utf-8'))
    if not result.get('ok') or result.get('version')!='v20':raise ValueError('A successful V20 run is required')
    with (args.v20/'vggt_bundle.pkl').open('rb') as f:bundle=pickle.load(f)
    analyzer=MediaPipeFaceAnalyzer(ROOT/'models/face_landmarker.task')
    segmenter=MediaPipeHeadSegmenter(ROOT/'models/selfie_multiclass_256x256.tflite')
    prepared=[]
    for v in bundle.views:
        face=analyzer.analyze(v.original_rgb)
        if face is None:face=profile_from_segmentation(v.original_rgb,segmenter.segment_categories(v.original_rgb))
        if face is None:raise ValueError('Unusable source view '+v.slot)
        prepared.append(SimpleNamespace(slot=v.slot,face=face))
    adapter=object.__new__(VggtOmegaService);adapter.config=ReconstructionConfig()
    diagnostics=ReconstructionDiagnostics(reconstruction_id=bundle.reconstruction_id)
    diagnostics.per_view={v.slot:{} for v in bundle.views}
    adapted=adapter._adapt_flame_landmarks(bundle,prepared,diagnostics)
    workspace=ROOT.parent
    cfg=HeadBuilderConfig(model_path=workspace/'models/flame/FLAME2023Open/flame2023_Open.pkl',
        embedding_path=workspace/'models/flame/mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz',
        uv_atlas_path=workspace/'results/flame/28_uv_atlas/flame_uv_atlas.npz')
    builder=HeadBuilder(cfg)
    built=builder.build_with_report(adapted)
    canonical=args.output/'FLAME_canonical_editable.glb';canonical.write_bytes(built.glb_bytes)
    save_json(args.output/'flame_report.json',built.report)
    doc,binary,head,faces=head_arrays(canonical)
    fit=builder.fitter.realign_geometry(builder.fitter.fit(adapted),head,adapted)
    alignment=next(v.transform for v in fit.views if v.view.slot=='front')
    source=np.load(args.v20/'surface_world.npz')
    observed=alignment.inverse(source['vertices']).astype(np.float32)
    mesh=trimesh.Trimesh(observed,source['faces'],vertex_colors=source['colors'],process=False)
    mesh.metadata.update(role='V20 observed detail; nose topology preserved',scale_source='FLAME template estimate')
    surface=args.output/'V20_aligned_preserved.glb'
    surface.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene({'V20ObservedSurface':mesh}),include_normals=True))
    # A cropped backing leaves a gap below the measured chin. Keep the full
    # FLAME support, but recess its observed region under the immutable V20
    # surface. Only this hidden estimated backing is adjusted.
    ray=o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(observed),o3d.core.Tensor(source['faces'].astype(np.uint32)))
    closest=ray.compute_closest_points(o3d.core.Tensor(head.astype(np.float32)))
    q=closest['points'].numpy()
    triangle=closest['primitive_ids'].numpy()
    bary2=closest['primitive_uvs'].numpy();bary=np.c_[1-bary2.sum(axis=1),bary2]
    normal=np.einsum('ni,nij->nj',bary,np.asarray(mesh.vertex_normals)[source['faces'][triangle]])
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-9)
    distance=np.linalg.norm(head-q,axis=1)
    # Fit the estimated skull to this person's V20 envelope, not vice versa.
    # Blend toward the neck smoothly instead of retaining a generic exposed
    # posterior skull or creating a hard displacement cutoff at the jaw.
    blend=np.clip((head[:,1]+.13)/.045,0,1)
    supported=blend>0
    support=head+(q-.003*normal-head)*blend[:,None]
    cheek=(np.abs(observed[:,0])>.025)&(observed[:,1]>-.065)&(observed[:,1]<.025)&(observed[:,2]>.005)
    skin=np.median(source['colors'][cheek],axis=0).astype(np.uint8)
    # Never put a FLAME patch behind reconstructed nostril cavities.
    support_faces=faces[support_face_mask(head,faces)]
    backing_mesh=trimesh.Trimesh(support,support_faces,vertex_colors=np.tile(skin,(len(support),1)),process=False)
    backing_mesh.metadata.update(role='estimated recessed FLAME completion; not measured anatomy')
    backing=args.output/'FLAME_neck_posterior.glb'
    backing.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(backing_mesh),include_normals=True))
    combined,data=assemble(surface,backing,component_name='EstimatedFLAMEBacking')
    final=args.output/'EHA_V20_FLAME_DetailComposite.glb';write_glb(final,combined,data)
    # Verify the reloaded primary mesh, rather than relying on the in-memory input.
    reloaded=trimesh.load(final,force='scene',process=False)
    m=reloaded.geometry['V20ObservedSurface']
    assert np.array_equal(m.faces,source['faces'])
    error=np.max(np.linalg.norm(alignment.apply(m.vertices)-source['vertices'],axis=1))
    assert error<1e-6,'Observed geometry was modified by assembly'
    assert np.array_equal(m.visual.vertex_colors[:,:3],source['colors'][:,:3])
    report={'primary_glb':str(final),'canonical_editable_glb':str(canonical),
        'v20_world_sha256':digest(args.v20/'surface_world.npz'),'v20_commit':'13ef3d5',
        'v20_vertices_preserved':len(m.vertices),'v20_faces_preserved':len(m.faces),
        'max_roundtrip_error_world_units':float(error),'v20_colors_exact':True,
        'nose_replaced_by_flame':False,'display_composite_rig_compatible':False,
        'canonical_flame_rig_compatible':True,'flame_support_faces':len(support_faces),
        'estimated_support_vertices_recessed':int(supported.sum()),
        'v20_metrics':result,'source_geometry':geometry_report(observed,source['faces']),
        'limitations':['posterior and neck use FLAME prior, not measured posterior anatomy',
                       'photographic equivalence not established; input consistency is not ground truth',
                       'display detail and canonical editable topology are separate exports']}
    save_json(args.output/'integration_report.json',report)
    analyzer.close();segmenter.close();print(final,flush=True)


if __name__=='__main__':main()
