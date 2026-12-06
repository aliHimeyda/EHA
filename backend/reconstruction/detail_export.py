"""V20 appearance plus a genuine canonical FLAME editing proxy in one GLB."""
from copy import deepcopy
import numpy as np
import open3d as o3d
import trimesh
from backend.api.glb import parse_glb, serialize_glb, GlbDocument, head_node, nose_editor_metadata
from .photo_materials import photo_scene
from .v20 import SURFACE_VERSION, SURFACE_REVISION


def accessor(doc, index):
    a = doc.gltf['accessors'][index]; v = doc.gltf['bufferViews'][a['bufferView']]
    if 'byteStride' in v or 'sparse' in a:raise ValueError('Packed accessors required')
    width = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
    dtype = {5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']]
    return np.frombuffer(doc.binary, dtype=dtype, count=a['count']*width,
        offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,width).copy()


def _append(doc, binary, array):
    array = np.ascontiguousarray(array, dtype='<f4')
    binary.extend(b'\0'*(-len(binary)%4)); offset = len(binary); binary.extend(array.tobytes())
    view = len(doc['bufferViews']); doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':array.nbytes,'target':34962})
    idx = len(doc['accessors']); doc['accessors'].append({'bufferView':view,'componentType':5126,'count':len(array),'type':'VEC3'})
    return idx


def bind_detail(canonical_bytes, scene, *, report=None):
    base = parse_glb(canonical_bytes)
    detail = parse_glb(trimesh.exchange.gltf.export_glb(scene, include_normals=True))
    head = head_node(base)
    primitive = base.gltf['meshes'][head['mesh']]['primitives'][0]
    positions = accessor(base, primitive['attributes']['POSITION'])
    triangles = accessor(base, primitive['indices']).reshape(-1,3)
    nearest = o3d.t.geometry.RaycastingScene()
    nearest.add_triangles(o3d.core.Tensor(positions), o3d.core.Tensor(triangles.astype(np.uint32)))
    # Keep the real editable Head and metadata. Its transparent material prevents
    # it from replacing the person's dense appearance in external GLB viewers.
    invisible = deepcopy(base.gltf['materials'][primitive['material']])
    invisible.update(name='FLAME_EditProxy', alphaMode='BLEND')
    invisible.setdefault('pbrMetallicRoughness', {})['baseColorFactor'] = [1,1,1,0]
    primitive['material'] = len(base.gltf['materials']); base.gltf['materials'].append(invisible)
    head.setdefault('extras', {})['eha_edit_proxy'] = True
    doc = base.gltf; binary = bytearray(base.binary)
    binary.extend(b'\0'*(-len(binary)%4)); offset = len(binary); binary.extend(detail.binary)
    bases = {key:len(doc.setdefault(key,[])) for key in ['bufferViews','accessors','images','textures','samplers','materials','meshes','nodes']}
    for view in deepcopy(detail.gltf.get('bufferViews', [])):
        view['byteOffset'] = view.get('byteOffset',0)+offset; doc['bufferViews'].append(view)
    for a in deepcopy(detail.gltf.get('accessors', [])):
        a['bufferView'] += bases['bufferViews']; doc['accessors'].append(a)
    doc['samplers'].extend(deepcopy(detail.gltf.get('samplers', [])))
    for img in deepcopy(detail.gltf.get('images', [])):
        img['bufferView'] += bases['bufferViews']; doc['images'].append(img)
    for tex in deepcopy(detail.gltf.get('textures', [])):
        if 'source' in tex:tex['source'] += bases['images']
        if 'sampler' in tex:tex['sampler'] += bases['samplers']
        doc['textures'].append(tex)
    def remap_texture(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key.endswith('Texture') and isinstance(value, dict) and 'index' in value:value['index'] += bases['textures']
                else:remap_texture(value)
        elif isinstance(obj, list):
            for value in obj:remap_texture(value)
    for material in deepcopy(detail.gltf.get('materials', [])):
        remap_texture(material); doc['materials'].append(material)
    bound_count = 0
    gaps = []
    for mesh in deepcopy(detail.gltf['meshes']):
        for p in mesh['primitives']:
            xyz = accessor(detail, p['attributes']['POSITION'])
            hit = nearest.compute_closest_points(o3d.core.Tensor(xyz.astype(np.float32)))
            ids = triangles[hit['primitive_ids'].numpy()]
            gaps.append(np.linalg.norm(hit['points'].numpy()-xyz,axis=1))
            b = hit['primitive_uvs'].numpy(); weights = np.c_[1-b.sum(axis=1),b]
            if not np.isfinite(weights).all():raise ValueError('Invalid deformation binding')
            p['attributes'] = {k:v+bases['accessors'] for k,v in p['attributes'].items()}
            if 'indices' in p:p['indices'] += bases['accessors']
            if 'material' in p:p['material'] += bases['materials']
            p['attributes']['_EHA_BIND_IDS'] = _append(doc, binary, ids)
            p['attributes']['_EHA_BIND_WEIGHTS'] = _append(doc, binary, weights)
            bound_count += len(xyz)
        doc['meshes'].append(mesh)
    for node in deepcopy(detail.gltf['nodes']):
        if 'mesh' in node:node['mesh'] += bases['meshes']
        if 'children' in node:node['children'] = [i+bases['nodes'] for i in node['children']]
        node.setdefault('extras', {})['eha_detail_surface'] = True
        doc['nodes'].append(node)
    roots = detail.gltf['scenes'][detail.gltf.get('scene',0)]['nodes']
    doc['scenes'][doc.get('scene',0)]['nodes'].extend([i+bases['nodes'] for i in roots])
    meta = {'surface_version':SURFACE_VERSION,'surface_revision':SURFACE_REVISION,
            'detail_binding':'flame_render_triangle_delta_v1','bound_vertices':bound_count,
            'binding_gap_mm':_gap_stats(gaps),
            'quality': report or {}, 'anatomical_accuracy_verified':False}
    head['extras']['eha_reconstruction'] = meta
    doc['buffers'] = [{'byteLength':len(binary)}]
    return serialize_glb(GlbDocument(doc, bytes(binary))), meta


def _gap_stats(gaps):
    # Distance from each detail vertex to its FLAME proxy triangle (GLB units: metres).
    # A fitted proxy keeps these short, so editor deformation stays region-correct.
    if not gaps:return {}
    g = np.concatenate(gaps)*1000.0
    return {'mean':round(float(g.mean()),2),'p95':round(float(np.percentile(g,95)),2),
            'over_10mm':round(float((g>10).mean()),4)}


def texture_mode():
    # vertex: V20 fused colours (smooth, as in the v20.2 local UI). photo: per-triangle photo projection.
    import os
    return (os.environ.get('EHA_TEXTURE') or 'vertex').strip().lower()


def export_v20_detail(bundle, result, builder):
    canonical = parse_glb(result.glb_bytes)
    h = head_node(canonical); p = canonical.gltf['meshes'][h['mesh']]['primitives'][0]
    render = accessor(canonical, p['attributes']['POSITION'])
    mapping = np.array(nose_editor_metadata(canonical)['render_to_template'])
    template = np.zeros((builder.config.template_vertex_count,3))
    np.add.at(template, mapping, render)
    template /= np.bincount(mapping, minlength=len(template))[:,None]
    fit = result.fit if result.report.get('editing_proxy') else builder.fitter.realign_geometry(result.fit, template, bundle.flame_bundle)
    transform = next(v.transform for v in fit.views if v.view.slot == 'front')
    surface = bundle.surface
    from .display_surface import display_mode, finish_display_surface
    if display_mode() in ('flame', 'remesh', 'ict'):
        # V20.2 shape (F finishing) on a clean carrier mesh with a photo texture in the carrier's UVs.
        # flame: FLAME topology/UV; remesh: template-free (V20 smoothed + decimated, xatlas UV);
        # ict: ICT-FaceKit Light (MIT). Template parts not lying on V20 are never shown.
        from .nose_silhouette import face_frame
        from .flame_display import TIP_VERTEX, carrier_display_scene, flame_carrier
        frame = face_frame(next(v for v in bundle.views if v.slot == 'front'))
        verts, cols, finish = finish_display_surface(surface.mesh_vertices, surface.mesh_faces,
                                                     surface.mesh_colors, frame)
        mode = display_mode()
        if mode == 'flame':
            with np.load(builder.model.config.uv_atlas_path, allow_pickle=False) as z:
                carrier = flame_carrier(template, {k: z[k] for k in ('render_to_template', 'render_faces', 'uv')})
        elif mode == 'remesh':
            from .display_carriers import remesh_carrier
            carrier = remesh_carrier(transform.inverse(verts), surface.mesh_faces)
        else:
            from .display_carriers import ict_carrier
            carrier = ict_carrier(template, builder.model.faces, builder.model.config.embedding_path,
                                  transform.inverse(verts), surface.mesh_faces)
        scene, report = carrier_display_scene(bundle, carrier, template[TIP_VERTEX], transform, verts,
                                              surface.mesh_faces, cols, surface.mesh_colors, frame.interocular)
        report.update(display_finish=finish, nostrils=surface.stats.get('nostrils'), backing=None,
                      surface_stage_seconds=surface.stats.get('stage_seconds', {}), proxy=result.report)
        return bind_detail(result.glb_bytes, scene, report=report)
    if display_mode() == 'direct':
        # The person is shown as the V20.2 surface only: no FLAME backing, fused vertex colours.
        # FLAME stays an invisible edit proxy inside the GLB (nose editor binding).
        from .nose_silhouette import face_frame
        frame = face_frame(next(v for v in bundle.views if v.slot == 'front'))
        verts, cols, finish = finish_display_surface(surface.mesh_vertices, surface.mesh_faces,
                                                     surface.mesh_colors, frame)
        faces = np.asarray(surface.mesh_faces)
        scene, report = photo_scene(bundle, verts, faces, cols, transform.inverse, bundle.segment_categories,
                                    observed_faces=len(faces), vertex_colors_only=True)
        report.update(display_mode='direct', display_finish=finish, texture_mode='vertex',
                      nostrils=surface.stats.get('nostrils'), backing=None,
                      surface_stage_seconds=surface.stats.get('stage_seconds', {}), proxy=result.report)
        return bind_detail(result.glb_bytes, scene, report=report)
    observed = transform.inverse(surface.mesh_vertices).astype(np.float32)
    from .backing import fitted_backing
    backing, backing_report = fitted_backing(template,builder.model.faces,observed,surface.mesh_faces)
    support, support_faces = backing.vertices,backing.faces+len(surface.mesh_vertices)
    cheek = ((np.abs(observed[:,0])>.025)&(observed[:,1]>-.065)&(observed[:,1]<.025)&(observed[:,2]>.005))
    skin = np.median(surface.mesh_colors[cheek] if cheek.any() else surface.mesh_colors,axis=0).astype(np.uint8)
    world = np.concatenate([surface.mesh_vertices, transform.apply(support)])
    all_faces = np.concatenate([surface.mesh_faces, support_faces])
    colors = np.concatenate([surface.mesh_colors[:,:3], np.tile(skin,(len(support),1))])
    scene, report = photo_scene(bundle, world, all_faces, colors, transform.inverse,
        bundle.segment_categories, observed_faces=len(surface.mesh_faces),
        camera_overrides=surface.stats.get('nose_relief',{}).get('texture_cameras',{}),
        vertex_colors_only=texture_mode() == 'vertex')
    report['texture_mode'] = texture_mode()
    report['nostrils'] = surface.stats.get('nostrils')
    report['estimated_patches_are_not_measured_anatomy'] = True
    report['backing'] = backing_report
    report['surface_stage_seconds'] = surface.stats.get('stage_seconds',{})
    report['proxy'] = result.report
    return bind_detail(result.glb_bytes, scene, report=report)
