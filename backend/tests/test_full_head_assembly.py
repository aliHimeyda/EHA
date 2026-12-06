import numpy as np
from PIL import Image
import trimesh
from tools.reconstruction.assemble_head_hair import assemble, write_glb, read_glb, accessor_array
from tools.reconstruction.build_full_head import remove_small_components, neck_base_cap


def test_uv_chart_seams_do_not_turn_connected_hair_into_debris():
    # Two neighboring squares use duplicated XYZ vertices at their UV seam.
    vertices = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                         [1,0,0],[2,0,0],[2,1,0],[1,1,0],
                         [10,0,0],[11,0,0],[10,1,0]], float)
    faces = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7],[8,9,10]])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    uv = np.random.default_rng(3).random((len(vertices), 2))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.new("RGB", (4,4), "brown"))
    output = remove_small_components(mesh, min_faces=2)
    assert len(output.faces) == 4
    assert output.vertices[:, 0].max() == 2
    assert len(output.visual.uv) == len(output.vertices)


def test_textured_component_merge_preserves_head_and_image_links(tmp_path):
    head = trimesh.creation.icosphere(subdivisions=1)
    head.visual = trimesh.visual.TextureVisuals(uv=np.full((len(head.vertices),2), .25),
                                               image=Image.new("RGB", (4,4), "red"))
    hair = trimesh.creation.icosphere(subdivisions=1, radius=1.2)
    hair.visual = trimesh.visual.TextureVisuals(uv=np.full((len(hair.vertices),2), .75),
                                               image=Image.new("RGB", (4,4), "blue"))
    h, a, out = [tmp_path/n for n in ["head.glb", "hair.glb", "full.glb"]]
    h.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(head), include_normals=True))
    a.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(hair), include_normals=True))
    old, original = read_glb(h)
    doc, binary = assemble(h,a)
    write_glb(out,doc,binary)
    loaded, payload = read_glb(out)
    assert payload[:len(original)] == original
    assert loaded["meshes"][0] == old["meshes"][0]
    scene = trimesh.load(out, force="scene", process=False)
    colors = {tuple(np.array(m.visual.material.baseColorTexture)[0,0,:3]) for m in scene.geometry.values()}
    assert colors == {(255,0,0),(0,0,255)}


def test_bust_closure_does_not_cap_a_separate_mouth_opening():
    # An open cylinder below the neck threshold and an unrelated mouth ring.
    ring = np.array([[-1,-.2,-1],[1,-.2,-1],[1,-.2,1],[-1,-.2,1]],float)
    upper = ring.copy(); upper[:,1] = -.12
    mouth = np.array([[0,0,0],[.1,0,0],[0,.1,0]])
    vertices=np.vstack([ring,upper,mouth])
    faces=[]
    for i in range(4):
        j=(i+1)%4;faces.extend([[i,j,4+j],[i,4+j,4+i]])
    faces.append([8,9,10])
    cap=neck_base_cap(vertices,np.array(faces),[120,100,80])
    assert np.max(cap.vertices[:,1]) < -.1
    assert not np.any(np.all(cap.vertices == mouth[0], axis=1))
