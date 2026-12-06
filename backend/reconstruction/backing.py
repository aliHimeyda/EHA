"""Smooth, recessed estimated support; never deform the captured V20 surface."""
import numpy as np
import trimesh
import open3d as o3d
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve


def clip_neck(vertices,faces,height=-.14):
    """Clip triangle polygons to a plane, without optional triangulation packages."""
    vertices = np.asarray(vertices,np.float64)
    inside = vertices[:,1] >= height
    counts = inside[faces].sum(axis=1)
    kept = faces[counts == 3].tolist()
    points = vertices.tolist(); cuts = {}
    def intersection(a,b):
        if abs(vertices[a,1]-height)<1e-12:return int(a)
        if abs(vertices[b,1]-height)<1e-12:return int(b)
        key = tuple(sorted((int(a),int(b))))
        if key not in cuts:
            t = (height-vertices[a,1])/(vertices[b,1]-vertices[a,1])
            p = vertices[a]+t*(vertices[b]-vertices[a]);p[1] = height
            cuts[key] = len(points);points.append(p.tolist())
        return cuts[key]
    for face in faces[(counts > 0)&(counts < 3)]:
        polygon = []
        for a,b in zip(np.roll(face,1),face):
            if inside[a] != inside[b]:polygon.append(intersection(a,b))
            if inside[b]:polygon.append(int(b))
        for i in range(1,len(polygon)-1):kept.append([polygon[0],polygon[i],polygon[i+1]])
    mesh = trimesh.Trimesh(np.asarray(points),np.asarray(kept,dtype=np.int64).reshape(-1,3),process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def fitted_backing(template, faces, observed, observed_faces):
    template = np.asarray(template,np.float64)
    source = trimesh.Trimesh(observed,observed_faces,process=False)
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(np.asarray(observed,np.float32)),o3d.core.Tensor(observed_faces.astype(np.uint32)))
    hit = ray.compute_closest_points(o3d.core.Tensor(template.astype(np.float32)))
    q,tri = hit['points'].numpy(),hit['primitive_ids'].numpy()
    b = hit['primitive_uvs'].numpy(); bary = np.c_[1-b.sum(axis=1),b]
    normal = np.einsum('ni,nij->nj',bary,source.vertex_normals[observed_faces[tri]])
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-9)
    blend = np.clip((template[:,1]+.14)/.06,0,1); blend = blend*blend*(3-2*blend)
    target = (q-.002*normal-template)*blend[:,None]
    edges = np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    edges = np.unique(np.sort(edges,axis=1),axis=0)
    ij = np.concatenate([edges,edges[:,::-1]])
    adjacency = coo_matrix((np.ones(len(ij)),(ij[:,0],ij[:,1])),shape=(len(template),)*2).tocsr()
    lap = eye(len(template))-diags(1/np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(),1))@adjacency
    weights = np.where(template[:,1] < -.11,40.,8.)
    delta = spsolve((diags(weights)+8*(lap.T@lap)).tocsc(),weights[:,None]*target)
    delta *= np.minimum(1,.035/np.maximum(np.linalg.norm(delta,axis=1),1e-12))[:,None]
    support = template+delta
    # Recess supported head vertices after smoothing so the prior cannot cover
    # the captured face. The neck has no such observed target and stays smooth.
    outside = ((support-q)*normal).sum(axis=1)>-.001
    outside &= template[:,1]>-.08
    support[outside] = q[outside]-.002*normal[outside]
    center = template[faces].mean(axis=1);tip = template[3564]
    nasal = ((np.abs(center[:,0]-tip[0])<.04)&(center[:,1]>tip[1]-.04)
             &(center[:,1]<tip[1]+.06)&(center[:,2]>tip[2]-.04))
    # Plane clipping produces a clean short neck instead of a jagged flared bust.
    mesh = clip_neck(support,faces[~nasal])
    return mesh, {'method':'regularized_recessed_prior','neck_cut_y':-.14,
                   'posterior_and_neck_measured':False}
