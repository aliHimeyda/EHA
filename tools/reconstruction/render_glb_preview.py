"""Render GLB inspection views with a correctly initialized hidden GL viewport."""
import argparse
import io
from pathlib import Path
import numpy as np
import pyglet
import trimesh
from trimesh.viewer.windowed import SceneViewer


def render(path, angles, *, size=900):
    scene = trimesh.load(path, force="scene", process=False)
    # The pyglet viewer does not consistently honour zero-alpha glTF proxy
    # materials. Exclude the invisible editor proxy from inspection renders.
    hidden = [name for name, mesh in scene.geometry.items()
              if getattr(getattr(mesh.visual, 'material', None), 'name', '') == 'FLAME_EditProxy']
    for name in hidden:
        scene.delete_geometry(name)
    scene.set_camera(angles=angles, distance=.48, center=[0,-.012,-.035],
                      resolution=[size,size], fov=[45,45])
    window = SceneViewer(scene, start_loop=False, visible=False, resolution=[size,size])
    try:
        window.switch_to()
        # Hidden windows on Windows do not always emit the initial resize event.
        # Without this the projection stays at identity and preview scale is wrong.
        window.on_resize(size,size)
        for _ in range(3):
            pyglet.clock.tick()
            window.dispatch_events()
            window.dispatch_event("on_draw")
            window.flip()
        result = io.BytesIO()
        window.save_image(result)
        return result.getvalue()
    finally:
        window.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for name,angles in [("front",[0,0,0]),("profile",[0,np.pi/2,0]),("rear",[0,np.pi,0])]:
        (args.output/(name+".png")).write_bytes(render(args.glb,angles))
