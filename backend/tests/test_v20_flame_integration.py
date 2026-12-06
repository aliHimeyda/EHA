import numpy as np
from tools.reconstruction.integrate_v20_flame import support_face_mask


def test_flame_completion_cannot_fill_v20_nostrils():
    v=np.zeros((3565,3),np.float32)
    v[3564]=[0,.01,.08]
    v[:3]=[[-.01,0,.07],[.01,0,.07],[0,.02,.08]]
    v[3:6]=[[-.03,-.15,0],[.03,-.15,0],[0,-.10,0]]
    selected=support_face_mask(v,np.array([[0,1,2],[3,4,5]]))
    np.testing.assert_array_equal(selected,[False,True])
