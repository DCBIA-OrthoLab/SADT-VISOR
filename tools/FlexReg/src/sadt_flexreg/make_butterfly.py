import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk
from .orientation import orientation
from .util import vtkMeanTeeth, ToothNoExist
from .propagation import Dilation


def within(samples, points, radius, chunk=256):
    """Indices of `points` closer than `radius` to any of `samples`, sorted.

    Upstream's `torch.cdist(samples, points) < radius`, in float32 as there,
    walked a few samples at a time: a curve of a thousand samples against a
    300k-point arch is 1.2 GB as one matrix.
    """
    samples = np.asarray(samples, dtype=np.float32)
    points = np.asarray(points, dtype=np.float32)
    hit = np.zeros(len(points), dtype=bool)
    squared = np.float32(radius) ** 2
    for start in range(0, len(samples), chunk):
        block = samples[start:start + chunk]
        d2 = (np.sum(block ** 2, axis=1)[:, None] - 2 * block @ points.T
              + np.sum(points ** 2, axis=1)[None, :])
        hit |= np.any(d2 < squared, axis=0)
    return np.flatnonzero(hit)


import logging

logger = logging.getLogger(__name__)


class Segment2D :
    def __init__(self,point1,point2,name_point1 =None , name_point2 = None) -> None:
        self.point1 = np.array(point1)
        self.point2 = np.array(point2)
        self.a = point2[0] - point1[0]
        self.b = point2[1] - point1[1]

        self.x0 = point1[0]
        self.y0 = point1[1] 

        self.name_point1 = name_point1
        self.name_point2 = name_point2

    def __call__(self, t) :
        x , y = self.x0 + self.a * t , self.y0 + self.b * t

        return np.array([x ,y])
    

def Bezier_bled(point1,point2,point3,pas):
    range = np.arange(0,1,pas)
    matrix_t = np.array([np.square( 1 - range) , 2*(1 - range)*range, np.square(range)]).T
    matrix_point = np.array([[point1],[point2],[point3]]).squeeze()
    return np.matmul(matrix_t,matrix_point)



def butterflyPatch(surf,
            tooth_anterior_right,
         tooth_anterior_left,
         tooth_posterior_right,
         tooth_posterior_left,
        ratio_anterior_right,
        ratio_anterior_left,
        ratio_posterior_left,
        ratio_posterior_right,
        adjust_anterior_right,
        adjust_anterior_left,
        adjust_posterior_right,
        adjust_posterior_left,
        index,
        shift_lr=0.0,
        shift_ap=0.0
         ):
    
  

    surf_tmp = vtk.vtkPolyData()
    surf_tmp.DeepCopy(surf)


    radius = 0.7

    centroidf = vtkMeanTeeth([tooth_anterior_right,tooth_anterior_left,tooth_posterior_right,tooth_posterior_left],property='Universal_ID')

    try :
        surf_tmp = orientation(surf_tmp,[[-0.5,-0.5,0],[0,0,0],[0.5,-0.5,0]],
                                   ['3','5','12','14'])
        centroid = centroidf(surf_tmp)

    except ToothNoExist:
        # RAISED, not logged and swallowed. Upstream returned here, so a run on
        # an arch whose teeth are absent -- a lower arch, where the palate teeth
        # simply do not exist -- wrote the mesh back with no Butterfly array and
        # reported success. The caller names the four teeth, so this is theirs
        # to fix and has to reach them.
        raise
    
    ratio_anterior_left = (1 - ratio_anterior_left)/2
    ratio_anterior_right = (1 - ratio_anterior_right)/2
    ratio_posterior_left = (1 - ratio_posterior_left)/2
    ratio_posterior_right = (1 - ratio_posterior_right)/2

    V = vtk_to_numpy(surf_tmp.GetPoints().GetData()).astype(np.float32)
    F = vtk_to_numpy(surf_tmp.GetPolys().GetData()).reshape(-1, 4)[:,1:].astype(np.int64)

    # Same vector on the four centroids : each landmark is an affine
    # combination of two of them with weights summing to 1, so the shift comes
    # back out of the interpolation and the patch is translated as a whole,
    # with its shape untouched.
    shift = np.array([shift_lr, shift_ap, 0], dtype=np.float32)

    c_ar = centroid[str(tooth_anterior_right)] + shift + np.array([0, adjust_anterior_right, 0], dtype=np.float32)
    c_al = centroid[str(tooth_anterior_left)] + shift + np.array([0, adjust_anterior_left, 0], dtype=np.float32)
    c_pr = centroid[str(tooth_posterior_right)] + shift + np.array([0, - adjust_posterior_right, 0], dtype=np.float32)
    c_pl = centroid[str(tooth_posterior_left)] + shift + np.array([0, -adjust_posterior_left, 0], dtype=np.float32)

    landmark_anterior_right = (1 - ratio_anterior_right) * c_ar + ratio_anterior_right * c_al
    landmark_posterior_right = (1 - ratio_posterior_right) * c_pr + ratio_posterior_right * c_pl
    
    landmark_anterior_left = (1 - ratio_anterior_left) * c_al + ratio_anterior_left * c_ar
    landmark_posterior_left = (1 - ratio_posterior_left) * c_pl + ratio_posterior_left * c_pr
    
    landmark_middle_posterior = (landmark_posterior_left + landmark_posterior_right) / 2
    middle = (landmark_anterior_left + landmark_anterior_right + landmark_posterior_left + landmark_posterior_right) / 4

    #rectangle limit
    t = np.arange(0,1,0.01)
    haut_seg = Segment2D(landmark_anterior_left,landmark_anterior_right)
    arg_haut_seg = within(haut_seg(t).T, V[:,:2], radius)


    bas_seg = Segment2D(landmark_posterior_left,landmark_posterior_right)
    arg_bas_seg = within(bas_seg(t).T, V[:,:2], radius)

    def compute_bezier_patch(start, middle, end, V, radius):
        bezier = Bezier_bled(start[:2], middle[:2], end[:2], 0.01)
        v_dir = (end[:2] - start[:2])
        v_norm = np.linalg.norm(v_dir)
        v_unit = v_dir / (v_norm + 1e-6)
        
        v_bezier = bezier - start[:2]
        proj = np.dot(v_bezier, v_unit)
        bezier_proj = np.outer(proj, v_unit) + start[:2]
        sym = 2 * bezier_proj - bezier
        
        return within(sym, V[:,:2], radius)

    arg_bezier_right = compute_bezier_patch(landmark_posterior_right, landmark_middle_posterior, landmark_anterior_right, V, radius)
    arg_bezier_left = compute_bezier_patch(landmark_posterior_left, landmark_middle_posterior, landmark_anterior_left, V, radius)

    V_label = np.zeros((V.shape[0]), dtype=np.float32)
    V_label[arg_haut_seg] = 1
    V_label[arg_bas_seg] = 1
    V_label[arg_bezier_right] = 1
    V_label[arg_bezier_left] = 1

    middle_arg = int(np.argmin(np.sum((V[:,:2] - np.asarray(middle[:2], dtype=np.float32)) ** 2, axis=1)))
    V_label = Dilation(middle_arg,F,V_label,surf_tmp)



    V_labels_prediction = numpy_to_vtk(V_label, deep=True)
    V_labels_prediction.SetName(f'Butterfly{index}')



    surf.GetPointData().AddArray(V_labels_prediction)