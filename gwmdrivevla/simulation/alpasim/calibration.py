"""AlpaSim camera geometry; camera_to_rig is the camera pose in the rig."""
from __future__ import annotations
import numpy as np
from .contracts import CameraCalibration, CameraFrame, numeric


def pose_matrix(pose) -> np.ndarray:
    q = pose.quat
    quat = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
    if not np.isfinite(quat).all() or abs(np.linalg.norm(quat)-1) > 1e-3:
        raise ValueError("invalid pose quaternion")
    x,y,z,w = quat / np.linalg.norm(quat)
    result = np.eye(4)
    result[:3,:3] = [[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
    result[:3,3] = [pose.vec.x,pose.vec.y,pose.vec.z]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite pose")
    return result


def camera_from_proto(message) -> CameraCalibration:
    intr = message.intrinsics
    kind = intr.WhichOneof("camera_param")
    if kind not in {"opencv_pinhole_param", "opencv_fisheye_param"}:
        raise ValueError(f"unsupported camera lens {kind}")
    p = getattr(intr,kind)
    k = np.array([[p.focal_length_x,0,p.principal_point_x],
                  [0,p.focal_length_y,p.principal_point_y],[0,0,1]],np.float64)
    if min(p.focal_length_x,p.focal_length_y) <= 0:
        raise ValueError("invalid focal length")
    params = {"radial":np.array(p.radial_coeffs)}
    if kind == "opencv_pinhole_param":
        params["tangential"] = np.array(p.tangential_coeffs)
        params["thin_prism"] = np.array(p.thin_prism_coeffs)
    return CameraCalibration(message.logical_id, "pinhole" if kind=="opencv_pinhole_param" else "fisheye",
                             k,params,pose_matrix(message.rig_to_camera),
                             (intr.resolution_h,intr.resolution_w))


def projection_for_image(calibration: CameraCalibration, image_transform: np.ndarray) -> np.ndarray:
    if calibration.lens_model != "pinhole":
        raise ValueError("lens must be rectified to pinhole before projection")
    transform = numeric(image_transform,(3,3))
    projection = np.eye(4)
    projection[:3,:] = transform @ calibration.intrinsics @ np.linalg.inv(calibration.camera_to_rig)[:3,:]
    return projection


def decode_rgb(frame: CameraFrame) -> np.ndarray:
    import cv2
    bgr = cv2.imdecode(np.frombuffer(frame.encoded_bytes,dtype=np.uint8),cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("camera image decode failed")
    return np.ascontiguousarray(bgr[:,:,::-1])


def rectify_rgb(frame: CameraFrame, calibration: CameraCalibration):
    import cv2
    image = decode_rgb(frame)
    h,w = image.shape[:2]
    nh,nw = calibration.image_size
    scale = np.diag([w/nw,h/nh,1.])
    k = scale @ calibration.intrinsics
    radial = list(calibration.lens_parameters.get("radial",[]))
    if calibration.lens_model == "fisheye":
        if len(radial) != 4:
            raise ValueError("unsupported fisheye coefficients")
        image = cv2.fisheye.undistortImage(image,k,np.asarray(radial),Knew=k)
    elif calibration.lens_model == "pinhole":
        tangent=list(calibration.lens_parameters.get("tangential",[]))
        prism=list(calibration.lens_parameters.get("thin_prism",[]))
        if any(radial+tangent+prism):
            r=(radial+[0.]*6)[:6];t=(tangent+[0.]*2)[:2];s=(prism+[0.]*4)[:4]
            image=cv2.undistort(image,k,np.array([r[0],r[1],t[0],t[1],r[2],r[3],r[4],r[5],*s]))
    else:
        raise ValueError("unsupported camera lens")
    output=CameraCalibration(calibration.camera_id,"pinhole",k,{},calibration.camera_to_rig,(h,w))
    return image,output
