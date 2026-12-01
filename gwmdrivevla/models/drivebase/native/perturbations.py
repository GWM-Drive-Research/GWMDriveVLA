"""Registered image transformations; original function bodies retained."""
import hashlib,io
import numpy as np
from PIL import Image,ImageFilter,ImageEnhance
CONDITIONS=("clean","blur4","dim050")

def transform_image(image, condition):
    if image.mode != "RGB" or condition not in CONDITIONS:
        raise ValueError("RGB image and fixed transformation required")
    if condition == "clean":
        return image.copy()
    if condition == "blur4":
        return image.filter(ImageFilter.GaussianBlur(radius=4.0))
    return ImageEnhance.Brightness(image).enhance(0.5)

def perturb(image,condition,token,camera='cam_f0',frame_offset=0):
    image=image.convert('RGB')
    if condition=='clean':return image
    if condition in ('blur4','dim050'):
        return transform_image(image,condition)
    a=np.asarray(image,dtype=np.float32)/255.
    if condition=='motion_blur':
        # Horizontal 15-tap normalized kernel, replicate border, RGB and size preserved.
        padded=np.pad(a,((0,0),(7,7),(0,0)),mode='edge')
        a=sum(padded[:,i:i+a.shape[1],:] for i in range(15))/15.
    elif condition=='jpeg10':
        b=io.BytesIO();image.save(b,format='JPEG',quality=10);b.seek(0)
        with Image.open(b) as x:return x.convert('RGB').copy()
    elif condition=='noise25':
        key=f'perturb:8101:{token}:{camera}:{frame_offset}:noise25'
        seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')
        a=np.clip(a+np.random.default_rng(seed).normal(0,25/255,a.shape),0,1)
    else:raise ValueError(condition)
    return Image.fromarray(np.rint(np.clip(a,0,1)*255).astype(np.uint8),'RGB')


# Retain the original six-condition body; dispatch the four registered weather
# conditions exactly as in the final experiment source.
legacy_perturb = perturb
def perturb(image, condition, token, camera='cam_f0', frame_offset=0):
    from .weather import NEW_CONDITIONS, perturb as weather_perturb
    if condition in NEW_CONDITIONS:
        return weather_perturb(image, condition, token, camera, frame_offset)
    return legacy_perturb(image, condition, token, camera, frame_offset)
