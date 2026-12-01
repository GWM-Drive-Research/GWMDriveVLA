"""R10 fixed raw-RGB corruptions, independently implemented with NumPy/Pillow.
Fog/snow use ImageNet-C severity-3 coefficients; rectangular camera adaptation
and NumPy Gaussian line blur are explicit, not pixel-identical to Wand.
Reference: https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_imagenet_c.py
"""
import hashlib, math
import numpy as np
from PIL import Image
NEW_CONDITIONS=('fog','rain','snow','overexposure')

def seed_for(token,camera,frame_offset,condition):
    key=f'perturb:8101:{token}:{camera}:{frame_offset}:{condition}'
    return int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:8],'big')

def _resize_field(x,height,width):
    # Float32 bilinear interpolation; native RGB image itself is never resized here.
    return np.asarray(Image.fromarray(np.asarray(x,dtype=np.float32),mode='F').resize((width,height),Image.Resampling.BILINEAR),dtype=np.float32).copy()

def _plasma(rng,n=256,decay=1.7):
    # Periodic diamond-square field: independent equation-level implementation.
    grid=np.zeros((n,n),dtype=np.float64);step=n;amplitude=100.
    while step>=2:
        half=step//2;corners=grid[::step,::step]
        sum4=corners+np.roll(corners,-1,0)+np.roll(corners,-1,1)+np.roll(np.roll(corners,-1,0),-1,1)
        shape=sum4.shape
        grid[half::step,half::step]=sum4/4+amplitude*rng.uniform(-amplitude,amplitude,shape)
        centers=grid[half::step,half::step]
        upper=corners+np.roll(corners,-1,1)+centers+np.roll(centers,1,0)
        left=corners+np.roll(corners,-1,0)+centers+np.roll(centers,1,1)
        grid[::step,half::step]=upper/4+amplitude*rng.uniform(-amplitude,amplitude,shape)
        grid[half::step,::step]=left/4+amplitude*rng.uniform(-amplitude,amplitude,shape)
        amplitude/=decay;step=half
    grid-=grid.min();maximum=grid.max()
    return grid/maximum if maximum else grid

def _base_shape(height,width):
    scale=min(height,width)/224.
    return max(1,round(height/scale)),max(1,round(width/scale))

def _shift_replicated(x,dy,dx):
    h,w=x.shape
    return x[np.clip(np.arange(h)+dy,0,h-1)[:,None],np.clip(np.arange(w)+dx,0,w-1)[None,:]]

def _line_gaussian(x,angle,radius=12,sigma=8.):
    theta=np.deg2rad(angle);q=np.arange(-radius,radius+1);weights=np.exp(-.5*(q/sigma)**2);weights/=weights.sum();out=np.zeros_like(x,dtype=np.float64)
    for d,weight in zip(q,weights):
        dx=int(np.rint(d*np.cos(theta)));dy=int(np.rint(d*np.sin(theta)))
        out+=weight*_shift_replicated(x,dy,dx)
    return out

def _gaussian_half_pixel(x):
    axis=np.arange(-2,3);k=np.exp(-.5*(axis/.5)**2);k/=k.sum()
    return sum(weight*_shift_replicated(sum(v*_shift_replicated(x,0,int(dx)) for dx,v in zip(axis,k)),int(dy),0) for dy,weight in zip(axis,k))

def perturb(image,condition,token,camera='cam_f0',frame_offset=0):
    if condition not in NEW_CONDITIONS:raise ValueError(condition)
    rgb=np.asarray(image.convert('RGB') if isinstance(image,Image.Image) else image)
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('RGB HWC uint8 required')
    if condition=='overexposure':
        # Exactly floor(clip(1.5*uint8,0,255)); no gamma or auto exposure.
        return Image.fromarray(np.minimum(rgb.astype(np.uint16)*3//2,255).astype(np.uint8),'RGB')
    rng=np.random.default_rng(seed_for(token,camera,frame_offset,condition));h,w=rgb.shape[:2];x=rgb.astype(np.float64)/255.
    if condition=='fog':
        field=_resize_field(_plasma(rng)[:224,:224],h,w);m=x.max()
        result=(x+2.5*field[...,None])*m/(m+2.5)
    elif condition=='snow':
        bh,bw=_base_shape(h,w)
        latent=rng.normal(.55,.3,(bh,bw));ch=math.ceil(bh/4);cw=math.ceil(bw/4);top=(bh-ch)//2;left=(bw-cw)//2
        flakes=_resize_field(latent[top:top+ch,left:left+cw],bh,bw);flakes[flakes<.9]=0
        flakes=np.floor(np.clip(flakes,0,1)*255)/255.
        angle=rng.uniform(-135.,-45.);flakes=_line_gaussian(flakes,angle,radius=12,sigma=8.)
        flakes=_resize_field(flakes,h,w);gray=.299*x[...,0]+.587*x[...,1]+.114*x[...,2]
        result=.7*x+.3*np.maximum(x,1.5*gray[...,None]+.5)+flakes[...,None]+flakes[::-1,::-1,None]
    else:
        bh,bw=_base_shape(h,w);n=math.ceil(.004*bh*bw);length=18;mask=np.zeros((bh,bw),dtype=np.float64)
        xs=rng.integers(0,bw,n);ys=rng.integers(-length,bh,n)
        for t in range(length):
            xx=xs+int(np.rint(t*math.tan(np.deg2rad(15.))));yy=ys+t;ok=(xx>=0)&(xx<bw)&(yy>=0)&(yy<bh)
            np.add.at(mask,(yy[ok],xx[ok]),1.)
        mask=np.clip(_gaussian_half_pixel(mask),0,1);alpha=.45*_resize_field(mask,h,w)[...,None]
        result=(1-alpha)*x+alpha*.85
    return Image.fromarray(np.rint(np.clip(result,0,1)*255).astype(np.uint8),'RGB')
