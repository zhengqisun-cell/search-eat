"""原整格投影和实际表面占用规则的GPU逐像素/逐格实现，临界值回CPU。"""
import os
from pathlib import Path
import numpy as np
import warp as wp
wp.config.kernel_cache_dir=os.environ.get('SEARCH_EAT_GPU_KERNEL_CACHE',str(Path(__file__).resolve().parents[1]/'dependencies/warp-kernel-cache'))
wp.config.log_level=wp.LOG_WARNING

@wp.func
def finite(p:wp.vec3d):
    return wp.isfinite(p[0]) and wp.isfinite(p[1]) and wp.isfinite(p[2])

@wp.kernel(enable_backward=False)
def pixels(cloud:wp.array2d(dtype=wp.vec3d),rgb:wp.array2d(dtype=wp.vec3d),background:wp.array2d(dtype=wp.int32),
           eye:wp.vec3d,rotation:wp.mat33d,origin:wp.vec3d,normal:wp.vec3d,color:wp.vec3d,
           color_tol:wp.float64,plane_tol:wp.float64,support:wp.array2d(dtype=wp.int64),
           object_mask:wp.array2d(dtype=wp.int32),ambiguous:wp.array(dtype=wp.int32)):
    y,x=wp.tid();p=cloud[y,x];c=rgb[y,x]
    peak=wp.max(c[0],wp.max(c[1],c[2]));delta=wp.length(c/wp.max(peak,wp.float64(1.))-color)
    platform=peak>=wp.float64(8.) and delta<=color_tol
    valid=finite(p) and background[y,x]==0 and (wp.transpose(rotation)*(p-eye))[2]<wp.float64(0.)
    signed=wp.dot(p-origin,normal)
    support[y,x]=wp.int64(1)
    if valid and platform and wp.abs(signed)<=plane_tol:support[y,x]=wp.int64(0)
    object_mask[y,x]=wp.int32(0)
    if valid and not platform and signed>plane_tol:object_mask[y,x]=wp.int32(1)
    if valid and (wp.abs(wp.abs(signed)-plane_tol)<wp.float64(1.e-12) or wp.abs(delta-color_tol)<wp.float64(1.e-12)):
        wp.atomic_max(ambiguous,0,1)

@wp.kernel(enable_backward=False)
def rows(values:wp.array2d(dtype=wp.int64),prefix:wp.array2d(dtype=wp.int64)):
    y=wp.tid();total=wp.int64(0)
    for x in range(values.shape[1]):
        total+=values[y,x];prefix[y+1,x+1]=total

@wp.kernel(enable_backward=False)
def columns(prefix:wp.array2d(dtype=wp.int64)):
    x=wp.tid();total=wp.int64(0)
    for y in range(1,prefix.shape[0]):
        total+=prefix[y,x+1];prefix[y,x+1]=total

@wp.kernel(enable_backward=False)
def project(corners:wp.array2d(dtype=wp.vec3d),areas:wp.array(dtype=wp.float64),eye:wp.vec3d,
            rotation:wp.mat33d,focal:wp.float64,width:int,height:int,prefix:wp.array2d(dtype=wp.int64),
            result:wp.array(dtype=wp.int32),ambiguous:wp.array(dtype=wp.int32)):
    cell=wp.tid();valid=True;low_x=wp.float64(1.e9);low_y=wp.float64(1.e9);hi_x=wp.float64(-1.e9);hi_y=wp.float64(-1.e9)
    if not wp.isfinite(areas[cell]) or areas[cell]<=wp.float64(0.):valid=False
    for j in range(corners.shape[1]):
        p=wp.transpose(rotation)*(corners[cell,j]-eye);depth=-p[2]
        if not finite(p) or depth<=wp.float64(0.):valid=False
        x=wp.float64(.5)*wp.float64(width-1)+focal*p[0]/depth
        y=wp.float64(.5)*wp.float64(height-1)-focal*p[1]/depth
        if not wp.isfinite(x) or not wp.isfinite(y) or x<wp.float64(0.) or y<wp.float64(0.) or x>wp.float64(width-1) or y>wp.float64(height-1):valid=False
        low_x=wp.min(low_x,x);low_y=wp.min(low_y,y);hi_x=wp.max(hi_x,x);hi_y=wp.max(hi_y,y)
        if wp.isfinite(x) and wp.isfinite(y) and (wp.abs(x-wp.round(x))<wp.float64(1.e-10) or wp.abs(y-wp.round(y))<wp.float64(1.e-10)):
            wp.atomic_max(ambiguous,0,1)
    result[cell]=-1
    if valid:
        left=int(wp.floor(low_x));top=int(wp.floor(low_y));right=int(wp.ceil(hi_x))+1;bottom=int(wp.ceil(hi_y))+1
        bad=prefix[bottom,right]-prefix[top,right]-prefix[bottom,left]+prefix[top,left]
        if bad==wp.int64(0):result[cell]=0

@wp.kernel(enable_backward=False)
def occupancy(cloud:wp.array2d(dtype=wp.vec3d),rgb:wp.array2d(dtype=wp.vec3d),mask:wp.array2d(dtype=wp.int32),
              center:wp.vec3d,normal:wp.vec3d,origin:wp.vec3d,u:wp.vec3d,v:wp.vec3d,
              polygon:wp.array(dtype=wp.vec2d),edges:wp.array(dtype=wp.vec2d),upper:wp.vec2d,resolution:wp.float64,
              lookup:wp.array2d(dtype=wp.int64),low:wp.array(dtype=wp.vec3d),high:wp.array(dtype=wp.vec3d),
              colors:wp.array(dtype=wp.vec3d),color_tol:wp.float64,result:wp.array(dtype=wp.int32),ambiguous:wp.array(dtype=wp.int32)):
    y,x=wp.tid()
    if mask[y,x]==1:
        p=cloud[y,x];c=rgb[y,x]
        floor=wp.min(c[0],wp.min(c[1],c[2]));c=c-wp.vec3d(floor,floor,floor)
        peak=wp.max(c[0],wp.max(c[1],c[2]));c=c/wp.max(peak,wp.float64(1.));label=wp.int32(-1)
        for i in range(low.shape[0]):
            matched=True
            for k in range(3):
                if p[k]<low[i][k]-wp.float64(1.e-9) or p[k]>high[i][k]+wp.float64(1.e-9):matched=False
                if wp.abs(p[k]-(low[i][k]-wp.float64(1.e-9)))<wp.float64(1.e-12) or wp.abs(p[k]-(high[i][k]+wp.float64(1.e-9)))<wp.float64(1.e-12):
                    wp.atomic_max(ambiguous,0,1)
            delta=wp.length(c-colors[i])
            if not finite(low[i]) or not finite(high[i]) or not finite(colors[i]):matched=False
            if delta>color_tol:matched=False
            if wp.abs(delta-color_tol)<wp.float64(1.e-12):wp.atomic_max(ambiguous,0,1)
            if matched:
                if label!=-1:label=-2
                else:label=i+1
        projected=p-wp.dot(p-center,normal)*normal;relative=projected-origin
        coords=wp.vec2d(wp.dot(relative,u),wp.dot(relative,v));inside=finite(projected) and wp.abs(wp.dot(relative,normal))<=wp.float64(1.e-7)
        for i in range(polygon.shape[0]):
            offset=coords-polygon[i];side=edges[i][0]*offset[1]-edges[i][1]*offset[0]
            if side<wp.float64(-1.e-14):inside=False
            if wp.abs(side+wp.float64(1.e-14))<wp.float64(1.e-15):wp.atomic_max(ambiguous,0,1)
        if inside:
            xx=wp.min(wp.max(coords[0],wp.float64(0.)),upper[0]);yy=wp.min(wp.max(coords[1],wp.float64(0.)),upper[1])
            if wp.abs(xx/resolution-wp.round(xx/resolution))<wp.float64(1.e-10) or wp.abs(yy/resolution-wp.round(yy/resolution))<wp.float64(1.e-10):wp.atomic_max(ambiguous,0,1)
            ix=wp.min(int(wp.floor(xx/resolution)),lookup.shape[1]-1);iy=wp.min(int(wp.floor(yy/resolution)),lookup.shape[0]-1)
            index=lookup[iy,ix]
            if index>=0 and index<result.shape[0]:
                desired=wp.int32(-1)
                if label>0:desired=label
                old=wp.atomic_cas(result,int(index),0,desired)
                if old!=0 and old!=desired:wp.atomic_exch(result,int(index),-1)

@wp.kernel(enable_backward=False)
def merge(occupied:wp.array(dtype=wp.int32),result:wp.array(dtype=wp.int32)):
    i=wp.tid()
    if occupied[i]!=0:result[i]=occupied[i]

class GridGPU:
    def __init__(self,grid,config):
        self.grid=grid;self.config=config
        self.normal=grid.normal/np.linalg.norm(grid.normal)
        self.corners=wp.array(grid.corners,dtype=wp.vec3d);self.areas=wp.array(grid.areas,dtype=wp.float64)
        self.lookup=wp.array(grid._lookup,dtype=wp.int64);self.polygon=wp.array(grid._polygon,dtype=wp.vec2d);self.edges=wp.array(grid._edge_vectors,dtype=wp.vec2d)
        self.cells=wp.empty(len(grid.centers),dtype=wp.int32);self.occupied=wp.zeros(len(grid.centers),dtype=wp.int32)
        self.ambiguous=wp.zeros(1,dtype=wp.int32);self.shape=None
    def calculate(self,frame,obstacles):
        grid=self.grid;config=self.config;height,width=frame.background.shape
        if self.shape!=(height,width):
            self.support=wp.empty((height,width),dtype=wp.int64);self.mask=wp.empty((height,width),dtype=wp.int32)
            self.prefix=wp.zeros((height+1,width+1),dtype=wp.int64);self.shape=(height,width)
        self.ambiguous.zero_();self.occupied.zero_();self.prefix.zero_()
        cloud=wp.array(frame.points,dtype=wp.vec3d);rgb=wp.array(frame.perception_rgb,dtype=wp.vec3d);background=wp.array(frame.background.astype(np.int32),dtype=wp.int32)
        eye=wp.vec3d(*frame.camera_position);rotation=wp.mat33d(frame.camera_rotation)
        normal=wp.vec3d(*self.normal);center=wp.vec3d(*grid.centers[0]);color=np.array(config.platform_rgb);color/=color.max()
        wp.launch(pixels,dim=(height,width),inputs=[cloud,rgb,background,eye,rotation,center,normal,wp.vec3d(*color),config.color_tolerance,config.plane_tolerance,self.support,self.mask,self.ambiguous])
        wp.launch(rows,dim=height,inputs=[self.support,self.prefix]);wp.launch(columns,dim=width,inputs=[self.prefix])
        focal=.5*height/np.tan(.5*np.deg2rad(frame.fovy))
        wp.launch(project,dim=len(grid.centers),inputs=[self.corners,self.areas,eye,rotation,focal,width,height,self.prefix,self.cells,self.ambiguous])
        low=np.array([o.minimum for o in obstacles]).reshape(-1,3);high=np.array([o.maximum for o in obstacles]).reshape(-1,3);colors=np.array([o.color for o in obstacles]).reshape(-1,3)
        wp.launch(occupancy,dim=(height,width),inputs=[cloud,rgb,self.mask,center,normal,wp.vec3d(*grid.origin),wp.vec3d(*grid.axes[0]),wp.vec3d(*grid.axes[1]),self.polygon,self.edges,wp.vec2d(*np.nextafter(grid._upper,-np.inf)),grid.resolution,self.lookup,wp.array(low,dtype=wp.vec3d),wp.array(high,dtype=wp.vec3d),wp.array(colors,dtype=wp.vec3d),config.color_tolerance,self.occupied,self.ambiguous])
        wp.launch(merge,dim=len(grid.centers),inputs=[self.occupied,self.cells])
        cells=self.cells.numpy();ambiguous=bool(self.ambiguous.numpy()[0])
        return cells,ambiguous
