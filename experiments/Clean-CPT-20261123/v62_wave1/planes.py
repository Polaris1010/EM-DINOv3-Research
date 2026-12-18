"""Integer voxel indices denote voxel centers. Output coordinates are ZYX in nm."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates

@dataclass(frozen=True)
class Plane:
    name:str
    spacing:tuple
    start:tuple # source ZYX first center, including fixed plane
    extent:tuple # native rows/columns before resizing
    size:tuple
    flip:tuple=(False,False)
    origin:tuple=(0.,0.,0.)

    @property
    def axes(self):
        return dict(XY=(1,2),XZ=(0,2),YZ=(0,1))[self.name]

    def __post_init__(self):
        for x,n in [(self.spacing,3),(self.size,2),(self.extent,2)]:
            if len(x)!=n or not np.all(np.isfinite(x)) or min(x)<=0:raise ValueError(x)

    def index(self,rc):
        q=np.asarray(rc,float)
        y=np.broadcast_to(np.array(self.start,float),q.shape[:-1]+(3,)).copy()
        y[...,self.axes]+=(np.where(self.flip,np.array(self.size)-1-q,q)+.5)*self.extent/self.size-.5
        return y

    def world(self,rc):
        return self.index(rc)*self.spacing+self.origin

    def inverse(self,xyz_zyx):
        q=(np.asarray(xyz_zyx)-self.origin)/self.spacing-self.start
        perp=3-sum(self.axes)
        rc=(q[...,self.axes]+.5)*self.size/self.extent-.5
        return np.where(self.flip,np.array(self.size)-1-rc,rc),q[...,perp]

    def grid(self,p=1):
        if any(d%p for d in self.size):raise ValueError("partial patches")
        return np.moveaxis(np.indices(tuple(d//p for d in self.size)),0,-1)*p+(p-1)/2

    def sample(self,v,order=1):
        return map_coordinates(v,np.moveaxis(self.index(self.grid()),-1,0),order=order,mode="reflect")

    def overlap(self,other,p=16,band_nm=0.):
        rc,off=other.inverse(self.world(self.grid(p)))
        distance=abs(off)*other.spacing[3-sum(other.axes)]
        inside=np.all((rc>=-.5)&(rc<np.array(other.size)-.5),axis=-1)
        return rc,inside&(distance<=band_nm+1e-7),distance

    @property
    def effective(self):
        return np.array(self.spacing)[list(self.axes)]*self.extent/self.size

    def confidence(self):
        # Sampling-density heuristic only, not empirical uncertainty
        return min(self.effective)/max(self.effective)

def check():
    z,y,x=np.indices((49,65,81))
    fields=[10000*z+100*y+x, (z==24)&(y==32)&(x==40),
            ((z-24)*30)**2+((y-32)*8)**2+((x-40)*8)**2<=120**2,
            (abs(z-24)<=1)&(abs(y-32)<=2)&(10<x)&(x<70)]
    allp=[]
    for name,start,shape in [('XY',(24,0,0),(65,81)),('XZ',(0,32,0),(49,81)),('YZ',(0,0,40),(49,65))]:
        a=Plane(name,(30,8,8),start,shape,shape)
        allp.append(a)
        for f in fields:
            np.testing.assert_array_equal(a.sample(f,0),np.take(f,start[3-sum(a.axes)],axis=3-sum(a.axes)))
        b=Plane(name,a.spacing,tuple(np.array(start)+np.isin(range(3),a.axes)*4), (32,48),(64,96),(True,False))
        rc=b.grid(16)
        np.testing.assert_allclose(b.inverse(b.world(rc))[0],rc)
        np.testing.assert_allclose(b.sample(fields[0].astype(float)),b.index(b.grid())@np.array([10000,100,1]),atol=1e-6)
    for a,b,n in [(allp[0],allp[1],81),(allp[0],allp[2],65),(allp[1],allp[2],49)]:
        rc,m,_=a.overlap(b,1)
        assert m.sum()==n
        np.testing.assert_allclose(a.world(a.grid()[m]),b.world(rc[m]))
    # even patch centers miss integer orthogonal slices
    a=Plane('XY',(30,8,8),(24,0,0),(64,80),(64,80))
    assert not a.overlap(allp[1])[1].any()
    assert a.overlap(allp[1],band_nm=68)[1].sum()==10
    print('PASS: ZYX, point, sphere, tube, crop/flip/resize, intersections 81/65/49, token band 10/20')
if __name__=='__main__':check()

