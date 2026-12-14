# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                             Imports                             <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
from typing import Optional
from kgsim.fields.scalar import ScalarField
from kgsim.fields.vector import VectorField
from kbasic.typing import Array, Number
import numpy as np
from numpy.typing import NDArray, ArrayLike

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                            Functions                            <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
def ddx(F: ArrayLike, dx: Number) -> NDArray: return np.gradient(F, dx)[-1]
def ddy(F: ArrayLike, dy: Number) -> NDArray: return np.gradient(F, dy)[-2]
def ddz(F: ArrayLike, dz: Number) -> NDArray: return np.gradient(F, dz)[-3]
def intdx(F: ArrayLike, dx: Number) -> NDArray: return np.cumsum(F, axis=1) * dx
def intdy(F: ArrayLike, dy: Number) -> NDArray: return np.cumsum(F, axis=0) * dy

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                             Classes                             <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
class NablaOperator:
    __ins = None
    def __new__(cls):
        if cls.__ins is None:
            cls.__ins = super().__new__(cls)
        return cls.__ins
    def parse_grid_di(self, Field, di=None) -> tuple:
        """docstring"""
        if not di:
            match Field:
                case np.ndarray(): pass 
                case ScalarField(parent=None): return (1, 1, 1)
                case ScalarField(ndims=3): return (Field.parent.dz, Field.parent.dy, Field.parent.dx)
                case ScalarField(ndims=2): return (Field.parent.dy, Field.parent.dx)
                case VectorField(): return self.parse_grid_di(Field.x, di=di)
        match di:
            case Array(): return tuple(di)
            case Number(): return (di, di, di)
    def __mul__(
            self,
            other: VectorField,
            di: Optional[Number|ArrayLike] = None
            ) -> NDArray: # divergence
        match other:
            case VectorField():
                d = self.parse_grid_di(other.x)
                dz,dy,dx = d if len(d)==3 else tuple([np.inf, *d])
                dFxdx = ddx(other.x[:], dx)
                dFydy = ddy(other.y[:], dy)
                dFzdz = ddz(other.z[:], dz) if other.ndims==3 else 0
                return dFxdx + dFydy + dFzdz
    def x(
            self,
            other: VectorField | NDArray
            ) -> VectorField | NDArray: # curl
        """docstring"""
        match other:
            case VectorField():
                d = self.parse_grid_di(other.x)
                dz,dy,dx = d if len(d)==3 else tuple([np.inf, *d])
                # dt = 1 if not other.parent else other.parent.dt
                dFzdy = ddy(other.z[:], dy)
                dFydz = ddz(other.y[:], dz) if other.ndims==3 else 0
                dFxdz = ddz(other.x[:], dz) if other.ndims==3 else 0
                dFzdx = ddx(other.z[:], dx)
                dFydx = ddx(other.y[:], dx)
                dFxdy = ddy(other.x[:], dy)
                return VectorField(
                    dFzdy - dFydz,
                    dFxdz - dFzdx,
                    dFydx - dFxdy,
                    caching=other.caching, verbose=other.verbose, parent=other.parent, 
                    name=f"Curl of {other.name}", latex=fr"$\Nabla \times {other.latex}"
                )
            case np.ndarray():
                d = self.parse_grid_di(other, di)
                dz,dy,dx = d if len(d)==3 else tuple([np.inf, *d])
                dFzdy = ddy(other[-3], dy) if len(d)==3 else 0
                dFydz = ddz(other[-2], dz) if len(d)==3 else 0
                dFxdz = ddz(other[-1], dz) if len(d)==3 else 0
                dFzdx = ddx(other[-3], dx) if len(d)==3 else 0
                dFydx = ddx(other[-2], dx)
                dFxdy = ddy(other[-1], dy)
                return np.array([
                    dFydx - dFxdy,
                    dFxdz - dFzdx,
                    dFzdy - dFydz
                ]) if len(d)==3 else dFydx - dFxdy
    def __call__(self, *args, **kwds) -> VectorField: # np.gradient
        match args:
            case (ScalarField(),):
                F: ScalarField = args[0]
                arr: np.ndarray = F[:]
                di: tuple[float] = F.di if 'di' not in kwds.keys() else kwds['di']
                gradarr: np.ndarray = np.gradient(arr, di)
                # assume that the 0th axis is time, as will be the case with all simulation outputs, but not necessarily numpy arrays
                # assume that the last axis is x
                return VectorField(
                    *gradarr[:0:-1],
                    caching=F.caching, verbose=F.verbose, name="grad-"+F.name, latex=fr"$\Nabla {F.latex[1:]}", parent=F.parent
                )
            case (np.ndarray(),):
                arr = args[0]
                di = kwds['di']
                gradarr = np.gradient(arr, di)
                return VectorField(
                    *gradarr[:0:-1]
                )
            case _: print("bad arguments : "+str(args)+str(kwds))

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                           Definitions                           <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
Nabla = NablaOperator()
Del = NablaOperator()
Grad = NablaOperator()
