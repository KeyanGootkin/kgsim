"""interact with dHybridR simulations"""
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                                    Imports                                     <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
from time import time
from glob import glob
from os import system
from os.path import exists
from h5py import File as h5File
import numpy as np

from kgsim.fields import ScalarField, VectorField, Az, single_point_single_lag_structure_function
from kgsim.simulation import GenericSimulation, SimulationGroup
from kgsim.particles import Species, Particle
from kgsim.dhybridr.io import dHybridRinput, dHybridRout
from kgsim.dhybridr.initializer import dHybridRinitializer
from kgsim.dhybridr.anvil_submit import AnvilSubmitScript
from kgsim.templates import dHybridRtemplate

from kplot import show, func_video
from kbasic.bar import verbose_bar
from kbasic.strings import purple
from kbasic.parsing import Folder, Path, File
from kbasic.vectors import Vector
from kbasic.typing import Array

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                                  Definitions                                   <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
track_keys = [
    'B1', 'B2', 'B3', 'E1', 'E2', 'E3', 'ene', 'n', 'p1', 'p2', 'p3', 'q', 't', 'x1', 'x2', 'x3'
]

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                                   Functions                                    <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
def create_dhybridr_data_file(data: Array, path: Path) -> h5File:
    """docstring"""
    with h5File(path, 'a') as file:
        file['DATA'] = data
        file.create_group('AXIS')
        for i,si in enumerate(data.shape):
            file['AXIS'][f'X{i+1} AXIS'] = [0., si]
    return file

def save_dhybridr_scalar_field(field: ScalarField, destination: Path|str):
    """docstring"""
    if isinstance(destination, str): destination = Folder(destination)
    if not (hasattr(field, 'parent') and hasattr(field.parent, 'iter')):
        its = range(len(field))
    else:
        its = field.parent.iter
    system(f'mkdir -p {str(destination)}')
    for f,it in zip(field, its):
        fn = destination / f'{str(it).zfill(8)}_{field.name}.h5'
        create_dhybridr_data_file(f, fn)

def save_dhybridr_vector_field(field: VectorField, destination: Path):
    """docstring"""
    save_dhybridr_scalar_field(field.x, destination/'x')
    save_dhybridr_scalar_field(field.y, destination/'y')
    save_dhybridr_scalar_field(field.z, destination/'z')

def dhybridr_field_writer(field, destination):
    match field:
        case ScalarField(): save_dhybridr_scalar_field(field, destination)
        case VectorField(): save_dhybridr_vector_field(field, destination)

# simulation parsing
def extract_energy(file_name: str) -> tuple:
    """docstring"""
    with h5File(file_name, 'r') as file:
        fE = np.mean(file["DATA"], axis=1)
        [low, high] = file["AXIS"]["X2 AXIS"][:]
        lne = np.linspace(low, high, fE.shape[0])
        dlne = np.diff(lne)[0]
        E = np.exp(lne)
        return E, fE, dlne


def iters(simulation) -> list[int]:
    """Grab the iterations of each snapshot for a simulation"""
    return [int(fn[-11:-3]) for fn in simulation.density.file_names]


def times(simulation: GenericSimulation, ndigits: int = 7) -> list[float]:
    """return the time (in simulation units) of each measurement

    Args:
        simulation (GenericSimulation): the sim you want to extract times from
        ndigits (int, optional): how many digits to round to (helps with floating point error). 
        Defaults to 7.

    Returns:
        list[float]: the time (in simulation units) of each snapshot of the simulation.
    """
    x = list(np.array(iters(simulation)).astype(float) * simulation.dt)
    return [round(xi, ndigits) for xi in x]


def particle_video(
    sim,
    particles: list[str] | int,
    fname: str,
    background = None,
    res: int = None,
    dpi: int = 250,
    # paticle plotting keywords
    color = 'red',
    marker='.',
    ms=10,
    # assume the rest are keywords for the show function
    **kwds
    ):
    """docstring"""
    # check species
    assert sim.input.num_species == 1, "only one species is implemented rn :-("
    # check the time resolution is valid
    if not res: res = sim.input.sp01.track_nstore
    dnp = sim.input.sp01.track_nstore
    dnb = sim.input.ndump
    assert (dnp % res == 0) & (res % dnb == 0), """
    your resolution must be an integer multiple of track_nstore and ndump must be an integer multiple of res.
    """
    # find the file
    fn = sim.path+"/Output/Tracks/Sp01/track_Sp01.h5"
    with h5File(fn) as file:
        # extract particle tracks based on the particles argument
        tags = np.array(list(file.keys()))
        match particles:
            case [str(x), ]: selected = particles
            case int(x): selected = np.random.choice(tags, size=x, replace=False)
        sx, sy = np.array(
            [file[t]['x1'] for t in selected]).T, np.array([file[t]['x2'] for t in selected]
        ).T
        # setup background
        if not background: background = sim.density
        # initialize plots
        fig,ax,img = show(
            background[0],
            x=range(0, sim.input.boxsize[0], sim.dx), y=range(0, sim.input.boxsize[1], sim.dy),
            zorder=1,
            **kwds
        )
        line, = ax.plot(
            sx[0], sy[0],
            ls='None', color=color, marker=marker, ms=ms,
            zorder = 2
        )
        # execute the loop
        def update(i: int, dnp=dnp, dnb=dnb):
            pind = i * dnp
            line.set_data(sx[pind], sy[pind])
            if pind % dnb == 0:
                bind = pind // dnb
                img.set_array(background[bind])
        func_video(fname, fig, update, len(sx), dpi=dpi)

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                                    Errors                                      <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
class dHybridRInputError(Exception):
    """something's wrong with a dHybridR input file"""

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                                    Classes                                     <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
class dHybridRparticle(Particle):
    def __init__(
        self,
        species: Species,
        tag: str,
        load: bool = True
        ) -> None:
        """docstring"""
        Particle.__init__(self, species=species, tag=tag)
        self.loaded: bool = False
        if load: self.load()

    def __len__(self) -> int:
        assert self.loaded, f"Tried to take the length of {self} without loading first"
        return len(self.x)

    def load(self):
        """docstring"""
        with h5File(self.species.path) as file:
            for k in track_keys:
                try: setattr(self, k, file[self.tag][k][:])
                except KeyError: continue
            self.x = self.x1
            self.y = self.x2
            self.vx = self.p1
            self.vy = self.p2
            self.vz = self.p3
            self.position = Vector(self.x, self.y)
            self.velocity = Vector(self.p1, self.p2, self.p3)
            self.B = Vector(self.B1, self.B2, self.B3)
            self.E = Vector(self.E1, self.E2, self.E3)
            self.loaded: bool = True

    def structure_function(self, l):
        """docstring"""
        u = abs(self.parent.u)
        xcells = (self.x // self.parent.dx).astype(int)
        ycells = (self.y // self.parent.dy).astype(int)
        pis = np.arange(len(self.parent)-1) * self.species.pipsi
        return np.array([
            single_point_single_lag_structure_function(
                xcells[i], ycells[i], 1, u[bi], l
                ) for i,bi in verbose_bar(zip(pis, range(len(self.parent))), self.parent.verbose)
            ])


class dHybridRspecies(Species):
    def __init__(
        self,
        parent: GenericSimulation,
        species_number: int
        ) -> None:
        """docstring"""
        self.n = self.number = self.sp_num = species_number
        self.nstr = str(self.n).zfill(2)
        Species.__init__(self, f"sp{self.nstr}")
        self.parent = parent
        self.input = getattr(parent.input, self.name)
        # particle indices per sim index
        self.pipsi = int(parent.input.ndump / parent.input.sp01.track_nstore)
        self.loaded = False
        if self.input.track_dump:
            self.path = parent.output / f"Tracks/Sp{self.nstr}/track_Sp{self.nstr}.h5"
            self.load()

    def __repr__(self) -> str: return self.name

    def __str__(self) -> str: return self.name

    def __len__(self) -> int:
        assert self.loaded, f"Tried to take the length of {self} without loading first"
        return len(self.tags)

    def __getitem__(self, key):
        match key:
            case str(tag): return dHybridRparticle(self, tag)
            case int(ind): return dHybridRparticle(self, self.tags[ind])
            case slice(start=i, stop=j, step=di):
                return [
                    dHybridRparticle(self, self.tags[k]) for k in range(
                        0 if i is None else i,
                        len(self.tags) if j is None else j,
                        1 if di is None else di
                        )
                    ]

    def load(self):
        """docstring"""
        with h5File(self.path) as file:
            self.tags = np.array(list(file.keys()))
            self.loaded = True

    def sample(self, N: int = 1, load: bool = True, verbose: bool = False):
        """docstring"""
        if verbose: print(purple(f"Drawing samples from {self.parent.name}'s {self.name}..."))
        particle_list = np.array([
            dHybridRparticle(
                self, t, load=load
            ) for t in verbose_bar(np.random.choice(self.tags, size=N), verbose)
        ])
        if len(particle_list)==1: return particle_list[0]
        else: return particle_list


class dHybridR(GenericSimulation):
    """
    A simulation class to interact with dHybridR simulations in python
    """
    def __init__(
            self,
            path: str,
            caching: bool = False,
            verbose: bool = False,
            debug: bool = False,
            template: Folder = dHybridRtemplate,
            compressed: bool = False,
        ) -> None:
        if debug: self.start = time()
        self.compressed = compressed
        #setup simulation
        GenericSimulation.__init__(
            self, path,
            caching=caching, verbose=verbose, template=template, debug=debug
        )
        if debug:
            self.log.debug(f"Δt - init GenericSimulation: {time()-self.start:.1E} s")
            self.start = time()
        #setup input, output, and restart folders
        self.parse_input()
        if debug:
            self.log.debug(f"Δt - parse input: {time()-self.start:.1E} s")
            self.start = time()
        self.output = Folder(self.path+"/Output")
        if not self.output.exists and verbose:
            raise FileNotFoundError("There is no output, please run this simulation.")
        if self.output.exists:
            self.parse_output()
            if debug:
                self.log.debug(f"Δt - parse output: {time()-self.start:.1E} s")
                self.start = time()
            self.ncores: int = int(np.prod(self.input.node_number))
            self.ncores_charged: int = self.ncores + self.ncores % 128
        self.restartDir = Folder(self.path+"/Restart")

    def __repr__(self) -> str:
        return self.name

    def __len__(self) -> int:
        if self.output.exists:
            return len(glob(self.output.path+"/Fields/Magnetic/Total/x/*.h5"))
        else: return 0

    def __getattr__(self, attr: str):
        if attr in self.__dict__: return super().__getattr__(attr)
        if attr in ['energy_grid', 'energy_pdf', 'dlne']:
            [ # if we haven't pulled these extract them
                self.energy_grid,
                self.energy_pdf,
                self.dlne
            ] = np.array([[*extract_energy(f)] for f in self.etx1.file_names], dtype=object).T
            self.energy_grid = np.vstack(self.energy_grid)
            self.energy_pdf = np.vstack(self.energy_pdf)
            self.dlne = np.vstack(self.dlne)
            return getattr(self, attr)
        elif attr in ['runtime', 'corehours', 'corehours_charged'] and self.out.exists:
            #run time as calculated from out file, in hours
            self.runtime: float = self.out.runtime
            self.corehours: float = self.runtime * np.prod(self.ncores)
            self.corehours_charged: float = self.runtime * self.ncores_charged
            if self.debug:
                self.log.debug(f"calc corehours: {time()-self.start}")
                self.start = time()
            return getattr(self, attr)
        raise AttributeError(f"this simulation has no attribute '{attr}'")

    def create(self) -> None:
        """docstring"""
        self.template.copy(self.path)
        system(f"chmod 755 {self.path}/dHybridR")

    def parse_input(self) -> None:
        """docstring"""
        self.input = dHybridRinput(self.path+"/input/input")
        if not self.input.exists:
            raise dHybridRInputError("")
        self.dt = self.input.dt
        if hasattr(self.input, 'niter'):
            self.niter: int = self.input.niter
            self.tend: float = self.niter*self.dt
        elif hasattr(self.input, 'tend'):
            self.tend: float = self.input.tend
            self.niter = int(self.tend // self.dt)
        else:
            raise AttributeError("input file has neither niter nor tend")
        self.size = self.input.boxsize
        self.dx: float = self.input.boxsize[0]/self.input.ncells[0]
        self.dy: float = self.input.boxsize[1]/self.input.ncells[1]
        self.dz: float = self.input.boxsize[2]/self.input.ncells[2] \
                         if len(self.input.boxsize)==3 else np.inf

    def run(self, initializer: dHybridRinitializer, submit_script: AnvilSubmitScript) -> None:
        """docstring"""
        initializer.prepare_simulation()
        submit_script.write()
        system(f"sh {submit_script.path}")

    def parse_output(self) -> None:
        """docstring"""
        self.out = dHybridRout(self.path+"/out")
        if self.debug:
            self.log.debug(f"read outfile: {time()-self.start:.1E} s")
            self.start = time()
        kwargs = {
            'caching':self.caching, 
            'verbose':self.verbose, 
            'parent':self, 
            'stats':Folder(f"{self.path}/stats")
        }
        if exists(p:=self.path + "/Output/Postfacto/"):
            for field in Folder(p).children:
                match field.children[0]:
                    case File():
                        # its a scalar field
                        sf = ScalarField(field.path, name=field.name, latex='post', **kwargs)
                        setattr(self, field.name, sf)
                    case Folder():
                        # its a vector field
                        vf = VectorField(field.path, name=field.name, latex='post', **kwargs)
                        setattr(self, field.name, vf)
        if exists(p:=self.path + "/Output/Fields/Magnetic/Total/"):
            self.B = VectorField(
                p, name="magnetic", latex="B", **kwargs
            )
            self.B.writer = dhybridr_field_writer
            if self.debug:
                self.log.debug(f"Δt - read B: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Fields/Electric/Total/"):
            self.E = VectorField(
                p, name="electric", latex="E", **kwargs
            )
            self.E.writer = dhybridr_field_writer
            if self.debug:
                self.log.debug(f"Δt - read E: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Fields/CurrentDens/"):
            self.J = VectorField(
                p, name="electric", latex="E", **kwargs
            )
            self.J.writer = dhybridr_field_writer
            if self.debug:
                self.log.debug(f"Δt - read E: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Phase/etx1/Sp01/"):
            self.etx1 = ScalarField(
                p, name='etx1', **kwargs
            )
            if self.debug:
                self.log.debug(f"Δt - read etx1: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Phase/p1x1/Sp01/"):
            self.pxx1 = ScalarField(
                p, name='pxx1', **kwargs
            )
            if self.debug:
                self.log.debug(f"Δt - read pxx1: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Phase/p2x1/Sp01/"):
            self.pyx1 = ScalarField(
                p, name='pyx1', **kwargs
            )
            if self.debug:
                self.log.debug(f"Δt - read pyx1: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Phase/p3x1/Sp01/"):
            self.pzx1 = ScalarField(
                p, name='pzx1', **kwargs
            )
            if self.debug:
                self.log.debug(f"Δt - read pzx1: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Phase/x3x2x1/Sp01/"):
            self.density = ScalarField(
                p, name="density", latex=r"$\rho$", **kwargs
            )
            if self.debug:
                self.log.debug(f"Δt - read density: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Phase/PressureTen/Sp01/xx/"):
            self.Pxx = ScalarField(
                p, name='Pxx', **kwargs
                )
            if self.debug:
                self.log.debug(f"Δt - read Pxx: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Phase/PressureTen/Sp01/yy/"):
            self.Pyy = ScalarField(
                p, name='Pyy', **kwargs
            )
            if self.debug:
                self.log.debug(f"Δt - read Pyy: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Phase/PressureTen/Sp01/zz/"):
            self.Pzz = ScalarField(
                p, name='Pzz', **kwargs
            )
            if self.debug:
                self.log.debug(f"Δt - read Pzz: {time()-self.start:.1E} s")
                self.start = time()
        if exists(p:=self.path + "/Output/Phase/FluidVel/Sp01/"):
            self.u = VectorField(
                p, name="bulkflow", latex="u", **kwargs
            )
            self.u.writer = dhybridr_field_writer
            if self.debug:
                self.log.debug(f"Δt - read u: {time()-self.start:.1E} s")
                self.start = time()
        if self.input.sp01.track_dump:
            self.sp01 = dHybridRspecies(self, 1)
        if self.debug:
            self.log.debug(f"Δt - set species: {time()-self.start:.1E} s")
            self.start = time()
        self.iter = np.array(iters(self))
        self.time = np.array(times(self))

    def save_field(self, field: ScalarField | VectorField) -> None:
        """docstring"""
        destination = self.output / f"Postfacto/{field.name}"
        system(f"mkdir -p {destination}")
        dhybridr_field_writer(field, destination)

    def magnetic_potential_extrema(self):
        """docstring"""
        n, x = np.inf, -np.inf
        for i in verbose_bar(range(len(self)), self.verbose, total=len(self)):
            # const = 0 if i==0 else -self.E.z[i-1][0,0]*self.dt
            potential = Az(self.B.x[i], self.B.y[i], dx=self.dx, dy=self.dy)
            yn = np.append(n, potential)
            n = np.nanmin(yn)
            # yx = np.append(x, potential)
            x = np.nanmax(yn)
        return n, x

class dHybridRgroup(SimulationGroup):
    def __init__(self, path, **sim_kwds):
        SimulationGroup.__init__(self, path, simtype=dHybridR, **sim_kwds)
