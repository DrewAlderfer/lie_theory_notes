from typing import Union
import numpy as np
from numpy.typing import NDArray

from projects.particles import Tuple


class SimState:
    def __init__(self, seed=42, **kwargs):
        self.seed = seed
        self._positions, self._velocities = self.__build__(seed, **kwargs)

    def __build__(self, seed, **kwargs) -> Tuple[NDArray, NDArray]:
        n = kwargs['num_particles']
        b = kwargs['bound_dim']

        nrand = np.random.default_rng(seed=seed)
        positions = nrand.random((n, 1, 3)).astype(np.float32) * b
        positions = np.full_like(positions, [1, 1, 0]) * positions
        velocities = np.full_like(positions, [0.0, 0.0, 0.0], dtype=np.float32)

        return positions, velocities

    def __call__(self):
        return self._positions.copy(), self._velocities.copy()

    def update(self, positions, velocities):
        self._positions = positions
        self._velocities = velocities

    def reset(self, seed, **kwargs):
        self.positions, self.velocities = self.__build__(seed, **kwargs)

        return self

class SpatialHash:
    def __init__(self, cell_dim, table_len:int=10000):
        self.cell_dim = cell_dim
        self.hash_len = table_len
        self.values:NDArray

    def __call__(self,
                 coords:NDArray):
        self.values = np.full(coords.shape[0], np.NAN, dtype=np.int32)
        for i, coord in enumerate(coords):

            cell = self.coord_to_cell(coord[0])
            curr_hash = self.hash_cell(cell)

            if not curr_hash:
                continue
            self.values[i] = curr_hash

        return self

    def __getitem__(self, coord:NDArray) -> Union[NDArray, None]:
        return np.asarray(self.values == self.hash_cell(coord)).nonzero()[0]

    def coord_to_cell(self, coord: NDArray):
        return np.ceil((coord / self.cell_dim)) * self.cell_dim - self.cell_dim/2

    def hash_cell(self, cell:NDArray) -> Union[int, None]:
        if np.any(np.equal(cell, np.NAN)) or np.any(cell == np.Inf):
            return None
        if len(cell.shape) > 1:
            cell = cell.flatten()
        # return
        return (int(cell[0] * 6617) + int(cell[1] * 991131)) % self.hash_len

class SimParams:
    def __init__(self, **kwargs):
        self.dt = 1 / kwargs['fps']
        self.r  = kwargs['effect_radius']
        self.bound_dim = kwargs['bound_dim']
        self.gravity = np.array([[0.0, kwargs['gravity'], 0.0]], dtype=np.float32)
        self.damping = kwargs['damping']
        self.p_k = kwargs['press_const']
        self.np_k = kwargs['n_press_const']
        self.p_0 = kwargs['base_pressure']
        self.k_spring = kwargs['k_spring']
        self.alpha = kwargs['spring_alpha']
        self.gamma = kwargs['spring_yield']
        self.sigma = kwargs['visc_param_0']
        self.beta = kwargs['visc_param_1']

class FluidSim:
    def __init__(self,
                 num_particles:int=100,
                 effect_radius:int=40,
                 bound_dim:int=256,
                 gravity:float=9.81,
                 damping:float=0.75,
                 fps:int=30,
                 k:float=0.004,
                 k_near:float=0.01,
                 base_pressure:float=10.0,
                 k_spring:float = 0.3,
                 spring_yield:float = 0.2,
                 spring_alpha:float = 0.3,
                 visc_param_0:float=0.0,
                 visc_param_1:float=0.01,
                 state_seed:int=42,
                 hash_table_len:int=10000):

        self.params = {
                "num_particles": num_particles,
                "effect_radius": effect_radius,
                "bound_dim":     bound_dim,
                "gravity":       gravity,
                "damping":       damping,
                "fps":           fps,
                "press_const":   k,
                "n_press_const": k_near,
                "base_pressure": base_pressure,
                "k_spring":      k_spring,
                "spring_alpha":  spring_alpha,
                "spring_yield":  spring_yield,
                "visc_param_0":  visc_param_0,
                "visc_param_1":  visc_param_1
                }
        self.state = SimState(state_seed, **self.params)
        self.hash = SpatialHash(effect_radius, hash_table_len)
        self.param = SimParams(**self.params)

    def step(self):
        positions, velocities = self.state()
        self.hash(positions)

        springs = np.zeros((positions.shape[0], positions.shape[0]), dtype=np.float32)

        velocities -= self.param.gravity * self.param.dt

        for i, x_i in enumerate(positions):
            for j in self.neighbors(i, x_i):
                x_j = positions[j]
                r_ij = distance(x_i, x_j)
                q =  r_ij / self.param.r
                if q < 1:
                    x_ij = unit_vector(x_j - x_i)
                    u = (velocities[i] - velocities[j])[0].dot(x_ij[0])
                    if np.any(np.logical_or(u == np.NAN, u == np.Inf)):
                        print(f"vel[{i}]: {velocities[i]}\nvel[{j}]: {velocities[j]}")
                        print(f"u: {u}\n")
                    if np.any(u > 0):
                        impulse = viscosity_impulse(q,
                                                    u,
                                                    x_ij,
                                                    self.param.sigma,
                                                    self.param.beta,
                                                    self.param.dt)
                        velocities[i] = velocities[i] - impulse/2
                        velocities[j] = velocities[j] + impulse/2

        previous = positions.copy()
        positions = positions + self.param.dt * velocities

        for i, x_i in enumerate(positions):
            j = i + 1
            for j in self.neighbors(i, x_i):
                x_j = positions[j]
                r_ij = distance(x_i, x_j)
                q =  r_ij / self.param.r
                if q < 1:
                    b, a = spring_pair(i, j)
                    if np.all(springs[a, b] == 0):
                        l_ij = self.param.r
                    else:
                        l_ij = springs[a, b]
                    d_spring = self.param.gamma * l_ij
                    if r_ij > d_spring + l_ij:
                        springs[a, b] += self.param.dt * self.param.alpha * (r_ij - l_ij - d_spring)
                    elif r_ij < l_ij - d_spring:
                        springs[a, b] -= self.param.dt * self.param.alpha * (l_ij - d_spring - r_ij)

        a, b = np.asarray(springs > 0).nonzero()
        for i, j in zip(a, b):
            x_i = positions[i]
            x_j = positions[j]
            # if np.any(x_i == np.NAN) or np.any(x_j == np.NAN):
            #     continue
            l_ij = springs[i, j]
            if l_ij > self.param.r:
                springs[i, j] = np.zeros_like(l_ij)
                continue
            spring_dis = self.param.dt**2 * (1 - l_ij/self.param.r) * (l_ij - distance(x_i, x_j)) * unit_vector((x_j - x_i))
            positions[j] += spring_dis / 2
            positions[i] -= spring_dis / 2

        for i, x_i in enumerate(positions):
            # if np.any(x_i == np.NAN):
            #     continue
            p_i = 0
            p_n = 0
            for j in self.neighbors(i, x_i):
                x_j = positions[j]
                r_ij = distance(x_i, x_j)
                q = r_ij / self.param.r
                if q < 1:
                    p_i += (1 - q)**2
                    p_n += (1 - q)**3
            p_I = self.param.p_k * (p_i - self.param.p_0)
            p_N = self.param.np_k * (p_n - self.param.p_0)
            d_x = np.zeros_like(x_i)
            for j in self.neighbors(i, x_i):
                x_j = positions[j]
                r_ij = distance(x_i, x_j)
                q = r_ij / self.param.r
                if q < 1:
                    dis = displacement(q, unit_vector((x_j - x_i)), p_I, p_N, self.param.dt)
                    positions[j] += dis/2
                    d_x -= dis/2
            positions[i] += d_x

        positions, previous, damped = self.handle_boundaries(positions, previous)

        velocities = (positions - previous) / self.param.dt
        velocities[damped] = velocities[damped] * self.param.damping

        self.state.update(positions, velocities)

        return self


    def neighbors(self, i, coord):
        for offset in self.get_offset(coord):
            ## print(f"get_neighbors:\n\tpoint[{i}]: {self.points[i]}\n\toffset: {offset}")
            neighbors = self.hash[offset]
            if not isinstance(neighbors, np.ndarray) or neighbors.shape[0] == 0:
                continue
            for j in neighbors:
                if i == j:
                    continue
                if i > j:
                    continue
                yield j

    def get_offset(self, origin, kernel_size:Tuple=(3, 3)):
        for j in range(kernel_size[1]):
            y_offset = (j - int(kernel_size[1]/2)) * -self.param.r
            for i in range(kernel_size[0]):
                x_offset = (i - int(kernel_size[0]/2)) * self.param.r
                offset = self.hash.coord_to_cell(np.array([x_offset, y_offset, 0.0], dtype=np.float32) + origin) 
                yield offset * np.array([[1, 1, 0]], dtype=np.float32)

    def handle_boundaries(self, positions, previous):
        sign = np.sign(positions)
        positions = sign * positions
        previous = sign * previous


        bound = self.param.bound_dim

        b_xy = np.full_like(positions, [bound, bound, 0], dtype=np.float32)
        d_xy = b_xy - positions
        dp_xy = b_xy - previous
        check_xy = np.sign(d_xy)
        over = np.asarray(check_xy < 0).nonzero()
        damped = np.asarray(np.logical_or(np.any(positions < 0), check_xy < 0)).nonzero()

        positions[over] = positions[over] + (2 * d_xy[over])
        previous[over] = previous[over] + (2 * dp_xy[over])

        return positions, previous, damped

def displacement(q:float,
                 x_ij:NDArray,
                 p_i:NDArray,
                 p_n:NDArray,
                 dt:float):
    return dt**2 * (p_i * (1 -q) + p_n * (1 - q)**2) * x_ij


def distance(x_i:NDArray, x_j:NDArray)->float:
    return np.sqrt((x_j - x_i)[0].dot((x_j - x_i)[0]))

def unit_vector(vec:NDArray):
    return vec / np.sqrt(vec[0].dot(vec[0]))

def viscosity_impulse(q:float,
                      u:float,
                      x_ij:NDArray,
                      sigma:float,
                      beta:float,
                      dt:float):
    return dt * (1 - q) * (sigma * u + beta * u**2) * x_ij

def calc_density(p_i:float,
                 p_0:float,
                 p_n:float,
                 k:float,
                 k_near:float):
    return k * (p_i - p_0), k_near * p_n

def spring_pair(i:int, j:int) -> Tuple[int, int]:
    return upper_pair((i, j))

def upper_pair(pair:Tuple[int, int]) -> Tuple[int, int]:
    return np.max(pair), np.min(pair)
