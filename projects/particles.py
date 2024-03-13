import numpy as np
import numpy.random as nrand
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from IPython.display import HTML
from typing import Tuple

class Simulation:
    def __init__(self,
                 num_particles:int,
                 effect_radius:int,
                 bound_dim:int,
                 gravity:float=9.81,
                 fps:int=30,
                 k:float=0.004,
                 k_near:float=0.01,
                 base_pressure:float=10.0,
                 visc_param_0:float=0.001,
                 visc_param_1:float=0.0,
                 hash_table_len:int=10000) -> None:

        self.dt = 1.0/fps
        self.points, self.velocities, self.radius = self.__build__(num_particles,
                                                                   effect_radius,
                                                                   bound_dim)
        self.hash_len = hash_table_len
        self.hash_values, self.hash_sorted, self.hash_keys  = self.__grid_hash__()
        self.gravity = np.array([0.0, gravity, 0.0], dtype=np.float32)
        self.k, self.k_near, self.p0 = k, k_near, base_pressure
        self.displacement = np.zeros_like(self.points, dtype=np.float32)
        # Viscosity Parameters
        self.sigma = visc_param_0
        self.beta = visc_param_1

    def __build__(self, n, r, b):
        points = nrand.random((n, 1, 3)).astype(np.float32) * b
        points = np.full_like(points, [1, 1, 0]) * points
        velocities = np.full_like(points, 0.0, dtype=np.float32)
        radius = r

        return points, velocities, radius

    def __grid_hash__(self):
        values = np.full(self.points.shape[0], np.Inf, dtype=np.int32)
        keys = np.full(self.hash_len, np.Inf, dtype=np.int32)
        for i, point in enumerate(self.points):

            cell = self.position_to_cell(point[0], self.radius)
            curr_hash = self.hash_cell(cell, self.hash_len)

            values[i] = curr_hash

        sorted = np.argsort(values)
        prev = None

        for i, value in enumerate(values):
            if value != prev:
                keys[value] = i
            prev = value

        return values, sorted, keys

    def points_in_cell(self, cell:NDArray):
        cell_hash = self.hash_cell(cell, self.hash_len)
        return np.where(self.hash_values == cell_hash)

    def get_neighbors(self, i):
        for offset in self.get_offset(self.points[i]):
            ## print(f"get_neighbors:\n\tpoint[{i}]: {self.points[i]}\n\toffset: {offset}")
            neighbors = self.points_in_cell(offset)[0]
            if neighbors.shape[0] == 0:
                continue
            for j in neighbors:
                if i == j:
                    continue
                yield j

    def step(self):
        ## print(f"start pos: {self.points[0]}")
        self.velocities -= self.dt * self.gravity
        # Apply Viscosity
        for i, _ in enumerate(self.points):
            for j in self.get_neighbors(i):
                im_i, im_j = self.update_viscosity(i, j)
                self.velocities[i] = im_i
                self.velocities[j] = im_j

        previous = self.points
        self.points = self.points + self.velocities * self.dt

        # Density Relaxation
        self.displacement = np.full_like(self.points, 0.0, dtype=np.float32)
        for i, x_i in enumerate(self.points):
            ## print(f"i: {i}, x_i: {x_i}")
            d_x = np.zeros_like(x_i, dtype=np.float32)
            for j in self.get_offset(x_i):
                ## print(f"j: {j}")
                k = self.points_in_cell(j)
                if self.points[k[0]].shape[0] == 0:
                    continue
                else:
                    for n in k[0]:
                        ## print(f"i: {i} -> n: {n}")
                        if i == n:
                            continue
                        d_i = self.get_displacement(x_i, self.points[n])
                        self.displacement[i] = d_i
                        self.points[n] = self.points[n] + d_i/2
                        d_x += d_x - d_i/2
                self.points[i] = self.points[i] + d_x

        self.velocities = (self.points - previous)/self.dt
        self.points, self.velocities = self.lower_pass(self.points, self.velocities)
        self.points, self.velocities = self.upper_pass(self.points, self.velocities)

    def get_offset(self, origin, kernel_size:Tuple=(3, 3)):
        for j in range(kernel_size[1]):
            y_offset = (j - int(kernel_size[1]/2)) * -self.radius
            for i in range(kernel_size[0]):
                x_offset = (i - int(kernel_size[0]/2)) * self.radius
                offset = self.position_to_cell(np.array([x_offset, y_offset, 0.0], dtype=np.float32) + origin, self.radius) 
                yield offset * np.array([[1, 1, 0]], dtype=np.float32)

    def position_to_cell(self, position: NDArray, cell_size:int):
        return np.ceil((position / cell_size)) * cell_size - cell_size/2

    def hash_cell(self, cell:NDArray, length:int) -> int:
        cell = cell.flatten()
        return (int(cell[0] * 6617) + int(cell[1] * 991131)) % length

    def get_displacement(self, 
                         x_i:NDArray,
                         x_j:NDArray):
        r = (x_i - x_j)
        r_ij = np.sqrt(r[0].dot(r[0]))
        if r_ij > self.radius:
            return np.zeros_like(x_i)
        p_i, p_n = self.calc_density(r_ij)
        d = self.calc_displacement(r_ij, p_i, p_n) * (r / r_ij)

        return d

    def calc_density(self,
                     r_ij,
                     base_dim:int=30,
                     k:float=0.004,
                     k_near:float=0.01,
                     p_0:float=10.0):

        p_i = (1 - r_ij/base_dim)**2
        p_near = (1 - r_ij/base_dim)**3

        return k * (p_i - p_0), k_near * p_near

    def calc_displacement(self,
                          r_ij,
                          p_i:float,
                          p_near:float):

        q = r_ij / self.radius
        return self.dt**2 * (p_i * (1 - q) + p_near * (1 - q)**2)

    def calc_viscosity(self,
                  q:float,
                  u_ij:NDArray,
                  v_i:NDArray,
                  v_j:NDArray):
        u = (v_i - v_j) * u_ij
        if np.any(u > 0):
           # print(f"calc_viscosity:")
           # print(f"\tdt * (1 - {q})(o * {u} + B{u}**2) * {u_ij}")
            impulse = self.dt * (1 - q) * (self.sigma * u + self.beta * u**2) * u_ij
           # print(f"\tcalc_viscosity: {impulse}")
            return impulse
        return np.zeros_like(v_i)

    def update_viscosity(self,
                         i:int,
                         j:int):
        x_i, x_j = self.points[i], self.points[j]
        v_i, v_j = self.velocities[i], self.velocities[j]
        r_ij = self.distance(x_i, x_j)
        u_ij = (x_j - x_i) / r_ij
        q = r_ij / self.radius

        impulse_i = np.zeros_like(v_i)
        impulse_j = np.zeros_like(v_j)
        if q < 1:
           # print(f"update_viscosity:\n\t[i, j]: [{i}, {j}]")
           # print(f"\tpoints[{i}] = {self.points[i]}")
           # print(f"\tpoints[{j}] = {self.points[j]}")
            visc_impulse = self.calc_viscosity(q,
                                               u_ij,
                                               v_i,
                                               v_j)
            if np.any(np.abs(visc_impulse) > 0):
                impulse_i = v_i - visc_impulse/2
                impulse_j = v_j + visc_impulse/2

        return impulse_i, impulse_j

    def distance(self,
                 x_i:NDArray,
                 x_j:NDArray):
        return np.sqrt((x_j - x_i)[0].dot((x_j - x_i)[0]))

    def lower_boundary_check(self, x):
        lower = np.where(np.logical_or(x[:,:,0] < 0, x[:,:,1] < 0))
        return lower

    def upper_boundary_check(self, x, bounds):
        upper_x = np.where(x[:,:,0] - bounds[0] > 0)
        upper_y = np.where(x[:,:,1] - bounds[1] > 0)
        return upper_x, upper_y

    def upper_pass(self, x, v):
        x_n = np.where(x[:,:,0] - 256 > 0)
        y_n = np.where(x[:,:,1] - 256 > 0)


        b_x = np.array([[256, 0, 0]], dtype=np.float32)
        b_y = np.array([[0, 256, 0]], dtype=np.float32)

        x_sign = np.sign(x[x_n] - b_x) * -1
        y_sign = np.sign(x[y_n] - b_y) * -1

        x[x_n] = b_x - (x[x_n] - b_x)
        x[y_n] = b_y - (x[y_n] - b_y)
        v[x_n] = v[x_n] * x_sign
        v[y_n] = v[y_n] * y_sign

        return x, v

    def lower_pass(self, x, v):
        x_n = self.lower_boundary_check(x)
        sign = np.sign(x[x_n])
        x[x_n] = x[x_n] * sign
        v[x_n] = v[x_n] * sign

        return x, v


    def unit_vector(self, i:NDArray, j:NDArray):
        x = j - i
        return x / np.sqrt(x[0].dot(x[0]))


def plot(points, **kwargs):
    fig, ax = plt.subplots(1, 1, figsize=(5,5))
    
    ax.set(
            xlim=[0, 256],
            ylim=[0, 256]
            )
    if 'cells' in kwargs.keys():
        cells = kwargs['cells']
        ax.scatter(cells[:,:,0], cells[:,:,1], s=300, alpha=0.2, marker='s', color="red")
    draw = ax.scatter(points[:,:,0], points[:,:,1])

    return fig, ax, draw
