# Phase Transitions in Extended Gas Dynamics Copyright (C) 2025 D. Weniger
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import ufl

def sym(t):
    if len(t.ufl_shape) == 3:
        i, j, k = ufl.indices(3)
        sym_part = 1.0/6.0 * (t[i, j, k] + t[i, k, j] + t[j, i, k] + t[j, k, i] + 
                              t[k, i, j] + t[k, j, i])
        return ufl.as_tensor(sym_part, (i, j, k))
    elif len(t.ufl_shape) == 2:
        i, j = ufl.indices(2)
        sym_part = 1.0/2.0 * (t[i, j] + t[j, i])
        return ufl.as_tensor(sym_part, (i, j))

def stf(t):
    delta = ufl.Identity(t.ufl_shape[0])
    if len(t.ufl_shape) == 3:
        i, j, k, l = ufl.indices(4)
        sym_part = sym(t)[i, j, k]
        tr_part = 1.0/5.0 * (sym(t)[i, l, l] * delta[j, k] + 
                             sym(t)[l, j, l] * delta[i, k] + 
                             sym(t)[l, l, k] * delta[i, j])
        return ufl.as_tensor(sym_part - tr_part, (i, j, k))
    elif len(t.ufl_shape) == 2:
        i, j, k = ufl.indices(3)
        sym_part = sym(t)[i, j]
        tr_part = 1.0/3.0 * (sym(t)[k, k] * delta[i, j])
        return ufl.as_tensor(sym_part - tr_part, (i, j))

def lift_to_3D(t):
    return ufl.as_tensor([[t[0,0], t[0,1], 0.0           ],
                          [t[1,0], t[1,1], 0.0           ],
                          [0.0   , 0.0   , -t[0,0]-t[1,1]]])

def grad_3D(t):
    grad2d = ufl.grad(t)
    if len(t.ufl_shape) == 2:
        dim3 = ufl.as_tensor([[0, 0, 0], [0, 0, 0], [0, 0, 0]]) # gradient in z-direction set to zero
        grad3d = ufl.as_tensor([grad2d[:, :, 0], grad2d[:, :, 1], dim3[:, :]])
    elif len(t.ufl_shape) == 1:
        dim3 = ufl.as_vector([0, 0, 0])
        grad3d = ufl.as_vector([grad2d[:, 0], grad2d[:, 1], dim3[:]])
    return grad3d

def stfgrad(t):
    if len(t.ufl_shape) == 2:
        return stf(grad_3D(lift_to_3D(t)))
    elif len(t.ufl_shape) == 1:
        return stf(grad_3D(ufl.as_vector([t[0], t[1], 0])))
