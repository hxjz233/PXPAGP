"""Memory-saving sparse solves for the OBC Gamma_I calculation."""

import ctypes as ct

from scipy.sparse import triu

from audit_surace_finite_coupling import PardisoPencil, np


class PositiveFactor(PardisoPencil):
    """Factor only the upper triangle of a real positive-definite matrix."""

    def __init__(self, matrix):
        upper = triu(matrix, format="csr")
        super().__init__(upper, upper * 0.)

    def call(self, phase, rhs):
        error = ct.c_int64(0)
        output = np.empty_like(rhs)
        scalar = [ct.c_int64(value) for value in (1, 1, 2, phase, self.n)]
        pointers = [array.ctypes.data for array in (self.data, self.indptr, self.indices, self.permutation)]
        count = ct.c_int64(1 if rhs.ndim == 1 else rhs.shape[1])
        message = ct.c_int64(0)
        self.pardiso(self.handle, *(ct.byref(value) for value in scalar), *pointers, ct.byref(count),
                     self.iparm.ctypes.data, ct.byref(message), rhs.ctypes.data, output.ctypes.data,
                     ct.byref(error))
        if error.value:
            raise ArithmeticError(f"Symmetric PARDISO phase {phase} failed with error {error.value}"
                                  f" (memory estimates KiB {self.iparm[14:17].tolist()})")
        return output
