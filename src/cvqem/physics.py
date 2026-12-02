"""System operators and sparse reaction-coordinate dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply


def destroy(n: int) -> sparse.csr_matrix:
    return sparse.diags(
        np.sqrt(np.arange(1, int(n), dtype=np.float64)),
        1,
        shape=(int(n), int(n)),
        format="csr",
        dtype=np.complex128,
    )


def _kron3(a: sparse.spmatrix, b: sparse.spmatrix, c: sparse.spmatrix) -> sparse.csr_matrix:
    return sparse.kron(sparse.kron(a, b, format="csr"), c, format="csr").tocsr()


def rho_to_vec(rho: np.ndarray) -> np.ndarray:
    return np.asarray(rho, dtype=np.complex128).ravel(order="F")


def vec_to_rho(vec: np.ndarray, dimension: int) -> np.ndarray:
    return np.asarray(vec, dtype=np.complex128).reshape((dimension, dimension), order="F")


def partial_trace_system(vec: np.ndarray, system_cutoff: int, rc_l_cutoff: int, rc_d_cutoff: int) -> np.ndarray:
    """Trace RC_L and RC_D from a column-major density vector."""
    dimension = int(system_cutoff) * int(rc_l_cutoff) * int(rc_d_cutoff)
    rho = vec_to_rho(vec, dimension)
    tensor_rho = rho.reshape(
        (system_cutoff, rc_l_cutoff, rc_d_cutoff,
         system_cutoff, rc_l_cutoff, rc_d_cutoff),
        order="C",
    )
    return np.einsum("abcdbc->ad", tensor_rho, optimize=True)


def coherent_ket(system_cutoff: int, alpha: complex) -> np.ndarray:
    values = np.empty(int(system_cutoff), dtype=np.complex128)
    values[0] = np.exp(-0.5 * abs(complex(alpha)) ** 2)
    for n in range(1, int(system_cutoff)):
        values[n] = values[n - 1] * complex(alpha) / np.sqrt(float(n))
    norm = np.linalg.norm(values)
    return values / max(norm, 1e-300)


@dataclass
class NMRCSystem:
    system_cutoff: int = 30
    rc_l_cutoff: int = 4
    rc_d_cutoff: int = 6
    K: float = 0.5
    omega: float = 1.0
    bath_cutoff: float | None = None
    system_hamiltonian_scale: float = 1.0

    def __post_init__(self) -> None:
        self.system_cutoff = int(self.system_cutoff)
        self.rc_l_cutoff = int(self.rc_l_cutoff)
        self.rc_d_cutoff = int(self.rc_d_cutoff)
        self.system_hamiltonian_scale = float(self.system_hamiltonian_scale)
        self.bath_cutoff = float(np.pi * self.K if self.bath_cutoff is None else self.bath_cutoff)
        one_s = sparse.eye(self.system_cutoff, format="csr", dtype=np.complex128)
        one_l = sparse.eye(self.rc_l_cutoff, format="csr", dtype=np.complex128)
        one_d = sparse.eye(self.rc_d_cutoff, format="csr", dtype=np.complex128)
        a_s_local = destroy(self.system_cutoff)
        a_l_local = destroy(self.rc_l_cutoff)
        a_d_local = destroy(self.rc_d_cutoff)
        self.a_sys = _kron3(a_s_local, one_l, one_d)
        self.n_sys = (self.a_sys.getH() @ self.a_sys).tocsr()
        self.a_rc_l = _kron3(one_s, a_l_local, one_d)
        self.a_rc_d = _kron3(one_s, one_l, a_d_local)
        self.dimension = self.system_cutoff * self.rc_l_cutoff * self.rc_d_cutoff
        self.identity = sparse.eye(self.dimension, format="csr", dtype=np.complex128)
        h_sys_local = self._build_system_hamiltonian(a_s_local)
        self.h_sys = _kron3(h_sys_local, one_l, one_d)
        self.h_rc = (self.bath_cutoff * (self.a_rc_l.getH() @ self.a_rc_l + self.a_rc_d.getH() @ self.a_rc_d)).tocsr()
        self.c_ops = (
            np.sqrt(self.bath_cutoff) * self.a_rc_l,
            np.sqrt(self.bath_cutoff) * self.a_rc_d,
        )
        self._liouvillian_cache: dict[tuple[int, float], sparse.csr_matrix] = {}

    def _build_system_hamiltonian(self, a: sparse.spmatrix) -> sparse.csr_matrix:
        n = (a.getH() @ a).tocsr()
        h = self.system_hamiltonian_scale * (
            -0.5 * self.K * (a.getH() @ a.getH() @ a @ a)
            + self.omega * n
            + self.omega * (a.getH() @ a.getH() + a @ a)
        )
        return h.tocsr()

    def hamiltonian(self, sign: int, gamma_loss: float) -> sparse.csr_matrix:
        gamma_loss = float(gamma_loss)
        gamma_deph = gamma_loss / 20.0
        g_l = np.sqrt(max(gamma_loss, 0.0) * self.bath_cutoff / 2.0)
        g_d = np.sqrt(max(gamma_deph, 0.0) * self.bath_cutoff / 2.0)
        h_int_l = g_l * (self.a_sys.getH() @ self.a_rc_l + self.a_sys @ self.a_rc_l.getH())
        h_int_d = g_d * self.n_sys @ (self.a_rc_d + self.a_rc_d.getH())
        return (float(sign) * self.h_sys + self.h_rc + h_int_l + h_int_d).tocsr()

    def liouvillian(self, sign: int, gamma_loss: float) -> sparse.csr_matrix:
        key = (int(sign), round(float(gamma_loss), 12))
        cached = self._liouvillian_cache.get(key)
        if cached is not None:
            return cached
        h = self.hamiltonian(sign, gamma_loss)
        identity = self.identity
        result = (
            -1j * (
                sparse.kron(identity, h, format="csr")
                - sparse.kron(h.transpose(), identity, format="csr")
            )
        ).tocsr()
        for collapse in self.c_ops:
            ldag_l = (collapse.getH() @ collapse).tocsr()
            result = (
                result
                + sparse.kron(collapse.conjugate(), collapse, format="csr")
                - 0.5 * sparse.kron(identity, ldag_l, format="csr")
                - 0.5 * sparse.kron(ldag_l.transpose(), identity, format="csr")
            ).tocsr()
        self._liouvillian_cache[key] = result
        return result


    def propagate_expm_times(
        self,
        rho_vector: np.ndarray,
        times: np.ndarray,
        sign: int,
        gamma_loss: float,
    ) -> np.ndarray:
        """Propagate a column-major density vector with expm_multiply."""
        value = np.asarray(rho_vector, dtype=np.complex128).reshape(-1)
        times = np.asarray(times, dtype=np.float64)
        if times.ndim != 1 or len(times) == 0 or abs(float(times[0])) > 1e-12:
            raise ValueError("times must be a non-empty array starting at zero")
        if np.any(np.diff(times) < -1e-12):
            raise ValueError("times must be non-decreasing")
        operator = self.liouvillian(sign, gamma_loss)
        if len(times) == 1:
            return value[None, :].copy()
        uniform = np.allclose(np.diff(times), np.diff(times)[0], rtol=1e-10, atol=1e-12)
        if uniform:
            result = expm_multiply(
                operator,
                value,
                start=0.0,
                stop=float(times[-1]),
                num=len(times),
                endpoint=True,
                traceA=0.0,
            )
            return np.asarray(result, dtype=np.complex128)
        return np.stack(
            [value if time <= 1e-15 else expm_multiply(operator * float(time), value, traceA=0.0) for time in times],
            axis=0,
        )


    def propagate_times(self, rho_vector, times, sign, gamma_loss, max_step=0.01, backend="expm"):
        if backend != "expm":
            raise ValueError("The RC solver uses the expm backend")
        return self.propagate_expm_times(rho_vector, times, sign, gamma_loss)

    def fiducial_times(
        self,
        rho_vector: np.ndarray,
        total_times: np.ndarray,
        gamma_loss: float,
        max_step: float,
        backend: str = "expm",
    ) -> np.ndarray:
        """One forward trajectory, then one reverse trajectory per midpoint."""
        total_times = np.asarray(total_times, dtype=np.float64)
        half_times = 0.5 * total_times
        forward = self.propagate_times(
            rho_vector, half_times, +1, gamma_loss, max_step, backend
        )
        outputs = np.empty_like(forward)
        for index, half_time in enumerate(half_times):
            if half_time <= 1e-15:
                outputs[index] = rho_vector
            else:
                outputs[index] = self.propagate_times(
                    forward[index], np.asarray([0.0, half_time]), -1, gamma_loss, max_step, backend
                )[-1]
        return outputs


    def direct_times(
        self,
        rho_vector: np.ndarray,
        times: np.ndarray,
        gamma_loss: float,
        max_step: float,
        backend: str = "expm",
    ) -> np.ndarray:
        return self.propagate_times(rho_vector, times, +1, gamma_loss, max_step, backend)


def coherent_total_density_vector(system: NMRCSystem, alpha: complex) -> np.ndarray:
    psi = np.kron(
        np.kron(coherent_ket(system.system_cutoff, alpha), coherent_ket(system.rc_l_cutoff, 0.0)),
        coherent_ket(system.rc_d_cutoff, 0.0),
    )
    return rho_to_vec(np.outer(psi, psi.conjugate()))


def qutip_density_to_vector(qobj) -> np.ndarray:
    values = np.asarray(qobj.full(), dtype=np.complex128)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values @ values.conjugate().T
    return rho_to_vec(values)


def markov_operators(benchmark, cutoff=15):
    """Return a, number, H and the five loss rates for a Markovian example."""
    import qutip as qt
    a = qt.destroy(cutoff)
    number = a.dag() * a
    if benchmark == 'kerr':
        h = 1.2 * a.dag() ** 2 * a ** 2
        rates = np.array([.3, .4, .5, .6, .7])
    elif benchmark == 'squeezing':
        h = -.25 * a.dag() ** 2 * a ** 2 + number + a.dag() ** 2 + a ** 2
        rates = np.array([.3, .4, .5, .6, .7]) / 3
    else:
        raise ValueError(benchmark)
    return a, number, h, rates


def markov_collapse_ops(rate, a, number):
    return [np.sqrt(rate) * a, np.sqrt(rate / 20) * number] if rate else []
