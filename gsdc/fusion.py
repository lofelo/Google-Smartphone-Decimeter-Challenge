"""Satellites and motion sensors together: solves the whole trip at once as a factor graph.

Every second has 16 unknowns: position, velocity, attitude, biases of the accelerometer and of the
gyroscope, and receiver clock. Some more are shared by the whole trip (the border of the system):
offsets between signals, time offset of the sensors, drift between the code and phase clocks, and
scale of the gyroscope. Each iteration solves a block tridiagonal system with a border.
"""

import numba as nb
import numpy as np

from . import float_solver
from .common import C, OMGE, Renu, ecef2llh, load
from .observations import closest, georange

# Unknowns of a second, groups of signals and size of the border: 0-6 offsets between signals, 7
# time offset of the sensors, 8 drift between clocks, 9-11 scale of the gyroscope
N, NG, M = 16, 7, 12

OPT = dict(
    imu=True,  # use the motion sensors
    iters=12,  # maximum number of iterations
    prior=(),  # more factors for the position: lanes, carrier phase...
    elmin=8.0,  # lowest elevation of the satellites (degrees)
    cnmin=17.0,  # lowest signal strength (dB-Hz)
    kP=1.0,  # robust limit of the code (sigmas)
    Lc=4.0,  # the code counts less below this speed (m/s), as its errors repeat
    v0=0.2,  # lowest speed for that (m/s)
    sT=1.0,  # noise of the phase changes (factor)
    kT=2.0,  # robust limit of the phase changes (sigmas)
    sD=1.0,  # noise of the Doppler (factor)
    kD=2.0,  # robust limit of the Doppler (sigmas)
    kA=0.05,  # more noise in the Doppler when the car accelerates
    sc=0.05,  # tie between the code and phase clocks (m)
    slip=10.0,  # noise of the phase after a cycle slip (factor)
    sg=0.0007,  # noise of the gyroscope (rad/s)
    sa=0.05,  # noise of the accelerometer (m/s2)
    si=0.03,  # more noise in the position given by the sensors (m)
    skg=0.01,  # uncertainty in the scale of the gyroscope
    kI=3.0,  # robust limit of the sensors (sigmas)
    rba=2.5e-3,  # drift of the bias of the accelerometer
    rbg=1e-5,  # drift of the bias of the gyroscope
    veto=0.03,  # it is not a stop if the phase moves more than this in a second (m)
)

# Phones whose code and phase clocks are not tied together
NOLINK = "sm-a325f", "samsunga32"

# Noise of the gyroscope of each phone (factor)
SG = {
    "sm-g988b": 5.0, "samsunga325g": 5.0, "samsunga32": 5.0, "sm-a217m": 4.0, "sm-a505g": 4.0,
    "sm-a505u": 4.0, "sm-a205u": 2.5, "sm-a600t": 2.5, "sm-g955f": 2.5, "samsungs21ultra": 2.5,
    "sm-s908b": 1.4, "samsungs22ultra": 1.4,
}

# Delay of the Doppler (s)
LAG = {
    "sm-a205u": 0.1, "sm-a217m": 0.1, "sm-a505g": 0.1, "sm-a505u": 0.1, "sm-a600t": 0.1,
    "sm-s908b": 0.06, "samsungs22ultra": 0.05, "sm-a325f": 0.06, "samsunga325g": 0.05,
    "samsunga32": 0.05, "sm-a226b": 0.05,
}

# Drift of the sensor clock with respect to GNSS time (s/s)
RATE = {"pixel6pro": -16.5e-6, "pixel7pro": -15.3e-6, "pixel7": -15.3e-6, "pixel5": 2.8e-6}


@nb.njit(cache=True)
def skew(a):
    """Cross product as a matrix."""
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


@nb.njit(cache=True)
def Exp(w):
    """Rotation vector to rotation matrix."""
    t2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
    K = skew(w)
    t = np.sqrt(t2)
    if t < 1e-7:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(t) / t * K + (1 - np.cos(t)) / t2 * (K @ K)


@nb.njit(cache=True)
def Log(R):
    """Rotation matrix to rotation vector."""
    c = min(1.0, max(-1.0, (R[0, 0] + R[1, 1] + R[2, 2] - 1) / 2))
    t = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * 0.5 if t < 1e-6 else v * (t / (2 * max(np.sin(t), 1e-9)))


@nb.njit(cache=True)
def Jri(w):
    """Inverse of the right Jacobian of a rotation."""
    t2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
    K = skew(w)
    t = np.sqrt(t2)
    if t < 1e-5:
        return np.eye(3) + 0.5 * K
    return np.eye(3) + 0.5 * K + (1 / t2 - (1 + np.cos(t)) / (2 * t * np.sin(t))) * (K @ K)


@nb.njit(cache=True)
def _mm(A, B, o):
    """Product of 3x3 matrices, o = A B."""
    for i in range(3):
        for j in range(3):
            o[i, j] = A[i, 0] * B[0, j] + A[i, 1] * B[1, j] + A[i, 2] * B[2, j]


@nb.njit(cache=True)
def _exp(x, y, z, o, J):
    """Rotation matrix o and right Jacobian J of a small rotation."""
    t2 = x * x + y * y + z * z
    a = 1 - t2 / 6 + t2 * t2 / 120
    b = 0.5 - t2 / 24 + t2 * t2 / 720
    c = 1.0 / 6 - t2 / 120
    xx, yy, zz, xy, xz, yz = x * x, y * y, z * z, x * y, x * z, y * z
    o[0, 0] = 1 - b * (yy + zz)
    o[1, 1] = 1 - b * (xx + zz)
    o[2, 2] = 1 - b * (xx + yy)
    o[0, 1] = b * xy - a * z
    o[1, 0] = b * xy + a * z
    o[0, 2] = b * xz + a * y
    o[2, 0] = b * xz - a * y
    o[1, 2] = b * yz - a * x
    o[2, 1] = b * yz + a * x
    J[0, 0] = 1 - c * (yy + zz)
    J[1, 1] = 1 - c * (xx + zz)
    J[2, 2] = 1 - c * (xx + yy)
    J[0, 1] = c * xy + b * z
    J[1, 0] = c * xy - b * z
    J[0, 2] = c * xz - b * y
    J[2, 0] = c * xz + b * y
    J[1, 2] = c * yz + b * x
    J[2, 1] = c * yz - b * x


@nb.njit(cache=True)
def preint(dth, dvv, hh, i0, ba, bg, kg):
    """Adds up the sensor increments of each second, with their derivatives (biases)."""
    K = len(i0) - 1
    dR = np.zeros((K, 3, 3))
    dV = np.zeros((K, 3))
    dP = np.zeros((K, 3))
    T = np.zeros(K)
    JR = np.zeros((K, 3, 6))
    JV = np.zeros((K, 3, 9))
    JP = np.zeros((K, 3, 9))
    Rm = np.zeros((3, 3))
    E = np.zeros((3, 3))
    J = np.zeros((3, 3))
    H = np.zeros((3, 3))
    Q = np.zeros((3, 3))
    aR = np.zeros((3, 3))
    sk = np.zeros((3, 3))
    w = np.zeros(3)
    a = np.zeros(3)
    tmp = np.zeros((3, 6))
    da = np.zeros(3)
    for k in range(K):
        R = np.eye(3)
        V = dV[k]
        P = dP[k]
        t = 0.0
        jR = JR[k]
        jV = JV[k]
        jP = JP[k]
        for n in range(i0[k], i0[k + 1]):
            h = hh[n]
            for i in range(3):
                w[i] = dth[n, i] * (1 - kg[i]) - bg[k, i] * h
                a[i] = dvv[n, i] - ba[k, i] * h
            _exp(0.5 * w[0], 0.5 * w[1], 0.5 * w[2], H, J)
            _mm(R, H, Rm)
            for i in range(3):
                da[i] = Rm[i, 0] * a[0] + Rm[i, 1] * a[1] + Rm[i, 2] * a[2]
            sk[0, 1] = -a[2]
            sk[0, 2] = a[1]
            sk[1, 0] = a[2]
            sk[1, 2] = -a[0]
            sk[2, 0] = -a[1]
            sk[2, 1] = a[0]
            _mm(Rm, sk, aR)
            for i in range(3):
                P[i] += V[i] * h + 0.5 * da[i] * h
                for j in range(9):
                    jP[i, j] += jV[i, j] * h
                for j in range(3):
                    jP[i, 3 + j] -= 0.5 * Rm[i, j] * h * h
                for j in range(6):
                    x = aR[i, 0] * jR[0, j] + aR[i, 1] * jR[1, j] + aR[i, 2] * jR[2, j]
                    q = j if j < 3 else j + 3
                    jP[i, q] -= 0.5 * x * h
                    jV[i, q] -= x
                for j in range(3):
                    jV[i, 3 + j] -= Rm[i, j] * h
                V[i] += da[i]
            _exp(w[0], w[1], w[2], E, J)
            for i in range(3):
                for j in range(6):
                    tmp[i, j] = E[0, i] * jR[0, j] + E[1, i] * jR[1, j] + E[2, i] * jR[2, j]
                for j in range(3):
                    tmp[i, j] -= J[i, j] * h
                    tmp[i, 3 + j] -= J[i, j] * dth[n, j]
            jR[:] = tmp
            _mm(R, E, Q)
            R[:] = Q
            t += h
        dR[k] = R
        T[k] = t
    return dR, dV, dP, T, JR, JV, JP


@nb.njit(cache=True)
def gnss(sE, svE, sag, PC, WP, kP, dL, WT, kT, DC, WD, kD, grp, wc, p, v, c, bd, A, B, g, G, D, h):
    """Adds code, Doppler and phase changes to the system."""
    K, S = PC.shape
    rho = np.zeros((K, S))
    U = np.zeros((K, S, 3))
    for k in range(K):
        for s in range(S):
            if np.isfinite(sE[k, s, 0]):
                d0 = sE[k, s, 0] - p[k, 0]
                d1 = sE[k, s, 1] - p[k, 1]
                d2 = sE[k, s, 2] - p[k, 2]
                r = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                rho[k, s] = r
                U[k, s, 0] = d0 / r
                U[k, s, 1] = d1 / r
                U[k, s, 2] = d2 / r
    for k in range(K):
        # Code
        for s in range(S):
            if WP[k, s] <= 0:
                continue
            gi = grp[s]
            e = PC[k, s] - rho[k, s] - c[k] - bd[gi]
            w = WP[k, s]
            w = w / (1 + e * e * w / (kP * kP))
            u = U[k, s]
            for i in range(3):
                for j in range(3):
                    A[k, i, j] += w * u[i] * u[j]
                A[k, i, 15] -= w * u[i]
                A[k, 15, i] -= w * u[i]
                g[k, i] -= w * u[i] * e
                G[k, i, gi] -= w * u[i]
            A[k, 15, 15] += w
            g[k, 15] += w * e
            G[k, 15, gi] += w
            D[gi, gi] += w
            h[gi] += w * e

        # Doppler
        n = 0
        md = 0.0
        ed = np.zeros(S)
        wd = np.zeros(S)
        for s in range(S):
            if WD[k, s] <= 0:
                continue
            u = U[k, s]
            ed[s] = (
                DC[k, s]
                - sag[k, s]
                - (
                    u[0] * (svE[k, s, 0] - v[k, 0])
                    + u[1] * (svE[k, s, 1] - v[k, 1])
                    + u[2] * (svE[k, s, 2] - v[k, 2])
                )
            )
            wd[s] = WD[k, s]
            n += 1
        if n >= 2:
            md = np.median(ed[wd > 0])
            for _ in range(4):
                a = 0.0
                b = 0.0
                for s in range(S):
                    if WD[k, s] > 0:
                        r = ed[s] - md
                        wd[s] = WD[k, s] / (1 + r * r * WD[k, s] / (kD * kD))
                        a += wd[s] * ed[s]
                        b += wd[s]
                md = a / b
            sa = np.zeros(3)
            sw = 0.0
            se = 0.0
            for s in range(S):
                if WD[k, s] <= 0:
                    continue
                w = wd[s]
                r = ed[s] - md
                u = U[k, s]
                sw += w
                se += w * r
                for i in range(3):
                    sa[i] -= w * u[i]
                    g[k, 3 + i] -= w * u[i] * r
                    for j in range(3):
                        A[k, 3 + i, 3 + j] += w * u[i] * u[j]
            for i in range(3):
                g[k, 3 + i] -= sa[i] * se / sw
                for j in range(3):
                    A[k, 3 + i, 3 + j] -= sa[i] * sa[j] / sw

    # Phase changes, tied to the code clock
    et = np.zeros(S)
    wt = np.zeros(S)
    for k in range(K - 1):
        n = 0
        for s in range(S):
            wt[s] = 0.0
            if WT[k, s] > 0:
                et[s] = dL[k, s] - rho[k + 1, s] + rho[k, s]
                wt[s] = WT[k, s]
                n += 1
        if n < 3:
            continue
        cl = wc[k]
        hv = np.zeros(2 * N)
        hb = 0.0
        Hd = 0.0
        gd = 0.0
        dc = np.median(et[wt > 0])
        for _ in range(4):
            a = 0.0
            b = 0.0
            for s in range(S):
                if WT[k, s] > 0:
                    r = et[s] - dc
                    wt[s] = WT[k, s] / (1 + r * r * WT[k, s] / (kT * kT))
                    a += wt[s] * et[s]
                    b += wt[s]
            dc = a / b
        for s in range(S):
            if WT[k, s] <= 0:
                continue
            w = wt[s]
            r = et[s] - dc
            u0 = U[k, s]
            u1 = U[k + 1, s]
            Hd += w
            gd += w * r
            for i in range(3):
                hv[i] += w * u0[i]
                hv[N + i] -= w * u1[i]
                g[k, i] += w * u0[i] * r
                g[k + 1, i] -= w * u1[i] * r
                for j in range(3):
                    A[k, i, j] += w * u0[i] * u0[j]
                    A[k + 1, i, j] += w * u1[i] * u1[j]
                    B[k, i, j] -= w * u0[i] * u1[j]
        if cl > 0:
            r = c[k + 1] - c[k] - bd[8] - dc
            w = cl / (1 + r * r * cl / 25.0)
            hv[15] += w
            hv[N + 15] -= w
            hb += w
            Hd += w
            gd += w * r
            g[k, 15] += w * r
            g[k + 1, 15] -= w * r
            h[8] += w * r
            A[k, 15, 15] += w
            A[k + 1, 15, 15] += w
            B[k, 15, 15] -= w
            D[8, 8] += w
            G[k, 15, 8] += w
            G[k + 1, 15, 8] -= w
        ix = np.array([0, 1, 2, 15])
        for i in ix:
            g[k, i] -= hv[i] * gd / Hd
            g[k + 1, i] -= hv[N + i] * gd / Hd
            for j in ix:
                A[k, i, j] -= hv[i] * hv[j] / Hd
                A[k + 1, i, j] -= hv[N + i] * hv[N + j] / Hd
                B[k, i, j] -= hv[i] * hv[N + j] / Hd
            G[k, i, 8] -= hv[i] * hb / Hd
            G[k + 1, i, 8] -= hv[N + i] * hb / Hd
        D[8, 8] -= hb * hb / Hd
        h[8] -= hb * gd / Hd


@nb.njit(cache=True)
def imu(
    p, v, R, ba, bg, kg, ok, dR, dV, dP, T, JR, JV, JP, ba0, bg0, kg0, tR, tV, tP, dd, sg, sa, si,
    kI, gw, om, A, B, g, G, D, h,
):
    """Adds the motion sensors to the system. dd: change of the time offset since preint."""
    K = len(p)
    m = 4
    Ji = np.zeros((9, 15))
    Jj = np.zeros((9, 15))
    Jt = np.zeros((9, m))
    r = np.zeros(9)
    ib = np.array([7, 9, 10, 11])
    dk = kg - kg0
    x = np.zeros(6)
    y = np.zeros(9)
    for k in range(K - 1):
        if not ok[k]:
            continue
        t = T[k]
        Rt = R[k].T
        db = bg[k] - bg0[k]
        da = ba[k] - ba0[k]
        x[:3] = db
        x[3:] = dk
        y[:3] = db
        y[3:6] = da
        y[6:] = dk
        E = dR[k] @ Exp(JR[k] @ x + tR[k] * dd)
        rR = Log(E.T @ Rt @ R[k + 1])
        Ja = Jri(rR)
        up = np.array([p[k, 0] / 6.371e6, p[k, 1] / 6.371e6, 1.0])
        gv = -gw * up - 2 * np.array(
            [
                om[1] * v[k, 2] - om[2] * v[k, 1],
                om[2] * v[k, 0] - om[0] * v[k, 2],
                om[0] * v[k, 1] - om[1] * v[k, 0],
            ]
        )
        a = Rt @ (v[k + 1] - v[k] - gv * t)
        b = Rt @ (p[k + 1] - p[k] - v[k] * t - 0.5 * gv * t * t)
        r[:3] = rR
        r[3:6] = a - dV[k] - JV[k] @ y - tV[k] * dd
        r[6:] = b - dP[k] - JP[k] @ y - tP[k] * dd
        Ji[:] = 0
        Jj[:] = 0
        EE = Ja @ Exp(-rR)
        JJ = EE @ JR[k]
        Ji[:3, 6:9] = -Ja @ R[k + 1].T @ R[k]
        Jj[:3, 6:9] = Ja
        Ji[:3, 12:15] = -JJ[:, :3]
        Jt[:3, 0] = -EE @ tR[k]
        Jt[:3, 1:] = -JJ[:, 3:]
        Ji[3:6, 6:9] = skew(a)
        Ji[3:6, 3:6] = -Rt
        Jj[3:6, 3:6] = Rt
        Ji[3:6, 9:12] = -JV[k][:, 3:6]
        Ji[3:6, 12:15] = -JV[k][:, :3]
        Jt[3:6, 0] = -tV[k]
        Jt[3:6, 1:] = -JV[k][:, 6:]
        Ji[6:9, 6:9] = skew(b)
        Ji[6:9, 0:3] = -Rt
        Jj[6:9, 0:3] = Rt
        Ji[6:9, 3:6] = -Rt * t
        Ji[6:9, 9:12] = -JP[k][:, 3:6]
        Ji[6:9, 12:15] = -JP[k][:, :3]
        Jt[6:9, 0] = -tP[k]
        Jt[6:9, 1:] = -JP[k][:, 6:]
        wR = 1 / (sg * sg * t + 1e-8)
        q11 = sa * sa * t
        q12 = sa * sa * t * t / 2
        q22 = sa * sa * t * t * t / 3 + si * si * t
        de = q11 * q22 - q12 * q12
        w11 = q22 / de
        w12 = -q12 / de
        w22 = q11 / de
        c1 = 0.0
        c2 = 0.0
        for i in range(3):
            c1 += wR * r[i] ** 2
            c2 += w11 * r[3 + i] ** 2 + 2 * w12 * r[3 + i] * r[6 + i] + w22 * r[6 + i] ** 2
        ch = c1 + c2
        ww = 1 / (1 + ch / (9 * kI * kI))
        WJi = np.zeros((9, 15))
        WJj = np.zeros((9, 15))
        Wt = np.zeros((9, m))
        Wr = np.zeros(9)
        for i in range(3):
            WJi[i] = wR * ww * Ji[i]
            WJj[i] = wR * ww * Jj[i]
            Wt[i] = wR * ww * Jt[i]
            Wr[i] = wR * ww * r[i]
            WJi[3 + i] = ww * (w11 * Ji[3 + i] + w12 * Ji[6 + i])
            WJj[3 + i] = ww * (w11 * Jj[3 + i] + w12 * Jj[6 + i])
            Wt[3 + i] = ww * (w11 * Jt[3 + i] + w12 * Jt[6 + i])
            Wr[3 + i] = ww * (w11 * r[3 + i] + w12 * r[6 + i])
            WJi[6 + i] = ww * (w12 * Ji[3 + i] + w22 * Ji[6 + i])
            WJj[6 + i] = ww * (w12 * Jj[3 + i] + w22 * Jj[6 + i])
            Wt[6 + i] = ww * (w12 * Jt[3 + i] + w22 * Jt[6 + i])
            Wr[6 + i] = ww * (w12 * r[3 + i] + w22 * r[6 + i])
        A[k, :15, :15] += Ji.T @ WJi
        A[k + 1, :15, :15] += Jj.T @ WJj
        B[k, :15, :15] += Ji.T @ WJj
        g[k, :15] -= Ji.T @ Wr
        g[k + 1, :15] -= Jj.T @ Wr
        X0 = Ji.T @ Wt
        X1 = Jj.T @ Wt
        DD = Jt.T @ Wt
        hh = Jt.T @ Wr
        for i in range(m):
            G[k, :15, ib[i]] += X0[:, i]
            G[k + 1, :15, ib[i]] += X1[:, i]
            h[ib[i]] -= hh[i]
            for j in range(m):
                D[ib[i], ib[j]] += DD[i, j]


@nb.njit(cache=True)
def chain(A, B, g, x, i0, n, w):
    """Adds a random walk of x, with weight w[k] between k and k+1."""
    for k in range(len(x) - 1):
        for i in range(n):
            q = i0 + i
            r = x[k + 1, i] - x[k, i]
            A[k, q, q] += w[k]
            A[k + 1, q, q] += w[k]
            B[k, q, q] -= w[k]
            g[k, q] += w[k] * r
            g[k + 1, q] -= w[k] * r


@nb.njit(cache=True)
def solve_border(A, B, G, D, g, h):
    """Solves the block tridiagonal system with a border: steps of the states and of the border."""
    K, n, _ = A.shape
    m = G.shape[2]
    XB = np.zeros((K, n, n))
    XG = np.zeros((K, n, m))
    Xg = np.zeros((K, n))
    A = A.copy()
    G = G.copy()
    g = g.copy()
    D = D.copy()
    h = h.copy()
    for k in range(K):
        Rh = np.zeros((n, n + m + 1))
        if k < K - 1:
            Rh[:, :n] = B[k]
        Rh[:, n:n + m] = G[k]
        Rh[:, n + m] = g[k]
        X = np.linalg.solve(A[k], Rh)
        XB[k] = X[:, :n]
        XG[k] = X[:, n:n + m]
        Xg[k] = X[:, n + m]
        GT = G[k].T
        D -= GT @ np.ascontiguousarray(XG[k])
        h -= GT @ np.ascontiguousarray(Xg[k])
        if k < K - 1:
            BT = B[k].T
            A[k + 1] -= BT @ np.ascontiguousarray(XB[k])
            G[k + 1] -= BT @ np.ascontiguousarray(XG[k])
            g[k + 1] -= BT @ np.ascontiguousarray(Xg[k])
    y = np.linalg.solve(D, h)
    x = np.zeros((K, n))
    x[K - 1] = Xg[K - 1] - XG[K - 1] @ y
    for k in range(K - 2, -1, -1):
        x[k] = Xg[k] - XG[k] @ y - XB[k] @ x[k + 1]
    return x, y


def imu_data(name, t0ms):
    """Accelerometer and gyroscope sorted by time (s from t0ms), with their running integrals."""
    m = load(name, "imu")
    if m is None:
        return None
    o = {}
    for ty, k in ((0, "a"), (1, "g")):
        q = m["type"] == ty
        t = (m["utc"][q] - t0ms) / 1e3
        x = m["xyz"][q].astype(float)
        s = np.argsort(t, kind="stable")
        t, x = t[s], x[s]
        u = np.concatenate([[True], np.diff(t) > 0])
        t, x = t[u], x[u]
        if len(t) < 200:
            return None
        dt = np.diff(t)
        c = np.concatenate([[np.zeros(3)], np.cumsum((x[1:] + x[:-1]) / 2 * dt[:, None], 0)])
        o[k] = t, x, c, dt
    return o


def steps(I, te, dt0, rate=0.0, h=0.04):
    """Sensor increments in short steps between the times te, for a time offset dt0."""
    ti = te - dt0 - rate * (te - te.mean())
    ns = np.maximum(np.round(np.diff(ti) / h).astype(int), 1)
    i0 = np.concatenate([[0], np.cumsum(ns)])
    k = np.repeat(np.arange(len(ns)), ns)
    f = (np.arange(i0[-1]) - i0[k]) / ns[k]
    tg = np.concatenate([ti[k] + f * (ti[k + 1] - ti[k]), ti[-1:]])
    hh = np.diff(tg)
    o = []
    e = []
    for q in "ga":
        t, _, c, _ = I[q]
        o.append(np.stack([np.diff(np.interp(tg, t, c[:, i])) for i in range(3)], -1))
        e.append(
            np.stack(
                [
                    np.interp(ti + 0.04, t, c[:, i]) - np.interp(ti - 0.04, t, c[:, i])
                    for i in range(3)
                ],
                -1,
            )
            / 0.08
        )
    return (o[0], o[1], hh, i0), e


def dtime(J, e, ba, bg):
    """Derivative of the preintegration with respect to the time offset."""
    w = e[0] - bg
    a = e[1] - ba
    dR, dV, dP, T = J[:4]
    wi, wj, ai, aj = w[:-1], w[1:], a[:-1], a[1:]
    tR = np.einsum("kji,kj->ki", dR, wi) - wj
    tV = np.cross(wi, dV) + ai - np.einsum("kij,kj->ki", dR, aj)
    tP = np.cross(wi, dP) + ai * T[:, None] - dV
    return tR, tV, tP


def imu_ok(I, te, dt0):
    """Intervals covered by sensor data without gaps."""
    ok = np.ones(len(te) - 1, bool)
    for q in "ga":
        t, _, _, d = I[q]
        ok &= (te[:-1] - dt0 >= t[0] - 0.02) & (te[1:] - dt0 <= t[-1] + 0.02)
        b = np.flatnonzero(d > 0.12)
        for i in b:
            ok &= ~((te[1:] - dt0 > t[i]) & (te[:-1] - dt0 < t[i + 1]))
    return ok


def time_offset(I, te, vE, L=np.arange(-0.6, 1.21, 0.02)):
    """Time offset of the sensors: the one that best matches acceleration and speed changes."""
    t, x, c, _ = I["a"]
    up = np.median(x, 0)
    up /= np.linalg.norm(up)
    fw = np.array([0, 0, -1.0])
    fw -= fw @ up * up
    fw /= np.linalg.norm(fw)
    ca = c @ fw
    sp = np.linalg.norm(vE, axis=1)
    y = np.diff(sp)
    hd = np.unwrap(np.arctan2(vE[:, 0], vE[:, 1]))
    ok = (
        (np.diff(te) < 1.5)
        & (np.abs(np.diff(hd)) < 0.05)
        & (sp[1:] > 1)
        & np.isfinite(y)
        & (te[:-1] > t[0] + 1.3)
        & (te[1:] < t[-1] - 1.3)
    )
    E = []
    if ok.sum() < 60:
        return 0.0
    for d in L:
        q = np.diff(np.interp(te - d, t, ca)) - y
        b = np.median(q[ok])
        E.append(np.mean(np.minimum(np.abs(q - b)[ok], 0.8)))
    return float(L[int(np.argmin(E))])


def attitude0(I, hd):
    """Initial attitude: vertical from the accelerometer and heading from the satellites."""
    up = np.median(I["a"][1], 0)
    up = up / np.linalg.norm(up)
    fw = np.array([0, 0, -1.0])
    fw = fw - fw @ up * up
    fw /= np.linalg.norm(fw)
    rt = np.cross(fw, up)
    Mb = np.stack([rt, fw, up], 0)
    s, c = np.sin(hd), np.cos(hd)
    z = 0 * s

    # Columns: right, forward and up axes of the car
    W = np.stack(
        [np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, z + 1], -1)], -1
    )
    return W @ Mb


def stops(I, te, dt0, sp):
    """Seconds in which the sensors feel no movement at all."""

    def st(q):
        t, x, _, _ = I[q]
        n = np.linalg.norm(x, axis=1)
        c1 = np.concatenate([[0], np.cumsum(n)])
        c2 = np.concatenate([[0], np.cumsum(n * n)])
        a = np.searchsorted(t, te - dt0 - 1.0)
        b = np.maximum(np.searchsorted(t, te - dt0 + 1.0), a + 5)
        b = np.minimum(b, len(n))
        a = np.minimum(a, b - 5)
        m = (c1[b] - c1[a]) / (b - a)
        return np.sqrt(np.maximum((c2[b] - c2[a]) / (b - a) - m * m, 0)), m

    sa, _ = st("a")
    sg, mg = st("g")
    z = sp < 0.6
    if z.sum() < 3:
        return np.zeros(len(te), bool)
    return (
        z
        & (sa < np.quantile(sa, 0.005) + 0.08)
        & (sg < np.quantile(sg, 0.005) + 0.006)
        & (mg < 0.08)
    )


@nb.njit(cache=True)
def _disp(E, U, G, nmin):
    """3D displacement between seconds from the phase changes, by robust least squares."""
    K, S = E.shape
    D = np.full((K, 3), np.nan)
    H = np.zeros((4, 4))
    h = np.zeros(4)
    a = np.zeros(4)
    a[3] = 1.0
    for k in range(K):
        n = 0
        for s in range(S):
            n += G[k, s]
        if n < nmin:
            continue
        x = np.zeros(4)
        sg = 1.0
        for _ in range(10):
            H[:] = 0
            h[:] = 0
            q = np.zeros(n)
            j = 0
            for s in range(S):
                if not G[k, s]:
                    continue
                r = E[k, s] + U[k, s, 0] * x[0] + U[k, s, 1] * x[1] + U[k, s, 2] * x[2] - x[3]
                q[j] = abs(r)
                j += 1
                w = 1.0 / (1.0 + (r / (2 * sg)) ** 2)
                for i in range(3):
                    a[i] = -U[k, s, i]
                for i in range(4):
                    h[i] += w * a[i] * r
                    for l in range(4):
                        H[i, l] += w * a[i] * a[l]
            for i in range(4):
                H[i, i] += 1e-9
            x = x + np.linalg.solve(H, h)
            sg = max(1.48 * np.median(q), 0.004)
        D[k] = x[:3]
    return D


def displacement(r, p, Re, elmin=8.0, nmin=6):
    """Displacement (m) between consecutive seconds, from the phase. NaN if unknown."""
    r0 = georange(r["sp"][:-1], p[:-1])[0]
    r1, u1 = georange(r["sp"][1:], p[:-1])
    e = r["Lc"][1:] - r["Lc"][:-1] - (r1 - r0)
    ok = r["Lok"] & (r["el"] > elmin) & (r["sig"] != 2)[None]
    g = ok[1:] & ok[:-1] & ~r["slip"][1:] & np.isfinite(e) & (np.diff(r["t"]) < 1.6)[:, None]
    return _disp(np.nan_to_num(e), np.ascontiguousarray(np.nan_to_num(u1) @ Re.T), g, nmin)


def setup(r, p):
    """Local east-north-up frame, with the satellites expressed in it."""
    x0 = np.median(p, 0)
    la, lo, _ = ecef2llh(x0)
    Re = Renu(la, lo)
    th = OMGE * georange(r["sp"], p)[0] / C
    c, s = np.cos(th), np.sin(th)
    X = r["sp"]
    Xr = np.stack([c * X[..., 0] + s * X[..., 1], -s * X[..., 0] + c * X[..., 1], X[..., 2]], -1)
    sag = OMGE / C * (r["sv"][..., 0] * p[:, None, 1] - r["sv"][..., 1] * p[:, None, 0])
    return dict(
        x0=x0,
        Re=Re,
        la=la,
        sE=np.ascontiguousarray((Xr - x0) @ Re.T),
        svE=np.ascontiguousarray(np.nan_to_num(r["sv"]) @ Re.T),
        sag=np.nan_to_num(sag),
    )


def ttrue(r, clk):
    """Real time (s) of every record and its difference from the recorded time."""
    tu = r["utc"] / 1e3 + 18 - 315964800
    d = r["gps"] / 1e9 - r["toff"] - clk / C - tu
    bad = (r["gps"] <= 0) | (np.abs(d) > 0.1) | ~np.isfinite(d)
    d[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), d[~bad]) if (~bad).any() else 0.0
    return (r["utc"] - r["utc"][0]) / 1e3 + d, d


def solve(r, p0, v0, opt=None, st=None):
    """Trajectory of a trip.

    r: observations without the code errors. p0, v0: initial position and velocity (ECEF).
    st: earlier solution whose attitude and biases are the starting point.
    """
    o = dict(OPT)
    o.update(opt or {})
    K = r["K"]
    F = setup(r, p0)
    Re, x0 = F["Re"], F["x0"]
    p = (p0 - x0) @ Re.T
    v = v0 @ Re.T
    grp = np.array([float_solver.GRP[s] for s in r["sig"]])
    bd = np.zeros(M)
    ph = r["phone"]
    base = np.isfinite(r["sp"][..., 0]) & (r["el"] > o["elmin"])

    # Code: initial receiver clock and weights
    okP = base & np.isfinite(r["Pc"]) & (r["cn"] > o["cnmin"]) & ((r["state"] & 1) == 1)
    bd[:NG] = float_solver.init_isb(r, p0, okP, grp, NG)
    rho = np.linalg.norm(F["sE"] - p[:, None], axis=-1)
    e = np.where(okP, r["Pc"] - rho - bd[grp][None], np.nan)
    c = np.nanmedian(e, 1)
    wP = np.nan_to_num(np.where(okP, 1 / r["sP"] ** 2, 0))
    bad = ~np.isfinite(c)
    c[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), c[~bad])
    for _ in range(5):
        z = np.nan_to_num(e - c[:, None])
        w = wP / (1 + z * z * wP)
        q = w.sum(1) > 0
        c[q] = c[q] + (w * z).sum(1)[q] / w.sum(1)[q]
    te, dut = ttrue(r, c)
    dt = np.maximum(np.diff(te), 1e-3)

    # Doppler and phase change between consecutive seconds
    okD = base & np.isfinite(r["Dc"]) & (r["cn"] > o["cnmin"])
    cs = np.clip(np.nan_to_num(r["cn"], nan=20.0), 15, 50)
    okL = base & r["Lok"]
    sl = r["slip"]
    sD = (
        np.where(
            okL & ~sl,
            0.025 * np.sqrt(1 + 10 ** (-(cs - 33) / 10)),
            0.20 * np.sqrt(1 + 10 ** (-(cs - 30) / 10)),
        )
        * o["sD"]
    )
    wD = np.where(okD, 1 / sD**2, 0)
    okT = okL[1:] & okL[:-1] & (dt < 1.6)[:, None]
    sT = (
        0.006
        * o["sT"]
        * np.sqrt(1 + 10 ** (-(np.minimum(cs[1:], cs[:-1]) - 33) / 10))
        * np.where(sl[1:], o["slip"], 1.0)
    )
    wT = np.nan_to_num(np.where(okT, 1 / sT**2, 0))
    dL = np.nan_to_num(np.diff(r["Lc"], axis=0))
    DC = r["Dc"]
    lag = LAG.get(ph, 0.0)
    if ph in ("mi8", "xiaomimi8"):
        # Its Doppler is the average speed of the last second, the same as a phase change
        q = (
            okD[1:]
            & ~okT
            & base[:-1]
            & (dt < 1.6)[:, None]
            & np.isfinite(np.diff(r["c"]["dts"], axis=0))
        )
        dD = r["Dr"][1:] * np.diff(r["utc"])[:, None] / 1e3 + np.diff(r["c"]["dts"], axis=0)
        dL = np.where(q, np.nan_to_num(dD), dL)
        wT = np.where(q, 1 / (1.5 * 0.2 * np.sqrt(1 + 10 ** (-(cs[1:] - 30) / 10))) ** 2, wT)
        wD = wD * 0
    elif lag > 0:
        d = DC.copy()
        q = np.isfinite(d[1:]) & np.isfinite(d[:-1]) & (dt < 1.6)[:, None]
        d[:-1] = np.where(q, d[:-1] + lag * (d[1:] - d[:-1]), d[:-1])
        DC = d
    PC = np.nan_to_num(r["Pc"])
    DC = np.nan_to_num(DC)
    neg = ph in float_solver.NEG
    bd[8] = 1.117 if neg else 0.0
    wc = np.zeros(K - 1) if ph in NOLINK else 1 / (o["sc"] * (2 if neg else 1)) ** 2 / dt

    # Motion sensors: initial attitude, time offset and stops
    I = imu_data(r["name"], r["utc"][0]) if o["imu"] else None
    useI = I is not None
    sp = np.linalg.norm(v, axis=1)
    ba = np.zeros((K, 3))
    bg = np.zeros((K, 3))
    R = np.tile(np.eye(3), (K, 1, 1))
    d0 = 0.0
    if useI:
        if st is None:
            d0 = time_offset(I, te, np.gradient(p, te, axis=0))
            R = attitude0(I, np.arctan2(v[:, 0], v[:, 1])[closest(sp > 2.0)])
        else:
            R, ba, bg, d0 = st["R"].copy(), st["ba"].copy(), st["bg"].copy(), float(st["d0"])
            bd[:NG] = st["bd"][:NG]
            bd[8] = st["bd"][8]
        iok = imu_ok(I, te, d0)
        gw = 9.780327 * (1 + 0.0053024 * np.sin(np.radians(F["la"])) ** 2)
        om = OMGE * np.array([0, np.cos(np.radians(F["la"])), np.sin(np.radians(F["la"]))])
        sto = stops(I, te, d0, sp)
        if sto.any():
            # It is not a stop if the phase says that the car moves, even if very slowly
            Dp = displacement(r, p0, Re)
            dh = np.hypot(Dp[:, 0], Dp[:, 1])
            y = dh[sto[1:] & sto[:-1]]
            y = y[np.isfinite(y)]
            mv = dh > (np.clip(4.5 * np.median(y), o["veto"], 0.3) if len(y) > 10 else o["veto"])
            sto[1:] &= ~mv
            sto[:-1] &= ~mv
            nd = ~np.isfinite(dh)
            q = sp > 0.15
            sto[1:] &= ~(nd & q[1:])
            sto[:-1] &= ~(nd & q[:-1])
    else:
        iok = np.zeros(K - 1, bool)
        sto = np.zeros(K, bool)
    rl = [200.0, 60.0, 20.0, 8.0, 4.0]
    for it in range(o["iters"]):
        A = np.zeros((K, N, N))
        B = np.zeros((K - 1, N, N))
        g = np.zeros((K, N))
        G = np.zeros((K, N, M))
        D = np.zeros((M, M))
        h = np.zeros(M)
        sp = np.linalg.norm(v, axis=1)
        fc = 1 / (1 + o["Lc"] / np.maximum(sp, o["v0"]))
        kk = 3.0 if it < 2 else 1.0
        ac = (
            np.linalg.norm(np.gradient(v, te, axis=0), axis=1)[:, None]
            * o["kA"]
            * (2.4 if neg else 1.0)
        )
        wDk = np.where(wD > 0, 1 / (1 / np.maximum(wD, 1e-12) + ac**2), 0)
        kT = rl[it] if it < 5 and st is None else o["kT"]
        gnss(
            F["sE"], F["svE"], F["sag"], PC, wP * fc[:, None], o["kP"] * kk, dL, wT, kT, DC, wDk,
            o["kD"], grp, wc, p, v, c, bd, A, B, g, G, D, h,
        )
        if useI:
            if it in (0, 3, 6) or (it == 9 and abs(d0 - dref) > 0.02):
                ba0, bg0, kg0 = ba.copy(), bg.copy(), bd[9:12].copy()
                W, e = steps(I, te, d0, RATE.get(ph, 0.0))
                J = preint(*W, ba0, bg0, kg0)
                tR, tV, tP = dtime(J, e, ba0, bg0)
                dref = d0
            f = 4.0 if it < 2 and st is None else 1.0
            imu(
                p, v, R, ba, bg, bd[9:12].copy(), iok, *J, ba0, bg0, kg0, tR, tV, tP, d0 - dref,
                o["sg"] * SG.get(ph, 1.0) * f, o["sa"] * f, o["si"] * f,
                o["kI"] if it > 2 else 30.0, gw, om, A, B, g, G, D, h,
            )
            chain(A, B, g, ba, 9, 3, 1 / (o["rba"] ** 2 * dt))
            qb = sto[1:] & sto[:-1] & iok
            chain(A, B, g, bg, 12, 3, np.where(qb, 1 / 1e-3**2, 1 / o["rbg"] ** 2) / dt)
            if qb.any():
                # While the car is stopped, the gyroscope only measures its own bias
                j = np.flatnonzero(qb)
                wz = 1 / 2e-4**2
                mg = np.add.reduceat(W[0], W[3][:-1], 0)[j] / J[3][j, None]
                A[j[:, None], np.arange(12, 15)[None], np.arange(12, 15)[None]] += wz
                g[j, 12:15] += wz * (mg * (1 - bd[9:12]) - bg[j])
            A[0, range(9, 12), range(9, 12)] += 1 / 0.3**2
            g[0, 9:12] -= ba[0] / 0.3**2
            A[0, range(12, 15), range(12, 15)] += 1 / 0.02**2
            g[0, 12:15] -= bg[0] / 0.02**2
        ni = ~iok
        if ni.any():
            # Smooth motion where there is no sensor data
            wm = np.where(ni, 1 / (0.08 * np.maximum(dt, 1.0)) ** 2, 0)
            dd = p[1:] - p[:-1] - (v[1:] + v[:-1]) * dt[:, None] / 2
            wv = np.where(ni, 1 / (2.0 * dt) ** 2, 0)
            a0, a1, b1 = A[:-1], A[1:], B
            hd2 = dt / 2
            gm = wm[:, None] * dd
            for i in range(3):
                a0[:, i, i] += wm
                a1[:, i, i] += wm
                b1[:, i, i] -= wm
                a0[:, i, 3 + i] += wm * hd2
                a0[:, 3 + i, i] += wm * hd2
                a0[:, 3 + i, 3 + i] += wm * hd2**2 + wv
                a1[:, i, 3 + i] -= wm * hd2
                a1[:, 3 + i, i] -= wm * hd2
                a1[:, 3 + i, 3 + i] += wm * hd2**2 + wv
                b1[:, i, 3 + i] += wm * hd2
                b1[:, 3 + i, i] -= wm * hd2
                b1[:, 3 + i, 3 + i] += wm * hd2**2 - wv
            g[:-1, :3] += gm
            g[1:, :3] -= gm
            g[:-1, 3:6] += gm * hd2[:, None] + wv[:, None] * (v[1:] - v[:-1])
            g[1:, 3:6] += gm * hd2[:, None] - wv[:, None] * (v[1:] - v[:-1])
            chain(A, B, g, np.zeros((K, 9)), 6, 9, np.where(ni, 1e4, 0.0))
        if sto.any() and it > 1:
            # Stops: no speed and no movement
            w = np.where(sto, 1 / 0.02**2, 0)
            A[:, [3, 4, 5], [3, 4, 5]] += w[:, None]
            g[:, 3:6] -= w[:, None] * v
            chain(A, B, g, p, 0, 3, np.where(sto[1:] & sto[:-1], 1 / 0.005**2, 0.0))
        for pr in o["prior"]:
            q = pr(p, v, it, Re, x0)
            if q is not None:
                Hp, dp = q
                A[:, :3, :3] += Hp
                g[:, :3] += np.einsum("kij,kj->ki", Hp, np.nan_to_num(dp))

        # Weak priors that keep the system solvable; the offsets are relative to GPS L1
        ix = np.arange(N)
        A[:, ix, ix] += 1e-6
        D[np.arange(M), np.arange(M)] += 1e-6
        D[0, 0] += 1e8
        h[0] -= 1e8 * bd[0]
        for j in range(1, NG):
            D[j, j] += 1e-4
        D[7, 7] += 1 / 0.3**2 if useI else 1e6
        D[8, 8] += 1 / 0.3**2
        for j in range(9, 12):
            D[j, j] += 1 / o["skg"] ** 2 if useI else 1e6
            h[j] -= bd[j] / o["skg"] ** 2 if useI else 0.0
        dx, dy = solve_border(A, B, G, D, g, h)
        p = p + dx[:, :3]
        v = v + dx[:, 3:6]
        c = c + dx[:, 15]
        bd = bd + dy
        if useI:
            R = R @ np.stack([Exp(q) for q in np.clip(dx[:, 6:9], -0.5, 0.5)])
            ba = ba + dx[:, 9:12]
            bg = bg + dx[:, 12:15]
            d0 = float(np.clip(d0 + np.clip(dy[7], -0.1, 0.1), -1.5, 1.5))
            bd[7] = 0
        if it >= 7 and np.quantile(np.linalg.norm(dx[:, :3], axis=1), 0.99) < 3e-3:
            break
    return dict(p=p @ Re + x0, v=v @ Re, R=R, ba=ba, bg=bg, bd=bd, d0=d0, te=te, dut=dut)


def at_utc(q):
    """Position (ECEF) at the exact time of the records."""
    return q["p"] - q["v"] * q["dut"][:, None]
