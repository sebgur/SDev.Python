""" Various interpolations and parametric forms """
import numpy as np
import numpy.typing as npt
import scipy.interpolate as spi
from abc import ABC, abstractmethod
from dataclasses import dataclass
from sdevpy.maths import constants


_INTERPOLATOR_REGISTRY = {}


def register_interpolator(name: str):
    """ Register class corresponding to name string """
    def decorator(cls):
        _INTERPOLATOR_REGISTRY[name] = cls
        return cls
    return decorator


def create_interpolator(type_str: str='linear', **kwargs):
    """ Create a learning rate scheduler given its name, the optimizer, and parameters """
    try:
        cls = _INTERPOLATOR_REGISTRY[type_str.lower()]
    except KeyError as e:
        raise ValueError(f"Unknown interpolator type '{type_str}'. Available: {sorted(_INTERPOLATOR_REGISTRY)}") from e

    return cls(**kwargs)


def create_interpolation(**kwargs):
    """ Create interpolation object based on interpolation and extrapolation choices """
    interp = kwargs.get('interp', 'linear')
    l_extrap = kwargs.get('l_extrap', 'builtin')
    r_extrap = kwargs.get('r_extrap', 'builtin')
    interpolator = create_interpolator(interp, **kwargs)
    l_extrapolator = create_extrapolator(interpolator, l_extrap, **kwargs)
    r_extrapolator = create_extrapolator(interpolator, r_extrap, **kwargs)
    interpolation = Interpolation(interpolator, l_extrapolator, r_extrapolator, **kwargs)
    return interpolation


def create_extrapolator(interpolator, type: str='builtin', **kwargs):
    type_dn = type.lower()
    match type_dn:
        case 'none':
            return NoneExtrapolator(**kwargs)
        case 'builtin':
            return interpolator
        case 'flat':
            return FlatExtrapolator(**kwargs)
        case 'linear':
            return LinearInterpolator(**kwargs)
        case _:
            raise TypeError(f"Unknown extrapolator type: {type}")


@dataclass(frozen=True)
class PiecewisePoly:
    """ Full description of an Interpolation for vectorized evaluation """
    x: np.ndarray  # breakpoints (n,)
    c: np.ndarray  # coefficients (k+1, n-1), highest power first
    extrapolate: bool  # False: NaN strictly outside [x_left, x_right]
    x_left: float  # first grid point
    x_right: float  # last grid point
    left: tuple[float, float] | None  # (value, slope) line left of the grid, None = continue polynomial
    right: tuple[float, float] | None  # (value, slope) line right of the grid, None = continue polynomial
    eps: float  # same boundary tolerance as Interpolation.value()


class Interpolator(ABC):
    def __init__(self, **kwargs):
        self.eps = kwargs.get('eps', constants.EPS)
        x_grid = kwargs.get('x_grid', None)
        y_grid = kwargs.get('y_grid', None)
        if (x_grid is None and y_grid is not None) or (x_grid is not None and y_grid is None):
            raise ValueError("Ambiguous data: either set both x and y or set neither")
        elif x_grid is not None and y_grid is not None:
            self.set_data(x_grid, y_grid)

    def set_data(self, x_grid: npt.ArrayLike, y_grid: npt.ArrayLike) -> None:
        """ Set data for x and y axis """
        self.x_grid = x_grid
        self.y_grid = y_grid
        self.initialize()

    @abstractmethod
    def initialize(self):
        pass

    @abstractmethod
    def value(self, x: npt.ArrayLike) -> npt.ArrayLike:
        """ Interpolated values at point x """
        pass

    def pieces(self) -> tuple[np.ndarray, np.ndarray, bool]:
        """ (breaks, coefs highest power first, extrapolate) for vectorized evaluation """
        raise NotImplementedError(f"pieces() not available for {type(self).__name__}")

    def extrapolation_line(self, side: str) -> tuple[float, float] | None:
        """ (value, slope) line used beyond the grid on side 'left'/'right', None = continue the polynomial """
        return None


@register_interpolator("cubicspline")
class CubicSplineInterpolator(Interpolator):
    """ Cubic spline wrapping scipy.interpolate. Defaulting to natural.
        For the boundary conditions, bc_type can be
            * a tuple ((n, bl), (n, br)) where n is 1 or 2 and bl and br are the values of the
              corresponding derivatives on the left and right ends
            * either of: natural, clamped, not-a-knot, periodic
    """
    def __init__(self, **kwargs):
        self.bc_type = kwargs.get('bc_type', 'natural')
        super().__init__(**kwargs)
        self.interp = None

    def initialize(self):
        self.interp = spi.CubicSpline(self.x_grid, self.y_grid, bc_type=self.bc_type)

    def value(self, x):
        y = self.interp(x)
        return y

    def pieces(self):
        return np.asarray(self.interp.x, float), np.asarray(self.interp.c, float), bool(self.interp.extrapolate)


@register_interpolator("pchip")
class PchipInterpolator(Interpolator):
    """ Monotone cubic Hermite (Fritsch-Carlson). Shape-preserving: no overshoot,
        correctly handles non-monotonic data (e.g. a smile's ATM minimum). """
    def initialize(self):
        self.interp = spi.PchipInterpolator(self.x_grid, self.y_grid)

    def value(self, x):
        return self.interp(x)

    def pieces(self):
        return np.asarray(self.interp.x, float), np.asarray(self.interp.c, float), bool(self.interp.extrapolate)


@register_interpolator("akima")
class AkimaInterpolator(Interpolator):
    """ Akima spline """
    def __init__(self, **kwargs):
        self.method = kwargs.get('akima_method', 'makima') # makima (more recent), akima (older)
        super().__init__(**kwargs)

    def initialize(self):
        self.interp = spi.Akima1DInterpolator(self.x_grid, self.y_grid, method=self.method)

    def value(self, x):
        return self.interp(x)

    def pieces(self):
        return np.asarray(self.interp.x, float), np.asarray(self.interp.c, float), bool(self.interp.extrapolate)


@register_interpolator("bspline")
class BSplineInterpolator(Interpolator):
    """ B-spline wrapping scipy.interpolate. Defaulting to natural, degree 3.
        For the boundary conditions, bc_type can be
            * a tuple ((n, bl), (n, br)) where n is 1 or 2 and bl and br are the values of the
              corresponding derivatives on the left and right ends
            * either of: natural, clamped, not-a-knot, periodic
    """
    def __init__(self, **kwargs):
        self.degree = kwargs.get('degree', 3)
        self.bc_type = kwargs.get('bc_type', 'not-a-knot')
        self.interp = None
        super().__init__(**kwargs)

    def initialize(self):
        self.interp = spi.make_interp_spline(self.x_grid, self.y_grid, bc_type=self.bc_type, k=self.degree)

    def value(self, x):
        y = self.interp(x)
        return y

    def pieces(self):
        pp = spi.PPoly.from_spline(self.interp)
        return np.asarray(pp.x, float), np.asarray(pp.c, float), bool(self.interp.extrapolate)


@register_interpolator("step")
class StepInterpolator(Interpolator):
    """ Wrapping numpy. direction can be left or right, defaulting to left.
        Both left and right respond the node value when exactly at the node and
        both extrapolate flat beyond the first/last node.
        Left: when we are between two nodes, we answer the value of the left node
        Right: when we are between two nodes, we answer the value of the right node """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.direction = kwargs.get('direction', 'left').lower()
        if self.direction not in ['left', 'l', 'right', 'r']:
            raise RuntimeError(f"Unknown step interpolation direction: {self.direction}")

        self.direction = ('left' if self.direction == 'l' else self.direction)
        self.direction = ('right' if self.direction == 'r' else self.direction)

    def initialize(self):
        pass

    def value(self, x):
        if self.direction == 'left':
            indices = np.searchsorted(self.x_grid, x, side='right') - 1
            indices = np.clip(indices, 0, len(self.y_grid) - 1)
            ilen = safe_len(indices)
            if ilen == 0:
                y = self.y_grid[indices]
            else:
                y = np.asarray([self.y_grid[i] for i in indices])
        elif self.direction == 'right':
            indices = np.searchsorted(self.x_grid, x, side='left')
            indices = np.clip(indices, 0, len(self.y_grid) - 1)
            ilen = safe_len(indices)
            if ilen == 0:
                y = self.y_grid[indices]
            else:
                y = np.asarray([self.y_grid[i] for i in indices])
        else:
            raise RuntimeError(f"Unknown step interpolation direction(2): {self.direction}")

        return y

    def pieces(self):
        if self.direction != 'left':
            raise NotImplementedError("pieces() only supports left step interpolation")
        x, y = np.asarray(self.x_grid, dtype=float), np.asarray(self.y_grid, dtype=float)
        return np.append(x, x[-1] + 1.0), y[None, :], True  # extra interval holds the last node value

    def extrapolation_line(self, side):
        return (float(self.y_grid[0]), 0.0) if side == 'left' else (float(self.y_grid[-1]), 0.0)


@register_interpolator("linear")
class LinearInterpolator(Interpolator):
    """ Wrapper around numpy's linear interpolation """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def initialize(self):
        if np.any(np.diff(self.x_grid) == 0):
            raise ValueError("x_grid contains duplicate values, interpolation undefined")

        self.xl = self.x_grid[0]
        self.xr = self.x_grid[-1]
        self.yl = self.y_grid[0]
        self.yr = self.y_grid[-1]
        self.cl = (self.y_grid[1] - self.y_grid[0]) / (self.x_grid[1] - self.xl)
        self.cr = (self.y_grid[-2] - self.y_grid[-1]) / (self.x_grid[-2] - self.xr)

    def value(self, x):
        x = np.asarray(x)
        v = np.interp(x, self.x_grid, self.y_grid)

        below = (x < self.xl + self.eps)
        above = (x > self.xr - self.eps)

        v = np.where(below, self.yl + self.cl * (x - self.xl), v)
        v = np.where(above, self.yr + self.cr * (x - self.xr), v)

        return v

    def pieces(self):
        x, y = np.asarray(self.x_grid, float), np.asarray(self.y_grid, float)
        return x, np.vstack([np.diff(y) / np.diff(x), y[:-1]]), True

    def extrapolation_line(self, side):
        return (self.yl, self.cl) if side == 'left' else (self.yr, self.cr)


######## Extrapolators ############################################################################
class NoneExtrapolator(Interpolator):
    """ No extrapolation. Error returned if used. """
    def initialize(self):
        pass

    def value(self, x):
        return np.full(np.shape(x), np.nan)

    def extrapolation_line(self, side):
        return np.nan, 0.0


class FlatExtrapolator(Interpolator):
    """ Flat extrapolation on both sides """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def initialize(self):
        self.xl = self.x_grid[0]
        self.xr = self.x_grid[-1]
        self.yl = self.y_grid[0]
        self.yr = self.y_grid[-1]

    def value(self, x):
        return np.where(x < self.xl + self.eps, self.yl, np.where(x > self.xr - self.eps, self.yr, np.nan))

    def extrapolation_line(self, side):
        return (self.yl, 0.0) if side == 'left' else (self.yr, 0.0)


def safe_len(x):
    try:
        return len(x)
    except TypeError:
        return 0

######## Interpolation ############################################################################
class Interpolation:
    def __init__(self, interpolation, l_extrapolation, r_extrapolation, **kwargs):
        self.eps = kwargs.get('eps', constants.EPS)
        self.interp = interpolation
        self.l_extrap = l_extrapolation
        self.r_extrap = r_extrapolation
        x_grid = kwargs.get('x_grid', None)
        y_grid = kwargs.get('y_grid', None)
        if (x_grid is None and y_grid is not None) or (x_grid is not None and y_grid is None):
            raise ValueError("Ambiguous data: either set both x and y or set neither")
        elif x_grid is not None and y_grid is not None:
            self.set_data(x_grid, y_grid)

    def set_data(self, x_grid, y_grid) -> None:
        """ Set data for x and y axis """
        self.x_grid = x_grid
        self.y_grid = y_grid
        self.l_extrap.set_data(x_grid, y_grid)
        self.interp.set_data(x_grid, y_grid)
        self.r_extrap.set_data(x_grid, y_grid)

    def value(self, x: npt.ArrayLike) -> npt.ArrayLike:
        """ Interpolated values at point x """
        x = np.asarray(x)
        v = self.interp.value(x)
        below = (x < self.x_grid[0] - self.eps)
        above = (x > self.x_grid[-1] + self.eps)
        # below = (x < self.x_grid[0] + self.eps)
        # above = (x > self.x_grid[-1] - self.eps)

        if np.any(below) and isinstance(self.l_extrap, NoneExtrapolator):
            raise ValueError(f"Extrapolation not allowed below {self.x_grid[0]}: requested {np.min(x)}")

        if np.any(above) and isinstance(self.r_extrap, NoneExtrapolator):
            raise ValueError(f"Extrapolation not allowed above {self.x_grid[-1]}: requested {np.max(x)}")

        v = np.where(below, self.l_extrap.value(x), v)
        v = np.where(above, self.r_extrap.value(x), v)
        return v

    def pieces(self) -> PiecewisePoly:
        """ Piecewise polynomials of the interpolation """
        x, c, extrapolate = self.interp.pieces()
        return PiecewisePoly(x=x, c=c, extrapolate=extrapolate, x_left=float(self.x_grid[0]),
                             x_right=float(self.x_grid[-1]),
                             left=self.l_extrap.extrapolation_line('left'),
                             right=self.r_extrap.extrapolation_line('right'), eps=self.eps)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Sample points
    x = [0, 1, 2, 3, 4]
    y = [0.5, 0.8, 1.7, 1.4, 1.1]

    # Define interpolations
    interps = []
    interp = create_interpolation() # Default linear
    interps.append(['linear', interp])
    # interp = create_interpolation(interp='bspline', l_extrap='flat', r_extrap='flat', degree=2)
    interp = create_interpolation(interp='step', l_extrap='flat', r_extrap='flat',
                                  direction='left')
    interps.append(['i2', interp])

    for interp in interps:
        interp[1].set_data(x, y)

    # Calculate
    n_points = 100
    x_calc = np.linspace(-1, 5, n_points)
    x_calc = np.append(x_calc, x)
    x_calc = sorted(set(x_calc))
    interp_data = []
    for interp in interps:
        interp_data.append(interp[1].value(x_calc))

    # Test 0 dimension
    y_ = interp[1].value(0.5)
    print(y_)

    print(interps[1][1].value([0.0, 0.5, 1.0, 1.5, 4.0, 4.5]))

    # Plot
    plt.scatter(x, y, color='black', label='data')
    for i in range(len(interps)):
        plt.plot(x_calc, interp_data[i], label=interps[i][0])
    plt.legend(loc='upper right')
    plt.show()
