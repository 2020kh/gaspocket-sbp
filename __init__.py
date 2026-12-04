"""gaspocket -- forward modelling, inversion and identifiability analysis of
sub-bottom profiler data over a finite pocket of free gas in layered sediment.

Modules
-------
reflectivity : physical kernels -- bubbly-sediment wavenumber (Commander-Prosperetti with
               frame shear modulus), layer recursion, parametric transmit pattern, source
               spectrum, laterally uniform echo and Fourier synthesis.
edges        : exact point-source echo of a laterally uniform stack (wavenumber integral),
               layered ray Green's functions and the Kirchhoff integral over a disc pocket.
multiples    : generalised rays (internal multiples) with pocket masks and the
               angular-spectrum transmit beam W(omega, rho); full finite-pocket response.
invmodel     : fast one-dimensional model used inside the inversion (never used to make data).
invert       : data handling (stacking, time windows), staged search, exact Cramer-Rao
               bound with windowing, sandwich covariance, priors and radius estimation.

Conventions: time dependence exp(-i omega t), z downward, SI units (frequencies in Hz).
See docs/user_guide.md for inputs, outputs and options.
"""
__version__ = '1.0.0'
__all__ = ['reflectivity', 'edges', 'multiples', 'invmodel', 'invert']
