# Monochromatic intensity versus Q

{func}`~lauelab.energy.q_distribution` calculates a scattering-vector magnitude Q for each pixel from the photon energy and detector geometry. It reports the mean corrected detector intensity over pixels assigned to each uniform Q center. Only measured, selected pixels contribute to the profile; unmeasured scattering directions are not included.

{func}`~lauelab.energy.q_scan` applies the same per-pixel calculation to every frame of an energy scan and adds the frames of each sample position ({ref}`Energy scans <energy-scan-algorithm>`). {func}`~lauelab.energy.fit_q_peaks` fits one peak to each profile and calculates lattice strain ({ref}`Peak fits and strain <energy-fit-algorithm>`).

## Geometry and units

Let $E$ be photon energy in keV, $\mathbf{k}_i$ the unit incident direction, and $\mathbf{k}_f$ the unit ray from the sample to a detector pixel in the established laboratory convention. Then

$$
Q=\frac{2\pi E}{hc}|\mathbf{k}_f-\mathbf{k}_i|
 =\frac{4\pi E}{hc}\sin\theta,
$$

where $2\theta$ is the scattering angle and $hc=1.239841857\ \mathrm{keV\,nm}$, as in `EnergyScansN.ipf`. Q is in `1/nm` and includes the factor of two pi. Reflection simulation uses $hc=1.2398419739\ \mathrm{keV\,nm}$; this difference matters when comparing the two calculations at high precision.

The detector transform calculates laboratory positions in µm. The function subtracts sample depth from each position's beam-axis coordinate before normalizing the outgoing ray. It then calculates Q from the photon energy and the difference between outgoing and incident directions. {meth}`~lauelab.indexing.Geometry.pixels_to_q` returns unit scattering-vector directions; it does not calculate energy-dependent magnitudes.

For full-detector origin $s$, grouping $g$, and zero-based stored-frame coordinate $i$, the full-detector coordinate is $s+ig+(g-1)/2$. Use this fractional group center and the supplied depth consistently in the Q range, histogram and spacing estimate.

## Igor waves and NumPy arrays

The Igor routines use `image[p][q]`, where `p` is the detector x coordinate and `q` is y. Igor calls these its row and column dimensions. Its memory order is column-major, so its first dimension varies fastest. NumPy inputs use `image[y, x]`; C-order traversal also varies x fastest. The independent scalar reference loops over y outside x to reproduce the same physical traversal. The first NumPy subscript therefore corresponds to Igor's `q`. See the [WaveMetrics multidimensional wave conventions](https://docs.wavemetrics.com/igorpro/igor-basics/multidimensional-waves).

An Igor wave has dimension scales and units in addition to its values. `SetScale/I` specifies the first and last **sample coordinates**. `QDistribution.q_nm_inv` contains these coordinates explicitly, including both endpoint centers. See the [SetScale reference](https://docs.wavemetrics.com/igorpro/commands/setscale).

Tests use nonsquare images with unequal intensities, asymmetric geometry, grouping and depth so that axis swaps, flattening errors and omitted fractional offsets cannot cancel each other.

(energy-grid)=
## Grid and membership

The function calculates automatic endpoints from the minimum and maximum geometric Q of included pixels, regardless of intensity. To estimate spacing, it uses one diagonal grouped-pixel step at the approximate ROI midpoint. The midpoint is rounded to a stored pixel, then converted to its fractional full-detector group center. Both probe positions use the supplied depth. The center count is

$$
N=\operatorname{round}_{\rm Igor}\!\left(\frac{Q_{\max}-Q_{\min}}{dQ_{\rm est}}\right)+1.
$$

After choosing $N$, the actual spacing is $(Q_{\max}-Q_{\min})/(N-1)$. A pixel maps to index $\operatorname{round}_{\rm Igor}((Q-Q_{\min})/dQ)$. [Igor rounding](https://docs.wavemetrics.com/igorpro/commands/round) sends half ties away from zero; NumPy's round-to-even is not equivalent.

Explicit `q_first`, `q_last` and `q_points` use the same assignment rule. Endpoint bins extend half a step beyond the endpoint centers, with exact outer half ties falling outside the valid index range. The function omits out-of-range pixels from the profile and reports their count in the diagnostics. Empty bins are included in the result. No interpolation, endpoint clamping or automatic coarsening is applied.

The function raises `InputError` for zero spans, undefined or nonpositive spacing, fewer than two centers, spacing that cannot be represented in float64, or a count above the allocation limit.

## Correction formula

Subtract a matching supplied dark to obtain corrected pixel intensity $J$. Let exposure be $t_e$ in seconds, I0 count be $C_0$, scaler duration be $t_s$ in seconds and I0 gain be $G$. The default multiplicative correction is

$$
F=\frac{10^5}{t_e}\frac{t_s}{C_0}\frac{10^9}{G}.
$$

When I0 gain is omitted, the function uses $G=10^9$ and records this assumption in the provenance. The other quantities are required, and all supplied correction values must be positive and finite. For exposure-only normalization, $F=1/t_e$; for raw mode, $F=1$. A bin's sum is $F\sum J$, and its mean is that sum divided by assigned pixel occupancy.

Masked pixels are excluded before arithmetic and are omitted from both sums and occupancy. Zero and negative corrected intensities are valid. If a bin contains a nonfinite corrected intensity, its sum and mean are NaN, and its nonfinite-pixel count is positive. Other bins are unaffected. Finite-input overflow raises `InputError`. Float64 summation can depend slightly on accumulation order; integer occupancy and bin assignment are exact for the specified grid.

## Igor interoperability

The calculation is based on the single-image routine in [34IDE/LaueGo](https://github.com/34IDE/LaueGo/blob/69a3b0229dfca2e06a135621391051dd46e5928a/microN/EnergyScansN.ipf). When comparing profiles, account for the mask convention and occupancy: Igor's energy routine includes pixels whose mask value is 1 and counts excluded pixels with zero intensity. `q_distribution` uses nonzero mask values to exclude pixels from both sums and occupancy. See {ref}`Select pixels and Q centers <energy-pixels>` for mask conversion.

`q_distribution` uses fractional group centers and the supplied depth in the range, spacing estimate and histogram. It requires valid correction metadata and does not fit peaks, estimate a pedestal, or calculate statistical uncertainties.

(energy-scan-algorithm)=
## Energy scans

### Accumulation

Let frame $f$ of a position have photon energy $E_f$, normalization factor $F_f$ and dark-corrected intensity $J_{f,i}$ at included pixel $i$. Each pixel is assigned to the nearest center of one shared grid by the rule of {ref}`Grid and membership <energy-grid>`, using that frame's energy and depth. For bin $k$, the sum and the occupancy of the position are

$$
S_k=\sum_f F_f\sum_{i\in k}J_{f,i},\qquad N_k=\sum_f\left|\{i\in k\}\right|,
$$

and the mean is $S_k/N_k$. The mean is therefore weighted by pixel samples: a frame that contributes more pixels to a bin has more weight in it. It is not a mean of per-frame means. The empty-bin and nonfinite rules are those of one image, applied to the totals.

Frames are processed in order of depth, keeping the input order among frames of equal depth, and the per-pixel factor $|\mathbf{k}_f-\mathbf{k}_i|$ is calculated once for each depth and multiplied by $2\pi E_f/hc$ for each frame. A one-frame scan on an explicit grid therefore reproduces the sums, counts and means of `q_distribution` exactly.

### Automatic grid

The endpoints are the smallest and largest Q of an included pixel over all frames, each at its frame's energy and depth. The estimated spacing is

$$
dQ_{\rm est}=1.1\,\max_d\max\!\left(|Q_{m+\hat x}-Q_m|,\ |Q_{m+\hat y}-Q_m|,\ Q_m\frac{\Delta E}{E_{\max}}\right),
$$

where $Q_m$ is the Q of the rounded ROI midpoint pixel (as for one image) at the highest energy $E_{\max}$ and depth $d$, $m+\hat x$ and $m+\hat y$ are the next stored pixels in x and y, and the maximum is over the distinct frame depths. The factor 1.1 is Igor's `DEFAULT_dQfactor`. For each position, the differences between consecutive sorted energies of its frames below 0.2 eV are discarded and the lower median of the rest is its energy step; $\Delta E$ is the lower median of the nonzero steps of the positions. When no position has a step, $\Delta E$ is calculated in the same way from the energies of all frames, and it is zero when no difference remains. Positions that repeat one energy sweep with small offsets therefore keep the step of the sweep. The center count and assignment follow {ref}`Grid and membership <energy-grid>`.

### Positions

For each coordinate in `group_by`, the frame values are sorted and divided where adjacent values differ by more than the tolerance $\tau$. A group whose values span more than $\tau$ is refused. Two frames belong to the same position when they are in the same group along every selected coordinate. Coordinates are the recorded sample `x`, `y`, `z` in the acquisition coordinate system, in µm, and the explicit or stored depth. No positioner coordinate transformation is applied.

(energy-fit-algorithm)=
## Peak fits and strain

### Models

{func}`~lauelab.energy.fit_q_peaks` minimizes the unweighted sum of squared residuals of $b+A\,g(Q-Q_c)$ with $g(0)=1$:

| Shape | $g(x)$ | FWHM | Area $\int A\,g\,dQ$ |
|---|---|---|---|
| Lorentzian | $\gamma^2/(x^2+\gamma^2)$ | $2\gamma$ | $\pi A\gamma$ |
| Gaussian | $\exp(-x^2/2\sigma^2)$ | $2\sqrt{2\ln2}\,\sigma$ | $A\sigma\sqrt{2\pi}$ |
| Voigt | $V(x;\sigma,\gamma)/V(0;\sigma,\gamma)$ | $0.5346f_L+\sqrt{0.2166f_L^2+f_G^2}$ | $A/V(0;\sigma,\gamma)$ |

$V$ is the unit-area Voigt profile (`scipy.special.voigt_profile`), $f_L=2\gamma$ and $f_G=2\sqrt{2\ln2}\,\sigma$. The Voigt FWHM is the Olivero–Longbothum approximation, accurate to 0.02 %. Widths are bounded below by a small positive value; the other parameters are unbounded. The fit runs in coordinates scaled to the window and to the intensity range of the fitted points, with SciPy's trust-region reflective least squares. A Voigt fit starts from a Gaussian fit, as in Igor.

A fit is `"failed"` when the optimizer does not converge, a value is not finite, or the fitted center is outside the Q range of the fitted points or not positive. A converged fit with $A\le0$ is a dip or a flat line and is reported as `"no_peak"`; Igor's `fitOneQhist` makes neither test. `"fitted"` is not a significance test: a profile of noise can be fitted with $A>0$, so compare $A$ with its standard error before using the center.

### Window

Without `window`, the profile must have at least six finite values. Let $i_{\max}$ be the index of the first maximum and $n$ the number of values. The maximum must satisfy $2\le i_{\max}\le n-3$. With half $h=\frac12(y_{\max}+\max(y_{\min},0))$, the window extends from $i_{\max}$ in each direction to the first value below $h$, inclusive, or to the end of the profile; NaN values are passed over. A window narrower than five index steps is widened by one index on each side, within the profile, until it spans five. These are the rules of Igor's `getPercentOfPeak(Qhist, 0.5, lo, hi, 5)`. Only the finite values in the window are fitted; at least five, and at least the number of parameters, are required.

### Errors

With Jacobian $J$ at the solution, $n$ fitted points and $p$ parameters, the covariance is $(J^{\mathsf T}J)^{-1}\,\mathrm{SSR}/(n-p)$. Errors of the FWHM, area and amplitude are propagated linearly with the full covariance. Errors are not reported when $n=p$, when $J$ has rank below $p$, or when a width is at its lower bound.

### Strain

With reference spacing $d_0$, $Q_0=2\pi/d_0$ and

$$
\varepsilon=\frac{d}{d_0}-1=\frac{Q_0}{Q_c}-1,\qquad \sigma_\varepsilon=\frac{Q_0}{Q_c^2}\,\sigma_{Q_c}.
$$

## Igor interoperability for scans and fits

The scan reduction and the fits are based on `Fill_Q_Positions`, `FillQhist1image`, `fitOneQhist`, `getPercentOfPeak` and `reFitAllQdistributions` in the same `EnergyScansN.ipf`, and on `FindStepSizeInVec` in `General/Utility_JZT.ipf`. When you compare results, account for these differences:

- Masked pixels are omitted from occupancy, as for one image.
- Igor skips a frame that is entirely zero after dark subtraction, so the frame adds no occupancy and the mean of the bins it shares with other energies increases. `q_scan` includes such frames, because a zero is a measured value, and lists them in the diagnostics.
- Igor calculates the energy step from consecutive acquisition energies, discards steps below 0.2 eV, and rounds the result to 0.01 eV. `q_scan` uses consecutive sorted energies within each position and does not round, so the result does not depend on the acquisition order.
- Igor's spacing probe assigns the ROI's y midpoint to the x coordinate and leaves y unset, and its cached `sin θ` array is recalculated at the lowest depth instead of the new depth. `q_scan` probes the ROI midpoint and calculates Q at each frame's depth.
- Igor infers an X, H and depth raster from positioner values and asks you to correct it. `q_scan` groups recorded coordinates by the rule above and returns a list of positions, without a raster and without Igor's sign changes of the positioner coordinates.
- `Q_SumAllPositions` adds the normalized profiles of all positions after replacing NaN with zero. `group_by=()` adds pixel samples instead, which gives a different mean when the positions have different occupancies.
- Igor reports `K1` of its Voigt fit as the amplitude and approximates the Voigt FWHM differently; `fit_q_peaks` reports the height above background and the Olivero–Longbothum FWHM.
- Igor's single fit uses the exact strain $-(Q_c-Q_0)/Q_c$, which equals $Q_0/Q_c-1$, with the error $\sigma_{Q_c}/Q_0$; its maps use the linear $-\Delta Q/Q_0$. `fit_q_peaks` uses the exact strain and propagates its error at $Q_c$.

## Validation

`tests/data/energy/reference.py` implements scalar detector geometry, Q assignment and correction sums independently of the production NumPy code, with no `lauelab` imports. Source revision, source hashes, fixture parameters and numeric tolerances are recorded in `tests/data/energy/provenance.json`. Tests compare bin membership and counts exactly and compare floating-point values within the documented tolerances.

Separate flat-detector cases have analytic expected Q values. Scan tests compare accumulation with hand-computed sums over frames of different energies, occupancies and normalization factors, compare the automatic scan grid with the scalar reference, and check that a one-frame scan reproduces `q_distribution` exactly. Fit tests recover the height, area, FWHM and center of exact Lorentzian, Gaussian and Voigt profiles, compare reported center and width errors with the scatter of repeated fits to noisy profiles, and check each case of the window rule. Synthetic rings at known Q exercise the image, correction and persistence workflow. The validation evidence consists of these analytic and source-derived Python checks; it does not include measured monochromatic data, measured energy scans or execution in Igor.
