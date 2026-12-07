# Stochastic Differential Equations Lab

A mathematical and computational investigation of stochastic
differential equations, stochastic calculus, numerical approximation
methods, and Brownian and Lévy-driven stochastic processes.

**Author:** Umair Riaz Chohan  
**University:** University of Turin, Italy  
**Program:** MSc in Stochastics and Data Science

## Research Overview

This repository investigates the mathematical foundations and
numerical approximation of stochastic differential equations
through analytical derivations, reproducible computational
experiments, and automated software testing.

The project also provides mathematical foundations for
investigating the limitations of Brownian-driven stochastic
differential equation models for stochastic gradient descent
in deep neural networks.

## Research Objectives

- Investigate fundamental stochastic processes.
- Develop numerical methods for stochastic differential equations.
- Investigate Itô stochastic integration and stochastic calculus.
- Quantify strong and weak numerical convergence.
- Compare Brownian and Lévy-driven stochastic systems.
- Investigate continuous-time approximations of stochastic optimization.
- Develop reusable and tested scientific computing implementations.

## Research Notebooks

| No. | Research Notebook | Status |
|:---:|-------------------|--------|
| 01 | [Brownian Motion and Wiener Processes](notebooks/01_brownian_motion.ipynb) | Completed |
| 02 | [Itô Stochastic Integration](notebooks/02_ito_stochastic_integration.ipynb) | Completed |
| 03 | [Itô's Formula and Stochastic Calculus](notebooks/03_ito_formula_stochastic_calculus.ipynb) | Completed |
| 04 | [Classical SDEs and Exact Solutions](notebooks/04_classical_sdes_exact_solutions.ipynb) | Completed |
| 05 | [Euler–Maruyama Method](notebooks/05_euler_maruyama_method.ipynb) | Completed |
| 06 | [Milstein Method](notebooks/06_milstein_method.ipynb) | Completed |
| 07 | [Strong and Weak Convergence](notebooks/07_strong_weak_convergence.ipynb) | Completed |
| 08 | [Multidimensional SDEs](notebooks/08_multidimensional_sdes.ipynb) | Completed |
| 09 | [Lévy-Driven SDEs](notebooks/09_levy_driven_sdes.ipynb) | Completed |
| 10 | SDE Approximations of SGD | Planned |

---

## Experiment 01: Brownian Motion and Wiener Processes

This experiment investigates the mathematical, statistical
and pathwise properties of standard Brownian motion and
related Gaussian stochastic processes.

[View Research Notebook](notebooks/01_brownian_motion.ipynb)

### Mathematical Methods

- Gaussian stochastic processes
- Independent and stationary increments
- Covariance kernel analysis
- Brownian self-similarity
- Hurst exponent estimation
- Quadratic variation
- Infinite total variation
- Martingale theory
- Conditional expectations
- Reflection principle
- First-passage time distributions
- Brownian bridges
- Multivariate Gaussian distributions
- Cholesky decomposition
- Matrix-valued quadratic covariation
- Monte Carlo uncertainty analysis
- Log-log convergence regression

### Key Numerical Results

| Experiment | Estimated exponent | Theoretical exponent |
|---|---:|---:|
| Brownian variance scaling | 1.000417 | 1.0 |
| Hurst exponent | 0.499032 | 0.5 |
| Quadratic variation variance | -1.000681 | -1.0 |
| Quadratic variation RMSE | -0.500336 | -0.5 |
| Total variation growth | 0.499843 | 0.5 |
| First-passage analytical tail | 0.498505 | 0.5 |
| First-passage empirical tail | 0.497298 | 0.5 |
| Matrix quadratic variation RMSE | -0.498335 | -0.5 |

### Additional Numerical Findings

| Metric | Numerical result |
|---|---:|
| Mean absolute increment correlation | 0.005612 |
| Maximum absolute increment correlation | 0.020428 |
| Final mean quadratic variation | 0.999756 |
| Final mean total variation | 72.205353 |
| Brownian bridge midpoint variance | 0.249527 |
| Theoretical bridge midpoint variance | 0.250000 |
| Relative bridge covariance error | 1.0017% |
| Relative multidimensional covariance error | 1.7582% |
| Exact first-passage KS statistic | 0.002427 |

The numerical results are consistent with established
analytical predictions.

### Gaussian Increments

![Gaussian Increments](figures/bm_gaussian_increments.png)

### Independence of Increments

![Increment Independence](figures/bm_increment_independence.png)

### Stationary Increments

![Stationary Increments](figures/bm_stationary_increments.png)

### Brownian Covariance Structure

![Covariance Structure](figures/bm_covariance_structure.png)

### Brownian Self-Similarity

![Self Similarity](figures/bm_self_similarity.png)

### Hurst Exponent

![Hurst Exponent](figures/bm_hurst_exponent.png)

### Quadratic and Total Variation

![Variation Convergence](figures/bm_variation_convergence.png)

### Pathwise Variation

![Pathwise Variation](figures/bm_pathwise_variation.png)

### Exact Quadratic Variation Distribution

![Quadratic Variation Distribution](figures/bm_quadratic_variation_distribution.png)

### Martingale Properties

![Martingale Expectations](figures/bm_martingale_expectations.png)

### Conditional Martingale Analysis

![Conditional Martingales](figures/bm_conditional_martingales.png)

### Reflection Principle

![Reflection Principle](figures/bm_reflection_principle.png)

### First-Passage Times

![First Passage Times](figures/bm_first_passage_times.png)

### Brownian Bridges

![Brownian Bridges](figures/bm_brownian_bridge_paths.png)

### Brownian Bridge Covariance

![Bridge Covariance](figures/bm_bridge_covariance.png)

### Multidimensional Brownian Motion

![Multidimensional Paths](figures/bm_multidimensional_paths.png)

### Multidimensional Covariance

![Multidimensional Covariance](figures/bm_multidimensional_covariance.png)

### Matrix-Valued Quadratic Variation

![Matrix Quadratic Variation](figures/bm_matrix_quadratic_variation.png)

---

## Reusable Scientific Computing Modules

The repository includes reusable Python implementations of:

- Standard Brownian motion.
- Brownian bridges with prescribed endpoints.
- Multidimensional correlated Brownian motion.

### Numerical SDE Solvers

The reusable numerical solvers in `src/solvers.py` implement:

- Euler–Maruyama discretization.
- Scalar Milstein discretization.
- Shared simulation parameter validation.
- Externally supplied Brownian increments.
- Reproducible random number generation.
- Coupled numerical experiments.

Both solvers use the standardized coefficient convention
`coefficient(t, x)` and the step-count parameter `N`.

```python
from src.solvers import euler_maruyama, milstein

times, paths = euler_maruyama(
    drift,
    diffusion,
    x0=1.0,
    T=1.0,
    N=100,
    n_paths=1000,
    seed=42
)

times, paths = milstein(
    drift,
    diffusion,
    diffusion_derivative,
    x0=1.0,
    T=1.0,
    N=100,
    n_paths=1000,
    seed=42
)
```

Both solvers return a time grid of shape `(N + 1,)`
and a trajectory array of shape `(n_paths, N + 1)`.

Externally generated Brownian increments can be supplied
through the `dW` parameter to support pathwise comparisons.


## Automated Testing

The repository contains 118 automated tests validating
stochastic processes, stochastic integration and numerical
SDE solvers.

### Test Suite

| Test module | Number of tests |
|---|---:|
| Stochastic processes | 7 |
| Brownian bridges | 7 |
| Multidimensional Brownian motion | 9 |
| Ito stochastic integration | 23 |
| Euler–Maruyama solver | 34 |
| Milstein solver | 38 |
| **Total** | **118** |

### Validation Coverage

- Output dimensions and initial conditions.
- Time-grid construction.
- Random seed reproducibility.
- External Brownian increment reproducibility.
- Covariance matrix validation.
- Brownian bridge variance.
- Statistical covariance recovery.
- Deterministic consistency.
- Exact arithmetic Brownian motion recovery.
- Time-dependent and state-dependent coefficients.
- Multiplicative noise discretization.
- Milstein correction term.
- Nonlinear diffusion derivatives.
- Additive-noise equivalence.
- Invalid simulation parameter rejection.
- Non-finite Brownian increment rejection.

### Running the Tests

```bash
python -m pytest tests/ -v
```

Latest recorded regression result:

```text
118 passed in 0.26s
```

The recorded execution time is hardware dependent.

### Clean-Kernel Notebook Validation

Notebooks 05 and 06 have both been successfully executed
from fresh Jupyter kernels following solver standardization.

Notebook 09 has also been independently executed from a
clean kernel, with all 96 populated cells completed,
zero execution errors and all 13 internal numerical
validation checks passed.

```bash
jupyter nbconvert --to notebook --execute \
    notebooks/05_euler_maruyama_method.ipynb \
    --output 05_validation.ipynb \
    --output-dir /tmp \
    --ExecutePreprocessor.timeout=1200

jupyter nbconvert --to notebook --execute \
    notebooks/06_milstein_method.ipynb \
    --output 06_validation.ipynb \
    --output-dir /tmp \
    --ExecutePreprocessor.timeout=1200
```

Notebook 09 clean-kernel validation:

```bash
python -m jupyter nbconvert --to notebook --execute \
    notebooks/09_levy_driven_sdes.ipynb \
    --output 09_validation.ipynb \
    --output-dir /tmp \
    --ExecutePreprocessor.timeout=1200
```

| Validation component | Result |
|----------------------|--------|
| Total cells | 96 |
| Code cells | 64 |
| Markdown cells | 32 |
| Execution errors | 0 |
| Unexecuted code cells | 0 |
| Internal numerical checks | 13/13 passed |
| Repository regression tests | 118/118 passed |

The notebook-specific numerical checks are distinct from
the existing repository unit tests. The regression suite
does not independently test every notebook-local Lévy
simulation function.

Successful automated testing and notebook execution
support computational reproducibility but do not
constitute mathematical proofs of convergence.

## Repository Structure

```text
Stochastic-Differential-Equations-Lab/
├── notebooks/
│   ├── 01_brownian_motion.ipynb
│   ├── 02_ito_stochastic_integration.ipynb
│   ├── 03_ito_formula_stochastic_calculus.ipynb
│   ├── 04_classical_sdes_exact_solutions.ipynb
│   ├── 05_euler_maruyama_method.ipynb
│   ├── 06_milstein_method.ipynb
│   ├── 07_strong_weak_convergence.ipynb
│   ├── 08_multidimensional_sdes.ipynb
│   └── 09_levy_driven_sdes.ipynb
├── src/
│   ├── __init__.py
│   ├── processes.py
│   ├── integrators.py
│   ├── solvers.py
│   └── metrics.py
├── tests/
│   ├── test_processes.py
│   ├── test_brownian_bridge.py
│   ├── test_multidimensional_brownian.py
│   ├── test_integrators.py
│   ├── test_euler_maruyama.py
│   └── test_milstein.py
├── experiments/
├── figures/
├── results/
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation

```bash
git clone https://github.com/UmairChohan25/Stochastic-Differential-Equations-Lab.git

cd Stochastic-Differential-Equations-Lab

python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt

jupyter lab
```

## Technology Stack

- Python
- NumPy
- SciPy
- Pandas
- Matplotlib
- JupyterLab
- pytest
- Git and GitHub

## Reproducibility

- Fixed random seeds.
- Analytical mathematical benchmarks.
- Coupled stochastic trajectories.
- Exported numerical results in CSV format.
- Scientific visualizations in PNG format.
- Reusable simulation functions.
- Automated software tests.
- Documented mathematical assumptions and limitations.

## Connection with Master's Thesis

**A Study of the Limits of Brownian SDE Models for SGD
in Deep Neural Networks**

This repository develops mathematical and computational
tools relevant to evaluating continuous-time
approximations of stochastic optimization algorithms.

In particular, Gaussianity, covariance structure,
quadratic variation and stochastic integration provide
important benchmarks for investigating the suitability
of Brownian-driven stochastic models.

Notebook 04 extends this connection through a controlled scalar quadratic SGD benchmark. It isolates the effect of learning rate and curvature on the accuracy of the first-order Ornstein–Uhlenbeck approximation, even with Gaussian gradient noise. The current experiments investigate mathematical models rather than empirical neural network gradient noise.

Notebook 08 extends the scalar SGD benchmark to
multidimensional quadratic optimization. It isolates
finite-learning-rate covariance bias, anisotropic
gradient noise, low-rank stochastic forcing and
distributional differences under matched covariance.

The experiments demonstrate that matching leading
conditional drift and covariance is not sufficient
to establish distributional equivalence between
discrete SGD and its Brownian diffusion approximation.

These are controlled mathematical experiments rather
than empirical investigations of deep neural network
gradient noise.

## Related Research Repository

[Weak Convergence Lab](https://github.com/UmairChohan25/weak-convergence-lab)

A complementary computational investigation of probability
theory, classical and generalized limit theorems,
functional weak convergence, probability metrics
and Edgeworth expansions.
---

## Experiment 02: Itô Stochastic Integration

This experiment investigates the mathematical
construction and numerical approximation of
stochastic integrals with respect to Brownian motion.

[View Research Notebook](notebooks/02_ito_stochastic_integration.ipynb)

### Mathematical Methods

- Simple predictable stochastic processes
- Left-point stochastic Riemann sums
- Itô isometry
- Cross-isometry
- Martingale properties
- Conditional expectations
- Gaussian and non-Gaussian stochastic integrals
- Strong convergence analysis
- Brownian bridge reference sampling
- Itô-Stratonovich conversion
- Anticipative counterexamples
- Multidimensional stochastic integration
- Matrix-valued covariance identities
- Monte Carlo uncertainty analysis

### Strong Convergence Results

| Integrand | Estimated exponent | Theoretical exponent |
|---|---:|---:|
| Linear time | 1.004438 | 1.0 |
| Brownian | 0.499658 | 0.5 |
| Quadratic | 0.500708 | 0.5 |
| Exponential | 0.505153 | 0.5 |

### Selected Numerical Results

| Metric | Result |
|---|---:|
| Constant integrand maximum error | 0.0 |
| Brownian integral algebraic error | 7.99e-15 |
| Constant matrix algebraic error | 4.44e-15 |
| Conditional intervals containing zero | 47/50 |
| Anticipative isometry discrepancy | 1.922376 |
| Constant matrix covariance relative error | 1.3268% |
| Time-dependent covariance relative error | 0.7181% |

### Deterministic Stochastic Integrals

![Deterministic Integrals](figures/ito_deterministic_distributions.png)

### Itô Isometry

![Ito Isometry](figures/ito_adapted_isometry.png)

### Non-Gaussian Stochastic Integrals

![Non-Gaussian Integrals](figures/ito_nongaussian_integral.png)

### Strong Convergence

![Strong Convergence](figures/ito_exact_benchmark_convergence.png)

### Itô versus Stratonovich Integration

![Integration Conventions](figures/ito_integration_conventions.png)

### Cross-Isometry

![Cross Isometry](figures/ito_cross_isometry.png)

### Anticipative Counterexample

![Anticipative Counterexample](figures/ito_anticipative_counterexample.png)

### Multidimensional Stochastic Integration

![Multidimensional Integrals](figures/ito_multidimensional_paths.png)

### Nonlinear Correlation Transformation

![Correlation Transformation](figures/ito_correlation_transformation.png)

### Research Relevance

The experiment provides mathematical and computational
foundations for analysing Brownian-driven stochastic
differential equations and stochastic optimization.

It demonstrates that Gaussian driving processes
can produce non-Gaussian stochastic integral outputs,
and highlights the importance of predictability,
integration conventions and covariance structures.

---

## Experiment 03: Itô's Formula and Stochastic Calculus

This notebook develops the stochastic calculus foundations used to derive exact solutions in Experiment 04, including Itô's formula and transformations of Brownian-driven stochastic processes.

[View Research Notebook](notebooks/03_ito_formula_stochastic_calculus.ipynb)

---

## Experiment 04: Classical SDEs and Exact Solutions

This experiment investigates exact analytical solutions, exact grid-point simulation, statistical validation and the limitations of first-order diffusion approximations to discrete stochastic optimization.

[View Research Notebook](notebooks/04_classical_sdes_exact_solutions.ipynb)

### Mathematical Methods

- Arithmetic and geometric Brownian motion (ABM and GBM)
- Itô transformations and integrating factors
- Exact Gaussian transition distributions
- Ornstein–Uhlenbeck (OU) mean reversion and invariant distributions
- Stationary initialization and exponential autocorrelation
- Mean-reversion parameter estimation and ergodic time averages
- Brownian bridge endpoint constraints and covariance kernels
- Time-dependent linear SDEs with decreasing diffusion
- Kolmogorov–Smirnov goodness-of-fit tests and Benjamini–Yekutieli correction
- Discrete Gaussian SGD and first-order OU diffusion approximations
- Empirical Wasserstein-1 distances and analytical Wasserstein-2 asymptotics

### Exact SDE Validation

| Process | Empirical mean | Theoretical mean | Empirical variance | Theoretical variance | KS p-value |
|---|---:|---:|---:|---:|---:|
| ABM (terminal) | 1.515380 | 1.500000 | 0.644710 | 0.640000 | 0.053047 |
| GBM (terminal) | 1.358725 | 1.349859 | 0.322804 | 0.316157 | 0.177249 |
| OU (terminal) | 2.002293 | 2.000136 | 0.156389 | 0.160000 | 0.673443 |
| Brownian bridge (midpoint) | 0.003713 | 0.000000 | 0.249316 | 0.250000 | 0.508400 |

None of these specified marginal laws was rejected at the 5% significance level. This does not prove equality of the complete process laws. The ABM result is close to the significance threshold.

### Stationarity, Temporal Dependence and Time-Dependent Diffusion

| Metric | Numerical result | Theoretical benchmark |
|---|---:|---:|
| OU mean-reversion rate | 1.964851 | 2.000000 |
| OU half-life | 0.352773 | 0.346574 |
| OU correlation time | 0.508944 | 0.500000 |
| Long-run time-averaged mean | 1.983298 | 2.000000 |
| Long-run second central moment | 0.160814 | 0.160000 |
| Brownian bridge covariance RMSE | 0.000995 | 0 |
| Brownian bridge maximum covariance error | 0.003264 | 0 |
| Time-dependent SDE peak variance time | 0.570000 | 0.600798 |
| Time-dependent SDE maximum variance | 0.135928 | 0.131923 (grid) |

The five time-dependent SDE marginal tests remained unrejected after Benjamini–Yekutieli correction. The OU autocorrelation fitting window was informed by the known theoretical model, and the long-run results illustrate rather than prove ergodicity.

### SGD Diffusion Approximation: Key Research Result

For a scalar quadratic objective with curvature $h>0$, learning rate $\eta$ and independent Gaussian gradient noise of variance $\sigma_g^2$, discrete SGD is stable when $0<\eta h<2$.

The exact stationary variance and first-order OU approximation are

$$
V_{\mathrm{SGD}}=\frac{\eta\sigma_g^2}{h(2-\eta h)},\qquad
V_{\mathrm{OU}}=\frac{\eta\sigma_g^2}{2h}.
$$

The relative stationary variance underestimation is exactly $\eta h/2$.

| Learning rate (h = 2) | Exact SGD stationary variance | OU stationary variance | OU underestimation |
|---:|---:|---:|---:|
| 0.005 | 0.001256 | 0.001250 | 0.5% |
| 0.010 | 0.002525 | 0.002500 | 1% |
| 0.025 | 0.006410 | 0.006250 | 2.5% |
| 0.050 | 0.013158 | 0.012500 | 5% |
| 0.100 | 0.027778 | 0.025000 | 10% |
| 0.200 | 0.062500 | 0.050000 | 20% |
| 0.400 | 0.166667 | 0.100000 | 40% |
| 0.600 | 0.375000 | 0.150000 | 60% |
| 0.800 | 1.000000 | 0.200000 | 80% |
| 0.950 | 4.750000 | 0.237500 | 95% |

The Monte Carlo experiment used 10,000 trajectories per learning rate. Empirical terminal Wasserstein-1 distances increased from 0.000074 to 1.369483 across the selected learning rates. Terminal comparisons use matched observation times within each learning-rate experiment, which are not identical across all learning rates.

### Stationary Wasserstein Convergence

| Metric | Result |
|---|---:|
| Estimated analytical Wasserstein-2 exponent | 1.500716 |
| Theoretical exponent | 1.500000 |

For fixed positive curvature and noise variance, the stationary Gaussian distributions satisfy

$$
W_2=\frac{\sigma_g\sqrt{h}}{4\sqrt{2}}\eta^{3/2}+O(\eta^{5/2}).
$$

The fitted exponent numerically confirms the scaling of the analytical formula. It is not a Monte Carlo estimate or a universal weak or strong convergence rate for SGD.

### Research Relevance

Even with exactly quadratic loss and Gaussian gradient noise, the first-order OU approximation increasingly underestimates stationary SGD variance near the discrete stability boundary. This isolates a finite-learning-rate limitation independently of non-Gaussianity. The scalar benchmark does not establish the validity or invalidity of diffusion models for actual deep neural networks.

### References

- Särkkä, S., & Solin, A. (2019). *Applied Stochastic Differential Equations*. [Cambridge University Press](https://doi.org/10.1017/9781108186735).
- Mandt, S., Hoffman, M. D., & Blei, D. M. (2017). [Stochastic Gradient Descent as Approximate Bayesian Inference](https://www.jmlr.org/papers/v18/17-214.html). JMLR.
- Li, Q., Tai, C., & E, W. (2019). [Stochastic Modified Equations and Dynamics of Stochastic Gradient Algorithms I: Mathematical Foundations](https://www.jmlr.org/papers/v20/17-526.html). JMLR.

---

## Experiment 05: Euler–Maruyama Method

This notebook investigates the Euler–Maruyama numerical approximation of Itô SDEs. Its reusable solver also provides the baseline for the coupled comparisons in Experiment 06.

[View Research Notebook](notebooks/05_euler_maruyama_method.ipynb)

---

## Experiment 06: Milstein Method

This experiment investigates scalar Milstein discretization, strong and weak convergence, additive-noise equivalence, computational efficiency and mean-square stability.

[View Research Notebook](notebooks/06_milstein_method.ipynb)

### Mathematical Methods

- Scalar Itô–Taylor expansion and diffusion derivative correction
- Coupled Brownian increments and exact GBM benchmarks
- Terminal MAE and RMSE; global and asymptotic log-log convergence regression
- Analytical GBM raw moments using Gauss–Hermite quadrature
- Paired Monte Carlo weak-bias estimation and pointwise confidence intervals
- Exact OU transitions coupled with ordinary Brownian increments
- Repeated median-runtime benchmarking and accuracy–cost comparisons
- Analytical mean-square stability regions for real scalar linear SDEs

### Numerical Convergence Results

| Experiment | Euler–Maruyama | Milstein | Theoretical orders (Euler / Milstein) |
|---|---:|---:|---:|
| GBM strong MAE | 0.496450 | 0.990563 | 0.5 / 1.0 |
| GBM strong RMSE | 0.507268 | 0.991517 | 0.5 / 1.0 |
| GBM weak first moment | 0.996924 | 0.996924 | 1.0 / 1.0 |
| GBM weak second moment | 0.992213 | 0.992989 | 1.0 / 1.0 |
| GBM weak third moment | 0.985166 | 0.990467 | 1.0 / 1.0 |
| OU strong RMSE | 1.008968 | 1.008968 | 1.0 / 1.0 |

The GBM strong experiment uses 10,000 coupled trajectories across eight resolutions (8–1,024 steps). The weak orders are fitted to analytical discrete-time moment errors, not noisy Monte Carlo estimates. For the additive-noise OU benchmark, the maximum difference between the two numerical methods is exactly zero in the recorded simulation.

### Computational Efficiency

| Target RMSE | Euler steps | Milstein steps | Observed Milstein speedup |
|---:|---:|---:|---:|
| 0.05 | 16 | 8 | 1.37x |
| 0.02 | 64 | 8 | 5.51x |
| 0.01 | 256 | 16 | 12.00x |
| 0.005 | 1024 | 32 | 24.46x |

The recorded benchmark uses 5,000 trajectories and five runtime repetitions per resolution, excluding random-number generation. Milstein has 35.67–83.17% overhead at identical resolutions, but achieves all seven tested accuracy targets compared with four for Euler–Maruyama. Speedups are specific to the recorded hardware, implementations, tested grid and empirical RMSE targets; they are not universal performance guarantees.

### Mean-Square Stability

For the real scalar linear test equation with drift coefficient lambda = -2 and diffusion coefficient beta = 1, the strict stable step-size thresholds are 0.75 for Euler–Maruyama and 2/3 for Milstein. At step size 0.7, the second-moment amplification factors are 0.86 and 1.105, respectively. Thus Euler–Maruyama is stable while explicit Milstein is unstable in this example.

### Research Relevance

The results distinguish pathwise accuracy, expectation accuracy, stability and computational cost. A higher-order discretization can improve the numerical approximation of a chosen SDE without establishing whether that SDE accurately models discrete SGD. These experiments concern scalar benchmark equations rather than empirical deep neural network gradient noise.

### References

- Higham, D. J. (2001). [An Algorithmic Introduction to Numerical Simulation of Stochastic Differential Equations](https://doi.org/10.1137/S0036144500378302). SIAM Review.
- Kloeden, P. E., & Platen, E. (1992). [Numerical Solution of Stochastic Differential Equations](https://doi.org/10.1007/978-3-662-12616-5). Springer.
- Buckwar, E., & Sickenberger, T. [A comparative linear mean-square stability analysis of Maruyama- and Milstein-type methods](https://arxiv.org/abs/0912.1968).

---

## Experiment 07: Strong and Weak Convergence

This experiment investigates the interaction between
numerical discretization bias, strong approximation error,
Monte Carlo sampling uncertainty and variance reduction
for stochastic differential equations.

[View Research Notebook](notebooks/07_strong_weak_convergence.ipynb)

### Mathematical and Statistical Methods

- Nested Brownian discretizations and common random numbers
- Exact geometric Brownian motion reference solutions
- Analytical strong RMSE benchmarks
- Terminal and maximum grid-point L1, L2 and L4 errors
- Global and local convergence-order estimation
- Fitting-range sensitivity analysis
- Trajectory-level bootstrap uncertainty quantification
- Analytical polynomial weak bias through Gaussian moments
- Lognormal quadrature for nonlinear observables
- Conventional and coupled Monte Carlo weak estimation
- Observable-dependent variance reduction
- Monte Carlo noise-floor and sample-size analysis
- Independent-pilot control variate estimation
- Exact Ornstein–Uhlenbeck noise coupling
- Non-globally Lipschitz drift stress testing
- Tamed Euler discretization
- Repeated computational efficiency benchmarking

### Experimental Configuration

| Parameter | Value |
|---|---:|
| Initial condition | 1.0 |
| GBM drift | 0.2 |
| GBM diffusion | 0.4 |
| Terminal time | 1.0 |
| Monte Carlo trajectories | 20,000 |
| Discretization levels | 9 |
| Minimum time steps | 8 |
| Maximum time steps | 2,048 |
| Bootstrap replications | 1,000 |
| Observable functions | 9 |
| Random seed | 42 |

### Strong Convergence Results

| Method | Empirical order | Analytical finite-grid order | Theoretical order |
|---|---:|---:|---:|
| Euler–Maruyama | 0.501224 | 0.500752 | 0.5 |
| Milstein | 0.997585 | 0.999199 | 1.0 |

The primary regression uses the five finest
discretization levels.

### Bootstrap Uncertainty

| Method | Bootstrap mean | Bootstrap SE | 95% percentile interval |
|---|---:|---:|---|
| Euler–Maruyama | 0.501080 | 0.003806 | [0.493619, 0.508480] |
| Milstein | 0.997589 | 0.001732 | [0.994197, 1.001132] |

Both analytical finite-grid orders and asymptotic
theoretical orders lie within the corresponding
terminal RMSE bootstrap intervals.

All 18 analytical strong RMSE benchmarks lie within
their individual delta-method confidence intervals.

Maximum grid-point convergence estimates exhibit
finite-resolution effects that are less apparent in
terminal-time error measurements.

### Weak Convergence Results

| Observable | EM conventional | EM coupled | Milstein conventional | Milstein coupled |
|---|---:|---:|---:|---:|
| Identity | 0.072704 | 1.128508 | 0.048118 | 0.994625 |
| Quadratic | 0.075057 | 1.236732 | 0.054039 | 0.996531 |
| Cubic | 0.089170 | 0.992706 | 0.055842 | 0.996651 |
| Quartic | 0.099426 | 0.881985 | 0.054149 | 0.996283 |

Conventional Monte Carlo estimates substantially
underestimate the analytical first-order weak
convergence rates over the selected refinement range.

Coupled estimation recovers approximately first-order
weak convergence for Milstein across the continuous
observables investigated.

Euler–Maruyama also benefits from coupling, although
some observable biases remain difficult to resolve.

### Monte Carlo Noise-Floor Analysis

| Metric | Conventional | Coupled |
|---|---:|---:|
| Individually detectable weak biases | 18/162 | 130/162 |
| Polynomial comparisons below one-SE noise floor | 60/72 | 2/72 |
| Noise-dominated polynomial comparisons | 83.33% | 2.78% |

Coupling reduces the number of noise-dominated
polynomial bias comparisons by approximately 96.67%.

All 72 analytical polynomial biases lie within their
corresponding individual paired confidence intervals.

### Variance Reduction

Selected variance reduction factors at the finest
discretization level are:

| Observable | Euler–Maruyama | Milstein |
|---|---:|---:|
| Identity | 23,543x | 65,208,570x |
| Quadratic | 18,419x | 26,004,350x |
| Cubic | 11,813x | 10,007,160x |
| Quartic | 6,668x | 4,540,497x |
| Gaussian kernel | 23,207x | 165,590,200x |

These quantities compare estimated sampling variances.
They do not represent computational speedups.

### Additional SDE Benchmarks

The additive-noise Ornstein–Uhlenbeck experiment
produces an empirical strong convergence order of
approximately 1.006277, consistent with the
first-order strong convergence expected for this model.

The nonlinear cubic-drift stress experiment illustrates
the potential numerical instability of explicit Euler
discretization and the stabilizing effect of tamed Euler.

The finite-sample stress experiment does not constitute
a mathematical proof of moment divergence.

### Research Hypothesis Assessment

| Hypothesis | Assessment |
|---|---|
| First-order polynomial weak convergence | Supported |
| Conventional Monte Carlo noise-floor limitations | Supported |
| Variance reduction through coupling | Supported |
| Observable-dependent weak bias | Supported |
| Milstein coupled estimation advantage | Supported |
| Non-smooth observable convergence | Inconclusive |

### Research Relevance

The experiment distinguishes numerical approximation
accuracy from statistical estimation accuracy.

It demonstrates that a theoretically convergent
numerical method may appear not to converge when
Monte Carlo uncertainty dominates discretization bias.

Trajectory coupling provides an effective approach
to resolving this statistical limitation.

These observations are relevant to the numerical
evaluation of continuous-time stochastic models
of discrete stochastic optimization.

They do not independently establish the validity
of Brownian SDE models for neural network SGD.

### Methodological Limitations

- Convergence orders are estimated over finite grids.
- Bootstrap intervals quantify finite-grid estimator uncertainty.
- Pointwise intervals do not provide simultaneous coverage.
- Polynomial observables may be sensitive to rare trajectories.
- Zero observed indicator discordance does not establish zero bias.
- Variance reduction factors are not runtime speedups.
- Nonlinear stress tests do not establish moment divergence.
- Results are specific to the investigated benchmark equations.

Academic references and detailed mathematical
derivations are provided in the research notebook.

---

## Experiment 08: Multidimensional Stochastic Differential Equations

This experiment develops a mathematical and computational
framework for multidimensional stochastic differential
equations, correlated diffusion, numerical approximation,
stochastic stability, covariance estimation and Brownian
diffusion approximations of stochastic gradient descent.

[View Research Notebook](notebooks/08_multidimensional_sdes.ipynb)

### Mathematical and Computational Methods

- Multidimensional and correlated Brownian motion
- Positive semidefinite covariance matrix validation
- Cholesky and spectral covariance factorization
- Rank-deficient stochastic diffusion
- Matrix-valued quadratic covariation
- Multidimensional Ito formula and mixed derivatives
- Stochastic energy functionals and infinitesimal generators
- General vectorized Euler-Maruyama discretization
- Rectangular and state-dependent diffusion matrices
- Multivariate arithmetic and geometric Brownian motion
- Multivariate Ornstein-Uhlenbeck processes
- Van Loan exact Gaussian transition construction
- Continuous and discrete Lyapunov equations
- Commutative and noncommutative diffusion vector fields
- Lie bracket analysis and multidimensional Milstein
- Strong convergence using coupled Brownian trajectories
- Deterministic analytical weak convergence benchmarks
- Kronecker-product mean-square stability operators
- Nonnormal drift and transient stochastic amplification
- Effective-rank covariance estimation
- High-dimensional runtime and output storage benchmarking
- Brownian diffusion approximations of quadratic SGD
- Matched-covariance non-Gaussian noise experiments

### Experimental Configuration

| Parameter | Value |
|---|---:|
| Base random seed | 42 |
| Standard Brownian trajectories | 10,000 |
| Standard Brownian time steps | 256 |
| Strong convergence trajectories | 10,000 |
| Maximum convergence time steps | 1,024 |
| Noncommutative reference time steps | 4,096 |
| Independent radial diagnostic replications | 100 |
| Maximum investigated state dimension | 100 |
| Quadratic SGD state dimension | 5 |
| Non-Gaussian terminal samples per model | 20,000 |
| Research hypotheses | 6 |
| Populated notebook cells | 118 |

### Consolidated Convergence Results

| Research experiment | Observed exponent | Theoretical exponent |
|---|---:|---:|
| Quadratic covariation RMSE | 0.500789 | 0.5 |
| Euler-Maruyama strong convergence | 0.501622 | 0.5 |
| Commutative Milstein strong convergence | 0.996548 | 1.0 |
| Euler-Maruyama weak convergence | 0.997838 | 1.0 |
| Milstein weak convergence | 0.998200 | 1.0 |
| OU stationary covariance bias | 1.003666 | 1.0 |
| SGD absolute covariance bias | 2.005571 | 2.0 |
| SGD relative covariance bias | 1.005571 | 1.0 |
| SGD minibatch covariance scaling | -1.000000 | -1.0 |

The mean absolute exponent deviation is 0.002737.
The maximum absolute exponent deviation is 0.005571.

All nine fitted exponents differ from their theoretical
benchmarks by less than 0.56% in relative terms.

These quantities describe different mathematical
convergence and scaling relationships and should not
be interpreted as interchangeable numerical solver orders.

### Correlated and Rank-Deficient Brownian Diffusion

| Metric | Numerical result |
|---|---:|
| Independent terminal covariance relative error | 2.4282% |
| Correlated terminal covariance relative error | 1.7731% |
| Correlated increment covariance relative error | 0.04147% |
| Independent radial diagnostic rejection rate | 5/100 |
| Rank-deficient subspace constraint residual | 5.33e-15 |

The original radial distribution rejection is retained
and investigated through independent terminal-distribution
replications.

The observed rejection frequency is consistent with the
nominal significance level, although the replication
experiment does not independently validate the complete
Brownian path simulator.

### Multidimensional Ito Calculus

| Metric | Numerical result |
|---|---:|
| Quadratic covariation convergence order | 0.500789 |
| Convergence regression R-squared | 0.999927 |
| Discrete product identity residual | 1.07e-14 |
| Product approximation RMSE with Ito correction | 0.072810 |
| Product approximation RMSE without correction | 0.604010 |
| Uncorrected product bias | -0.599606 |
| Quadratic energy identity residual | 2.84e-14 |
| Infinitesimal generator | 4.64 |

The mixed Ito correction substantially reduces systematic
approximation error in nonlinear transformations of
correlated stochastic processes.

Exact discrete identities distinguish implementation
errors from stochastic integration approximation errors.

### Multidimensional Numerical Solvers

The notebook implements vectorized Euler-Maruyama and
commutative-noise Milstein solvers with rectangular
diffusion matrices and coupled Brownian increments.

The multidimensional Euler-Maruyama implementation
passes six notebook-level validation tests.

These tests are separate from the repository's existing
118 automated pytest tests.

The arithmetic Brownian motion benchmark produces a
maximum pathwise error of approximately 2.75e-14.

The correlated geometric Brownian motion benchmark
produces a terminal strong RMSE of approximately
0.016698 at 256 time steps.

The multidimensional solver implementations currently
reside within Notebook 08.

### Commutative versus Noncommutative Noise

| Method and diffusion structure | Observed strong order |
|---|---:|
| Euler-Maruyama, commutative GBM | 0.501622 |
| Milstein, commutative GBM | 0.996548 |
| Euler-Maruyama, noncommutative system | 0.506556 |
| Milstein without Levy area, noncommutative system | 0.501515 |

At 1,024 time steps, commutative Milstein achieves
approximately 62.04 times smaller terminal RMSE
than Euler-Maruyama in the investigated GBM system.

The noncommutative counterexample demonstrates that
omitting antisymmetric iterated stochastic integrals
can prevent the simplified Milstein method from
achieving strong order one.

The noncommutative reference integral is approximated
on a fine Brownian grid rather than sampled exactly.

### Multivariate Ornstein-Uhlenbeck Dynamics

| Metric | Numerical result |
|---|---:|
| Continuous Lyapunov residual | 4.079e-16 |
| Exact transition covariance agreement | 4.190e-17 |
| Stationary covariance relative error | 0.7897% |
| Stationary covariance condition number | 657.63 |
| Mahalanobis distribution KS p-value | 0.392929 |
| Invariant covariance bias order | 1.003666 |

Exact Gaussian transition simulation provides an
analytical benchmark for multidimensional linear SDEs.

The deterministic continuous and discrete Lyapunov
comparison isolates stationary discretization bias
from Monte Carlo sampling uncertainty.

### Numerical Stability and Nonnormality

| Metric | Numerical result |
|---|---:|
| Critical Euler-Maruyama time step | 1.504984 |
| Maximum nonnormal transient amplification | 5.0312x |
| Nonnormal stationary energy amplification | 45.44x |

Stable deterministic drift eigenvalues do not
guarantee mean-square stochastic stability.

Nonnormal drift operators can amplify transient
dynamics and stationary stochastic energy despite
unchanged eigenvalues.

Long-horizon multiplicative-noise Monte Carlo
experiments substantially underestimate some
analytical second moments.

Rare high-energy trajectories provide a plausible
explanation, but dedicated tail diagnostics are
required to establish the cause.

### Covariance Estimation and Effective Rank

For independent Gaussian observations with covariance
matrix Sigma, relative covariance RMSE depends on the
sample size and participation-ratio effective rank.

The following experiment uses 100-dimensional
Gaussian observations, 2,000 samples and 30
independent replications.

| Covariance profile | Effective rank | Empirical relative RMSE |
|---|---:|---:|
| Isotropic | 100.0000 | 22.4727% |
| Moderate spectral decay | 55.8717 | 16.8624% |
| Strong spectral decay | 10.0333 | 7.5198% |
| Exact rank 10 | 10.0000 | 7.5490% |
| Exact rank 1 | 1.0000 | 3.4632% |

The findings demonstrate that covariance estimation
accuracy depends on spectral structure as well as
ambient dimensionality under Gaussian sampling.

### High-Dimensional Computational Scalability

| Metric | Numerical result |
|---|---:|
| Maximum state dimension | 100 |
| Monte Carlo trajectories | 1,000 |
| Time steps | 128 |
| Runtime repetitions | 3 |
| Full trajectory output storage at dimension 100 | 98.42 MiB |
| Terminal-only output storage | 0.763 MiB |
| Output storage reduction factor | 129x |
| Output storage reduction | 99.2248% |

Low-rank diffusion and terminal-only simulation
reduce computational or storage requirements
in the investigated implementation.

Output array storage is not peak process memory.
Measured runtime exponents are descriptive and
do not establish universal computational complexity.

### Brownian SDE Approximations of SGD

For a quadratic objective with positive definite
Hessian H, constant per-example gradient covariance C,
learning rate eta and minibatch size B, discrete SGD
and its first-order Brownian diffusion approximation
generally have different stationary covariances.

The stationary covariance discrepancy is asymptotically
second-order in absolute terms and first-order in
relative terms with respect to the learning rate.

| Learning rate | Relative stationary covariance discrepancy |
|---:|---:|
| 0.001 | 0.0386% |
| 0.005 | 0.1940% |
| 0.010 | 0.3909% |
| 0.025 | 1.0008% |
| 0.050 | 2.0959% |
| 0.100 | 4.7645% |
| 0.150 | 8.9616% |
| 0.200 | 19.9879% |
| 0.240 | 109.4749% |

The discrete SGD stability boundary for the
investigated quadratic model is eta = 0.25.

The Brownian approximation error increases
substantially near this stability boundary.

Increasing batch size reduces absolute stochastic
variability according to inverse batch-size scaling,
but does not reduce the relative covariance
discrepancy under this constant-covariance model.

### Isotropic versus Anisotropic Gradient Noise

| Metric | Anisotropic model | Isotropic model |
|---|---:|---:|
| Gradient noise trace | 7.620000 | 7.620000 |
| Gradient noise effective rank | 1.984402 | 5.000000 |
| Stationary covariance effective rank | 1.786654 | 2.818182 |
| Stationary covariance condition number | 81.901145 | 16.000000 |

The trace-matched isotropic approximation produces
a relative stationary covariance error of 47.5836%.

Matching total gradient variance does not preserve
directional covariance information.

### Matched-Covariance Non-Gaussian SGD

The controlled experiment compares Gaussian,
standardized Student-t and Rademacher gradient
noise models with identical theoretical covariance.

| Noise distribution | Excess kurtosis | Probability beyond three standard deviations |
|---|---:|---:|
| Gaussian | 0.005625 | 0.245% |
| Student-t | 1.486531 | 0.695% |
| Rademacher | -0.522173 | 0.015% |
| Gaussian reference | 0 | 0.26998% |

The Gaussian reference diagnostics are not rejected
for Gaussian gradient noise.

Student-t and Rademacher gradient noise produce
statistically significant deviations after Holm
multiple-testing correction.

Matching the first two moments does not establish
distributional equivalence.

The reference Gaussian covariance corresponds to
discrete SGD, separating non-Gaussianity from
continuous-time covariance approximation error.

### Low-Rank Gradient Noise Propagation

| Gradient noise rank | Stationary covariance rank | Effective stationary rank |
|---:|---:|---:|
| 1 | 5 | 1.114815 |
| 2 | 5 | 1.669219 |
| 3 | 5 | 1.764621 |
| 5 | 5 | 1.786654 |

Coupled drift dynamics propagate stochastic variability
across state-space directions.

Rank-one gradient noise can generate full-rank
stationary covariance while retaining substantially
lower effective stochastic dimensionality.

### Research Hypothesis Assessment

| Hypothesis | Assessment |
|---|---|
| Brownian covariance structure | Empirically supported |
| Euler-Maruyama convergence | Empirically supported |
| Commutative Milstein convergence | Empirically supported |
| Multidimensional stochastic stability | Empirically supported |
| Computational scalability | Supported within tested configurations |
| Limitations of isotropic diffusion | Empirically supported |

### Research Relevance

The experiment distinguishes numerical discretization
error, covariance estimation uncertainty, diffusion
anisotropy, stochastic stability and distributional
approximation error.

The SGD experiments demonstrate that accurate matching
of the leading conditional drift and covariance does
not guarantee accurate finite-time or stationary
probability distributions.

The findings provide controlled mathematical benchmarks
for investigating the limits of Brownian SDE models
for stochastic gradient descent in deep neural networks.

### Methodological Limitations

- Numerical experiments do not constitute formal proofs.
- Strong convergence estimates use finite time grids.
- Weak convergence results concern selected analytical observables.
- Noncommutative reference integrals contain discretization error.
- A general Levy-area Milstein solver is not implemented.
- Statistical non-rejection does not establish distributional equality.
- Long-horizon moment estimates can be sensitive to rare trajectories.
- Runtime measurements depend on hardware and implementation.
- Output storage is not peak process memory.
- Scalability experiments are limited to 100 state dimensions.
- SGD experiments use synthetic quadratic optimization.
- Gradient noise is additive with constant covariance.
- Student-t and Rademacher noise are synthetic models.
- Actual neural network gradient noise is not evaluated.

Academic references and detailed mathematical derivations
are provided in the research notebook.

---

## Experiment 09: Lévy-Driven Stochastic Differential Equations

**Notebook:** [09_levy_driven_sdes.ipynb](notebooks/09_levy_driven_sdes.ipynb)

**Status:** Completed

This experiment extends classical Brownian stochastic
differential equations to discontinuous and heavy-tailed
stochastic systems driven by Lévy processes.

The investigation combines mathematical derivations,
exact grid-point simulation, numerical approximation,
distributional validation, fractional moment analysis
and applications to stochastic gradient descent.

### Mathematical and Computational Methods

- Lévy processes and their defining properties.
- Lévy–Khintchine representation.
- Lévy–Itô decomposition.
- Poisson and compensated Poisson processes.
- Compound Poisson processes with Gaussian jump sizes.
- Brownian jump-diffusion processes.
- Symmetric alpha-stable Lévy processes.
- Stable Lévy measures and jump activity.
- Characteristic function validation.
- Fractional absolute moments.
- Hill tail-index estimation.
- Empirical characteristic function parameter estimation.
- Small-jump truncation and Gaussian approximation.
- Itô calculus for discontinuous semimartingales.
- Exact compound Poisson-driven OU solutions.
- Fixed-grid and jump-adapted Euler methods.
- Exact stable-driven OU transitions.
- Coupled fractional strong convergence.
- Deterministic weak characteristic function convergence.
- Stationary distributions and numerical stability.
- Heavy-tailed stochastic gradient descent.
- Learning-rate-dependent stationary scaling.
- Repeated computational benchmarking.

### Experimental Configuration

| Parameter | Configuration |
|-----------|---------------|
| Base random seed | 42 |
| Standard time horizon | 1.0 |
| Stable parameters | 0.7, 1.0, 1.2, 1.5, 1.8, 2.0 |
| Primary SGD stability parameters | 1.2, 1.5, 1.8, 2.0 |
| Distribution validation samples | Up to 20,000 per configuration |
| Stable path validation | 5,000 trajectories per parameter |
| Stationary invariance validation | 10,000 observations per parameter |
| Compound Poisson convergence | 1,000 coupled trajectories |
| Fractional strong moment order | 0.25 |
| Stable OU quadrature orders | 64 and 128 |
| SGD comparison | 2,000 trajectories per parameter |
| Benchmark repetitions | 7 |
| Notebook cells | 96 |
| Internal numerical checks | 13 |

### Lévy Process Distributional Validation

Exact grid-point simulation was investigated for
Poisson, compound Poisson, Brownian jump-diffusion
and symmetric stable processes.

Empirical characteristic functions provided a unified
distributional validation framework without requiring
finite population variance.

The Gaussian and Cauchy special cases were additionally
examined using fully specified one-sample
Kolmogorov–Smirnov tests.

For the adopted stable characteristic function

$$
\phi_\alpha(u)=\exp(-|u|^\alpha),
$$

the Gaussian special case has variance 2 rather than 1.

The non-Gaussian stable cases have infinite population
variance, requiring alternative statistical diagnostics.

### Fractional Moments and Heavy-Tail Estimation

The experiments distinguish between:

- Finite population moments with finite estimator variance.
- Finite population moments with infinite estimator variance.
- Infinite population moments.

For non-Gaussian symmetric stable distributions,
positive absolute moments exist when

$$
0<p<\alpha.
$$

Conventional finite-variance Monte Carlo inference
additionally requires

$$
2p<\alpha.
$$

The Hill estimator exhibited sensitivity to the
selection of upper order statistics.

Empirical characteristic function regression produced
a maximum absolute stability parameter estimation
error of approximately 0.007984 across the tested
correctly specified stable distributions.

This comparison does not establish universal estimator
superiority or robustness under model misspecification.

### Small-Jump Truncation and Gaussian Approximation

The stable Lévy measure is

$$
\nu(dz)=C_\alpha |z|^{-1-\alpha}\,dz.
$$

For truncation threshold epsilon, the retained jump
intensity scales as

$$
\lambda_\varepsilon
=
O(\varepsilon^{-\alpha}).
$$

The deterministic characteristic exponent errors
satisfy the theoretical approximation orders

$$
E_{\mathrm{truncation}}
=
O(\varepsilon^{2-\alpha}),
$$

and

$$
E_{\mathrm{Gaussian}}
=
O(\varepsilon^{4-\alpha}).
$$

The numerical results closely reproduced these
theoretical exponents.

| Stability parameter | Observed truncation order | Theoretical order | Observed Gaussian order | Theoretical order |
|---------------------|---------------------------|-------------------|-------------------------|-------------------|
| 0.7 | 1.297929 | 1.3 | 3.298690 | 3.3 |
| 1.2 | 0.798499 | 0.8 | 2.798773 | 2.8 |
| 1.5 | 0.498950 | 0.5 | 2.498832 | 2.5 |
| 1.8 | 0.199523 | 0.2 | 2.198898 | 2.2 |

The maximum absolute order discrepancies were
approximately 0.002071 for truncation and 0.001310
for Gaussian-corrected approximation.

Gaussian correction substantially reduced empirical
characteristic function errors in the investigated
configurations.

These are characteristic exponent approximation
rates, not general SDE strong or weak convergence rates.

### Itô Calculus with Jumps

For a càdlàg semimartingale, the quadratic Itô
identity includes the discontinuous quadratic
variation contribution:

$$
X_t^2
=
X_0^2
+
2\int_0^t X_{s-}\,dX_s
+
[X]^c_t
+
\sum_{0<s\leq t}(\Delta X_s)^2.
$$

The identity was numerically validated across 5,000
compound Poisson trajectories.

| Metric | Numerical result |
|--------|------------------|
| Maximum absolute identity error | 5.684342e-14 |
| Number of simulated paths | 5,000 |

Omitting the jump correction produced a substantial
discrepancy, demonstrating its importance in
discontinuous stochastic calculus.

### Compound Poisson-Driven Ornstein–Uhlenbeck Dynamics

The linear additive jump-driven model is

$$
dX_t
=
\theta(\mu-X_{t-})\,dt
+
\sigma\,dJ_t.
$$

The exact analytical solution was used as the
reference for coupled numerical comparisons.

Both fixed-grid Euler and jump-adapted Euler
exhibited approximately first-order terminal
strong convergence.

| Method | Error metric | Observed convergence order |
|--------|--------------|----------------------------|
| Fixed-grid Euler | MAE | 1.004369 |
| Fixed-grid Euler | RMSE | 1.007702 |
| Jump-adapted Euler | MAE | 0.970118 |
| Jump-adapted Euler | RMSE | 0.968176 |

The jump-adapted method reduced terminal RMSE
across the tested resolutions but introduced
additional computational overhead.

The observed convergence orders apply to this
linear additive finite-activity benchmark.

### Symmetric Stable-Driven Ornstein–Uhlenbeck Dynamics

The stable-driven OU model is

$$
dX_t
=
\theta(\mu-X_{t-})\,dt
+
\sigma\,dL_t^{(\alpha)}.
$$

Its exact transition law permits grid-point
simulation without time-discretization bias.

The exact finite-time distribution has location

$$
m_t
=
\mu+(x_0-\mu)e^{-\theta t},
$$

and stable scale

$$
c_t
=
\sigma
\left(
\frac{1-e^{-\alpha\theta t}}
{\alpha\theta}
\right)^{1/\alpha}.
$$

### Fractional Strong and Weak Convergence

For infinite-variance noise, the fractional terminal
strong error is defined as

$$
e_p(h)
=
\left(
\mathbb{E}|X_T-X_T^{(h)}|^p
\right)^{1/p},
\qquad 0<p<\alpha.
$$

The exact and Euler terminal solutions were coupled
through the same underlying Lévy process.

For the centered initial condition, the coupled
error distribution is symmetric stable, with its
scale computed using deterministic quadrature.

This avoids incorrect coupling and fine-grid
reference-solution bias.

| Stability parameter | Fractional strong order | Weak CF order |
|---------------------|-------------------------|---------------|
| 2.0 | 1.014141 | 1.004357 |
| 1.8 | 1.014384 | 1.004428 |
| 1.5 | 1.014748 | 1.004063 |
| 1.2 | 1.015111 | 1.003709 |
| 1.0 | 1.015360 | 1.003891 |
| 0.7 | 1.015776 | 1.004903 |

Approximately first-order convergence was observed
under both selected error metrics.

The fractional strong error uses a moment order of
0.25 and is not an ordinary norm.

The weak convergence results concern characteristic
functions rather than arbitrary test functions.

### Stationary Distributions and Numerical Stability

For positive mean reversion, the stable-driven
OU process admits a stationary stable distribution
with scale

$$
c_\infty
=
\sigma(\alpha\theta)^{-1/\alpha}.
$$

The Euler recursion is distributionally stable when

$$
|1-\theta h|<1.
$$

Numerical experiments illustrated stable contraction,
oscillatory contraction, the critical stability
boundary and unstable amplification.

For non-Gaussian stable models, stationary
distributions retain infinite variance despite
mean reversion.

For the Cauchy case, the Euler scheme reproduces
the exact stationary marginal scale whenever

$$
0<\theta h\leq1.
$$

Exact stationary marginal agreement does not imply
exact transient dynamics or temporal dependence.

### Gaussian versus Stable-Driven SGD

A scalar quadratic stochastic optimization model
was investigated under additive symmetric
stable gradient noise.

Gradient noise distributions were matched by
theoretical interquartile range rather than variance.

| Stability parameter | Median terminal distance | 95% terminal distance | 99% terminal distance |
|---------------------|--------------------------|-----------------------|-----------------------|
| 2.0 | 0.024396 | 0.070260 | 0.089262 |
| 1.8 | 0.030039 | 0.102542 | 0.203980 |
| 1.5 | 0.050829 | 0.243820 | 0.725123 |
| 1.2 | 0.110062 | 0.836344 | 3.423179 |

Equal central noise dispersion did not produce
equivalent optimization trajectories or
extreme-event probabilities.

The experiment does not establish that heavy-tailed
SGD is universally inferior or superior to
Gaussian-noise SGD.

The quadratic benchmark contains a single global
minimum and cannot evaluate basin escape or
generalization performance.

### Learning-Rate Scaling

For the quadratic SGD recursion with additive
symmetric stable gradient noise, the continuous-time
approximation is

$$
dX_t
=
-\kappa(X_t-x^\ast)\,dt
+
s\eta^{1-1/\alpha}\,dL_t^{(\alpha)}.
$$

The stationary scale satisfies

$$
c_{\mathrm{SGD}}(\eta)
=
O(\eta^{1-1/\alpha}).
$$

The numerical results closely reproduced the
theoretical learning-rate scaling exponents.

| Stability parameter | Observed exponent | Theoretical exponent |
|---------------------|-------------------|----------------------|
| 2.0 | 0.500897 | 0.500000 |
| 1.8 | 0.445242 | 0.444444 |
| 1.5 | 0.333931 | 0.333333 |
| 1.2 | 0.166966 | 0.166667 |

The maximum absolute exponent error was
approximately 0.000897.

Heavier-tailed stable models exhibit slower
asymptotic reduction in stationary dispersion
as the learning rate decreases.

### Coupled SGD–SDE Strong Approximation

For the centered quadratic benchmark and a common
Lévy-process coupling, the fractional strong
approximation error satisfies

$$
e_p(\eta)
=
O(\eta^{2-1/\alpha}).
$$

| Stability parameter | Observed order | Theoretical order |
|---------------------|----------------|-------------------|
| 2.0 | 1.511644 | 1.500000 |
| 1.8 | 1.456283 | 1.444444 |
| 1.5 | 1.345463 | 1.333333 |
| 1.2 | 1.179086 | 1.166667 |

The maximum absolute order discrepancy was
approximately 0.012419.

The additional learning-rate factor arises from
the learning-rate dependence of the stochastic
coefficient.

This is not a universal strong convergence rate
for general SGD or nonlinear Lévy-driven SDEs.

### Consolidated Numerical Results

| Research component | Maximum numerical error |
|--------------------|-------------------------|
| Compound Poisson strong convergence order | 0.03182449 |
| Stable OU fractional strong convergence order | 0.01577597 |
| Stable OU weak CF convergence order | 0.00490326 |
| Jump truncation exponent order | 0.00207082 |
| Gaussian correction exponent order | 0.00130966 |
| Itô jump identity | 5.684342e-14 |
| ECF stability parameter estimation | 0.00798372 |
| Stationary learning-rate exponent | 0.00089660 |
| Centered SGD–SDE approximation order | 0.01241922 |

Convergence order errors are measured relative to
the analytical reference exponents.

### Computational Performance

Repeated computational benchmarking used seven
repetitions per method, including warm-up and
randomized execution order.

The experiments considered:

- Exact stable OU trajectory simulation.
- Euler stable OU trajectory simulation.
- Direct stable terminal sampling.
- Truncated stable terminal sampling.
- Gaussian-corrected terminal sampling.

Full trajectory simulation and terminal-only
sampling were treated as different computational
tasks.

Runtime measurements are implementation-specific
and do not establish universal computational
complexity guarantees.

### Numerical Validation and Reproducibility

| Validation component | Result |
|----------------------|--------|
| Notebook schema validation | Passed |
| Clean-kernel execution | Passed |
| Total populated cells | 96 |
| Code cells | 64 |
| Markdown cells | 32 |
| Execution errors | 0 |
| Unexecuted populated code cells | 0 |
| Internal numerical checks | 13/13 passed |
| Existing repository regression tests | 118/118 passed |

The notebook records the random seed, software
versions, hardware architecture and Git revision.

Lévy-specific simulation functions are implemented
within Notebook 09. The existing repository test
suite provides regression coverage for previously
implemented reusable scientific computing modules.

### Research Relevance

This experiment directly supports the investigation
of the limitations of Brownian SDE models for SGD
in deep neural networks.

It provides a controlled mathematical framework
for studying discontinuous stochastic dynamics,
heavy-tailed gradient noise, fractional convergence
and learning-rate-dependent stochastic scaling.

The results demonstrate the mathematical viability
of Lévy-driven stochastic optimization under
specified modeling assumptions.

They do not establish that actual neural network
gradient noise follows an alpha-stable distribution.

### Methodological Limitations

- Numerical experiments do not constitute formal proofs.
- The principal SDE models are scalar, linear and additive.
- General nonlinear and multiplicative Lévy SDEs are not investigated.
- Marginal validation does not establish complete joint laws.
- Non-Gaussian stable distributions have infinite variance.
- Fractional moment estimators require appropriate moment conditions.
- Hill estimates depend on threshold selection.
- ECF parameter estimation assumes a stable model.
- Quadrature comparisons are not certified error bounds.
- Convergence slopes may contain pre-asymptotic effects.
- Gaussian small-jump correction is an approximation.
- Stationary marginal agreement does not imply exact temporal dynamics.
- SGD experiments use synthetic additive gradient noise.
- IQR matching does not imply equal variance or identical tail behavior.
- Actual neural network gradient noise is not evaluated.
- Runtime measurements depend on hardware and implementation.
- Existing repository tests are not dedicated unit tests for every Lévy function.

### References

- Applebaum, D. (2009). *Lévy Processes and Stochastic Calculus*. Cambridge University Press.
- Sato, K. (1999). *Lévy Processes and Infinitely Divisible Distributions*. Cambridge University Press.
- Samorodnitsky, G., and Taqqu, M. S. (1994). *Stable Non-Gaussian Random Processes*. Chapman & Hall.
- Asmussen, S., and Rosiński, J. (2001). Approximations of small jumps of Lévy processes with a view towards simulation. *Journal of Applied Probability*, 38(2), 482–493.
- Jacod, J. (2004). [The Euler scheme for Lévy driven stochastic differential equations: Limit theorems](https://arxiv.org/abs/math/0410118).
- Fournier, N. (2011). [Simulation and approximation of Lévy-driven stochastic differential equations](https://www.numdam.org/articles/10.1051/ps/2009017/).
- Şimşekli, U., Sagun, L., and Gürbüzbalaban, M. (2019). [A Tail-Index Analysis of Stochastic Gradient Noise in Deep Neural Networks](https://proceedings.mlr.press/v97/simsekli19a.html).
- Gürbüzbalaban, M., Şimşekli, U., and Zhu, L. (2021). [The Heavy-Tail Phenomenon in SGD](https://proceedings.mlr.press/v139/gurbuzbalaban21a.html).

Additional references and detailed mathematical
derivations are provided in the research notebook.

---

## Research Roadmap

### Brownian Motion

- [x] Gaussian marginal distributions
- [x] Independent increments
- [x] Stationary increments
- [x] Covariance structure
- [x] Self-similarity
- [x] Hurst exponent
- [x] Quadratic variation
- [x] Total variation
- [x] Martingale properties
- [x] Reflection principle
- [x] First-passage times
- [x] Brownian bridges
- [x] Multidimensional Brownian motion
- [x] Matrix-valued quadratic variation

### Stochastic Integration

- [x] Construction of the Itô integral
- [x] Deterministic integrands
- [x] Adapted stochastic integrands
- [x] Itô isometry
- [x] Cross-isometry
- [x] Martingale properties
- [x] Strong convergence analysis
- [x] Non-Gaussian stochastic integrals
- [x] Itô-Stratonovich comparison
- [x] Anticipative counterexamples
- [x] Multidimensional stochastic integration
- [x] Matrix-valued covariance analysis

### Stochastic Calculus

- [x] Itô's formula
- [x] Stochastic calculus
- [x] Itô–Stratonovich comparison

### Numerical Stochastic Differential Equations

- [x] Exact SDE solutions
- [x] Arithmetic and geometric Brownian motion
- [x] Ornstein–Uhlenbeck dynamics
- [x] Stationarity, autocorrelation and ergodicity
- [x] Brownian bridge covariance validation
- [x] Time-dependent linear SDEs
- [x] Scalar Gaussian SGD–OU approximation benchmark
- [x] Euler–Maruyama method
- [x] Milstein method
- [x] Strong convergence (scalar GBM and OU benchmarks)
- [x] Weak convergence (GBM polynomial moments)
- [x] Mean-square stability (scalar linear test equation)
- [x] Additive-noise equivalence
- [x] Accuracy–cost benchmarking
- [x] Standardized numerical solver APIs
- [x] Shared numerical input validation
- [x] Dedicated Euler–Maruyama automated tests
- [x] Dedicated Milstein automated tests
- [x] Full 118-test regression validation
- [x] Clean-kernel validation of Notebooks 05 and 06
- [x] Dedicated strong and weak convergence study (Notebook 07)
- [x] Trajectory-level bootstrap uncertainty analysis
- [x] Analytical polynomial weak bias benchmarks
- [x] Conventional versus coupled Monte Carlo estimation
- [x] Observable-dependent variance reduction
- [x] Monte Carlo noise-floor analysis
- [x] Independent-pilot control variate estimation
- [x] Nonlinear SDE instability and tamed Euler stress tests
- [x] Multidimensional SDEs
- [x] Correlated and rank-deficient Brownian diffusion
- [x] Multidimensional Ito calculus and quadratic covariation
- [x] General multidimensional Euler-Maruyama solver
- [x] Rectangular and state-dependent diffusion matrices
- [x] Multivariate Ornstein-Uhlenbeck processes
- [x] Van Loan exact Gaussian transitions
- [x] Continuous and discrete Lyapunov equations
- [x] Commutative multidimensional Milstein method
- [x] Noncommutative noise counterexample
- [x] Multidimensional strong and weak convergence
- [x] Multidimensional mean-square stability
- [x] Nonnormal stochastic amplification
- [x] Effective-rank covariance estimation
- [x] High-dimensional computational scalability
- [x] Multidimensional quadratic SGD diffusion benchmark
- [x] Isotropic versus anisotropic gradient covariance
- [x] Matched-covariance non-Gaussian SGD experiments
- [x] Low-rank gradient noise propagation

### Non-Gaussian Stochastic Models

- [x] Lévy processes
- [x] Lévy–Khintchine representation
- [x] Lévy–Itô decomposition
- [x] Poisson and compensated Poisson processes
- [x] Compound Poisson processes
- [x] Brownian jump-diffusion processes
- [x] Alpha-stable processes
- [x] Fractional absolute moment analysis
- [x] Heavy-tail and extreme-event analysis
- [x] Hill tail-index estimation
- [x] Characteristic function parameter estimation
- [x] Stable jump truncation
- [x] Gaussian small-jump approximation
- [x] Characteristic exponent convergence
- [x] Itô calculus with jumps
- [x] Jump-driven stochastic equations
- [x] Exact compound Poisson-driven OU solutions
- [x] Fixed-grid Euler approximation for additive jump models
- [x] Jump-adapted Euler approximation
- [x] Compound Poisson strong convergence
- [x] Exact stable-driven OU transitions
- [x] Fractional strong convergence under stable noise
- [x] Deterministic weak characteristic function convergence
- [x] Stable stationary distributions
- [x] Stationary Euler bias
- [x] Numerical stability under stable noise
- [x] Brownian versus Lévy approximations in scalar quadratic SGD
- [x] IQR-matched Gaussian and stable gradient noise
- [x] Learning-rate-dependent stationary scaling
- [x] Coupled fractional SGD–SDE approximation
- [x] Repeated Lévy simulation benchmarks
- [x] Notebook 09 numerical acceptance checks
- [x] Notebook 09 clean-kernel validation
- [ ] General nonlinear Lévy-driven SDEs
- [ ] Multiplicative and state-dependent Lévy noise
- [ ] Multidimensional Lévy-driven stochastic systems
- [ ] Non-Gaussian and high-dimensional stochastic gradient dynamics
- [ ] Empirical neural network gradient noise validation
- [ ] Dedicated reusable Lévy simulation modules and unit tests

## Limitations

- Numerical experiments do not constitute formal proofs.
- Monte Carlo estimates contain sampling uncertainty.
- Numerical approximations and quadrature may introduce discretization bias; exact transitions preserve grid-point laws up to floating-point error.
- Marginal goodness-of-fit tests do not establish the full joint law of a process.
- The scalar and multidimensional finite-variance SGD benchmarks assume quadratic loss and independent additive gradient noise with constant covariance.
- Notebook 09 additionally considers independent additive symmetric stable gradient noise, for which covariance need not exist.
- The fitted stationary Wasserstein exponent uses analytical variances, not an independent Monte Carlo convergence estimate.
- Pointwise confidence intervals are not simultaneous intervals.
- Convergence regressions are descriptive.
- Notebook 08 supports positive semidefinite and rank-deficient covariance through spectral factorization.
- Empirical neural network gradient noise is not yet investigated.
- Scalar and commutative multidimensional Milstein results do not establish convergence for general noncommutative noise.
- Runtime measurements and empirical accuracy targets depend on hardware, implementation and the tested resolutions.

- The noncommutative stochastic integral benchmark uses a fine-grid reference rather than exact Levy area simulation.
- High-dimensional scalability experiments are limited to 100 state dimensions.
- Matched-covariance Student-t and Rademacher gradient noise experiments use synthetic noise models.
- Output storage measurements do not represent peak process memory.

- The Lévy-driven SDE convergence experiments are restricted primarily to scalar linear additive-noise models.
- Characteristic exponent convergence rates do not establish general strong or weak SDE convergence rates.
- Non-Gaussian stable noise requires moment-aware statistical validation.
- Stable stationary marginal agreement does not establish exact temporal dynamics.
- The centered SGD–SDE fractional convergence rates depend on the quadratic model and learning-rate-dependent noise coefficient.
- Lévy-specific simulation functions remain notebook-local; the existing repository unit tests do not provide dedicated coverage for all such functions.

## Research Status

Notebooks 01–09: completed experimental work.

Notebook 09 has passed clean-kernel execution, with
96 populated cells, zero execution errors and all
13 internal numerical validation checks successful.

The existing repository regression suite continues
to pass all 118 tests.

Next research objective: Notebook 10 — SDE Approximations of SGD.

Subsequent research will investigate the relationship
between discrete stochastic gradient algorithms and
continuous-time stochastic models, including Brownian
and non-Gaussian approximations, learning-rate scaling,
gradient noise structure and the limitations of
diffusion-based stochastic optimization models.

The repository represents an ongoing independent
computational investigation of established mathematical
results in stochastic analysis, stochastic differential
equations and scientific computing.

## License

MIT License.
