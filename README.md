

# Stochastic-Differential-Equations-Lab
Mathematical and computational investigation of stochastic differential equations, stochastic calculus, numerical approximation methods, convergence analysis and Brownian and Lévy-driven stochastic processes.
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
| 03 | [Itô's Formula and Stochastic Calculus](notebooks/03%20%E2%80%94%20It%C3%B4%27s%20Formula%20and%20Stochastic%20Calculus.ipynb) | Completed |
| 04 | Classical SDEs and Exact Solutions | Planned |
| 05 | Euler–Maruyama Method | Planned |
| 06 | Milstein Method | Planned |
| 07 | Strong and Weak Convergence | Planned |
| 08 | Multidimensional SDEs | Planned |
| 09 | Lévy-Driven SDEs | Planned |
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

Additional numerical integration and SDE solvers
will be developed in subsequent experiments.

## Automated Testing

The simulation modules include automated tests for:

- Output dimensions.
- Initial and terminal conditions.
- Time-grid construction.
- Reproducibility.
- Input validation.
- Covariance matrix validity.
- Brownian bridge variance.
- Statistical covariance recovery.

Run the test suite:

```bash
python -m pytest tests/ -v
```

## Repository Structure

```text
Stochastic-Differential-Equations-Lab/
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── processes.py
│   ├── integrators.py
│   ├── solvers.py
│   └── metrics.py
├── tests/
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

The current experiments investigate established
mathematical models rather than empirical neural
network gradient noise.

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

### Stochastic Calculus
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
- [ ] Itô stochastic integration
- [ ] Itô isometry
- [ ] Adapted stochastic integrands
- [ ] Itô's formula
- [ ] Stratonovich integration

### Numerical Stochastic Differential Equations

- [ ] Exact SDE solutions
- [ ] Euler–Maruyama method
- [ ] Milstein method
- [ ] Strong convergence
- [ ] Weak convergence
- [ ] Numerical stability
- [ ] Multidimensional SDEs

### Non-Gaussian Stochastic Models

- [ ] Lévy processes
- [ ] Alpha-stable processes
- [ ] Jump-driven stochastic equations
- [ ] Brownian versus Lévy approximations
- [ ] Stochastic gradient dynamics

## Limitations

- Numerical experiments do not constitute formal proofs.
- Monte Carlo estimates contain sampling uncertainty.
- Finite observation grids introduce discretization bias.
- Pointwise confidence intervals are not simultaneous intervals.
- Convergence regressions are descriptive.
- Correlated Brownian simulations assume positive-definite covariance.
- Empirical neural network gradient noise is not yet investigated.

## Research Status

Ongoing independent computational investigation of established
mathematical results in stochastic analysis, stochastic differential
equations and scientific computing.

## License

MIT License.
