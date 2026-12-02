# Cost of the OBC ΓI pole search at L=26 and L=28

The target is the closest pole with nonzero coupling to the original \(\Gamma_I\) in the unnormalized Surace Eq. (12) series for \(H_0+\lambda V_2\). The PXP amplitude is one, the PXPZ operator is raw, and the open-chain inversion sector has \(I=-(-1)^{L/2}\). The active-pole check uses a single numerical factorization of \(M_0=A_0A_0^\mathsf T\) and sparse actions of \(T=M_0^{-1}BA_0^\mathsf T\) and \(T^\mathsf T\). Peak validation at nonzero \(\lambda\) is a separate calculation. The base \(M_0\) is positive definite at full row rank, so the fixed-\(\lambda=0\) solve can use sparse Cholesky in place of the nonsymmetric pencil LU in the existing peak-validation driver.

| \(L\) | Inversion | \(D\) | Chiral imbalance \(\nu\) | Reduced dimension | Dense reduced float64 matrix |
|---:|:---:|---:|---:|---:|---:|
| 22 | even | 23,256 | 72 | 11,592 | 1.00 GiB |
| 24 | odd | 60,580 | 116 | 30,232 | 6.81 GiB |
| 26 | even | 159,094 | 188 | 79,453 | 47.03 GiB |
| 28 | odd | 415,715 | 305 | 207,705 | 321.43 GiB |

The OBC count is \(F_{L+2}\) and the reflection fixed-point count for even \(L\) is \(F_{L/2+1}\). The chiral trace in the full basis satisfies \(q(L)=q(L-1)-q(L-2)\), \(q(0)=1,q(1)=0\). Its trace in inversion \(I\) is \([q(L)+I F_{L/2+1}]/2\), since reflection-fixed configurations at even \(L\) have even excitation count. This independently reproduces the explicitly enumerated dimensions and imbalances through \(L=26\), and supplies the \(L=28\) count. The reduced dimension is the dimension of the smaller chiral block.

## Measurements and extrapolation

The symbolic preflight used the existing constrained-basis builder and oneMKL PARDISO phase 11, with eight CPU threads. PARDISO was initialized with its standard options for matrix types 2 and 11, with factor nonzero and operation reporting enabled. In-core solver memory is the reported maximum of symbolic peak and permanent symbolic memory plus numerical-factor memory. The estimate excludes the Python process, sparse input arrays, and Arnoldi workspace. [Intel oneMKL PARDISO parameters](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/pardiso-iparm-parameter.html)

| \(L\) | Solver | Factor nonzeros | Factor work | Internal peak forecast |
|---:|:---|---:|---:|---:|
| 20 | Cholesky | 4,725,636 | \(6.61\times10^9\) operations | 0.064 GiB |
| 22 | Cholesky | 31,142,059 | \(1.11\times10^{11}\) operations | 0.329 GiB |
| 24 | Cholesky | 193,524,030 | \(1.62\times10^{12}\) operations | 1.793 GiB |
| 24 | LU on the pencil union pattern | 391,934,558 | \(3.34\times10^{12}\) operations | 3.387 GiB |
| 26 | Cholesky, 32-bit sparse indices | 1,324,575,049 | \(2.93\times10^{13}\) operations | 10.807 GiB |

The \(L=26\) 64-bit symbolic call returned allocator error \(-2\) at about 2.6 GiB available system commit before launching. The 32-bit-index symbolic call succeeded in 3.19 s. It reported 1.295 GiB symbolic peak, 0.653 GiB permanent memory, and 10.807 GiB total solver forecast. The file does not report an actual \(L=26\) numerical factorization or an \(L=28\) symbolic factorization.

The measured \(L=22\) Cholesky numeric factor took 1.144 s and the two Arnoldi searches took 3.616 s with \(k=20\) and tolerance \(5\times10^{-12}\). The 204 triangular solves in that stage took 3.357 s. The nearest pole was \(-0.003741205246074203\), with a relative right-eigenvector residual \(7.6\times10^{-14}\) and nonzero left-vector overlap with the source. It agrees with the previous LU pole calculation. The measured \(L=24\) LU run took 122.14 s including the base factorization, left and right Arnoldi searches, and two additional numerical factorizations to check real-axis peaks. [Existing pole study](2026-12-01-surace-gamma-i-spike-scaling.md)

Scaling the \(L=22\) factor time by the symbolic operation count and the Arnoldi time by factor nonzeros gives a central estimate of 7.6 minutes at \(L=26\). Extrapolating the observed \(L=24\) to \(26\) growth (6.84 times factor nonzeros and 18.1 times factor work) gives about 65–75 GiB in solver storage and a central time of 1.8 hours at \(L=28\). The latter estimate requires 64-bit sparse indexing. The following planning ranges include process overhead and uncertainty from factor ordering, memory bandwidth, and the number of Arnoldi steps. They assume in-core solves and CPU throughput comparable to the measured eight-thread run.

| \(L\) | Cholesky process memory | Cholesky pole search | Suggested node allocation |
|---:|---:|---:|---:|
| 26 | about 12–16 GiB | 6–15 min | 24–32 GiB |
| 28 | about 70–100 GiB | 1.5–3 h | 128 GiB |

Using the existing LU approach for the base matrix would roughly double factor memory based on the \(L=24\) comparison. Allow about 22–30 GiB at \(L=26\) and 125–200 GiB at \(L=28\), with rough search times of 10–25 minutes and 2–5 hours, respectively. A grid or extra peak validation requires additional numeric factorizations and is outside those times. Closely packed poles or unusually small source residues can require more eigenpairs and checks.

The preflight was run as a temporary stdin program via \(\texttt{conda run --no-capture-output -n quspin python -}\). The interpreter was \(\texttt{D:/Miniconda/envs/quspin/python.exe}\), Python 3.12.7, imported QuSpin 0.3.7, NumPy 2.0.1, SciPy 1.16.0, and Matplotlib 3.10.0. No production run or cache change applies. Disposition is accept with follow-up for resource planning. The \(L=28\) fill and both target wall times remain extrapolations.

## Projected-state entropy sweep

For the normalized projection of the original scar onto the current zero space, form \(A_\lambda=A_0+\lambda B\). The existing direct method factors \(A_\lambda A_\lambda^\mathsf T\) and solves against \(A_\lambda\Gamma_I\) to compute the orthogonal projection. Half-chain entropy in nats then uses the singular values of the projected state's coefficient matrix. One numerical factorization is required at each coupling. The reference vectors and the optional tangent solve at the same coupling can use that same factor.

The completed \(L=24\) projected stage took \(2319.287-1542.312=776.975\) s over 45 signed couplings through \(|\lambda|=0.49\), or 17.27 s per coupling on average. This stage included entropy, susceptibility, and eight random zero-mode references. Its timing excludes the Eq. (12) stage. Scaling this baseline by the measured Cholesky operation growth of 18.09 from \(L=24\) to \(26\), and applying that growth a second time for \(L=28\), gives central estimates of 5.2 and 94 minutes per coupling on a comparable eight-thread CPU. The entropy-only workload has fewer solves, with the same main factorization cost. [Smooth response run](2026-12-01-surace-gamma-i-smooth-response.md)

At \(L=26\) with even inversion, each allowed flip retains a positive amplitude for \(|\lambda|<0.5\). The even-inversion basis is built with positive orbit coefficients, so \(A_\lambda\) and its Gram matrix retain their sparsity patterns on this interval. This connects the measured base Cholesky fill forecast to the sweep. At \(L=28\) with odd inversion, cancellations can depend on \(\lambda\). The resource forecast is less certain there. These estimates assume the current in-memory direct method and runs with one coupling in memory per worker.

| \(L\) | Process RAM | Planned allocation per worker | Time per coupling | Serial time for 45 couplings |
|---:|---:|---:|---:|---:|
| 26 | 12–16 GiB | 24–32 GiB | 4–9 min | 3–7 h |
| 28 | 70–100 GiB | 128 GiB | 1–3 h | about 2–6 days |

The half-chain coefficient matrices are only \(610\times610\) and \(987\times987\) for the two sizes. Factor storage sets the memory requirement. Couplings can be run independently, with the corresponding RAM allocation required for each concurrent worker. No new numerical factorization or entropy sweep was run for this estimate.
