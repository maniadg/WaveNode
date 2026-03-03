# WaveNode — 2D Isotropic Quantum Harmonic Oscillator Visualiser

Real-time interactive visualiser for time-dependent superpositions of eigenstates of the **2D isotropic quantum harmonic oscillator**. Renders the Born density |ψ|², draws iso-probability contours, and detects **quantised phase vortices** via discrete winding number.

|   |  |
| ------------- | ------------- |
| ![WaveNode — superposition state](assets/wavenode_preview.png) |  ![WaveNode — superposition state](assets/wavenode_preview_spider.png)
---

## Contents

- [Quick start](#quick-start)
- [Mathematical model](#mathematical-model)
- [Node detection](#node-detection)
- [Interface](#interface)
- [Saving and loading states](#saving-and-loading-states)
- [Verification against Mathematica](#verification-against-mathematica)
- [Notes and limitations](#notes-and-limitations)

---

## Quick start

### Requirements

- Julia ≥ 1.12 — download from [julialang.org](https://julialang.org/downloads/)
- A working OpenGL driver (standard on any modern machine)

> **Windows:** tick *"Add Julia to PATH"* during installation so your terminal can find it.

### Install dependencies (once only)

Open a terminal, `cd` into the `WaveNode` folder, and launch Julia:

```bash
cd WaveNode
julia --project=.
```

You will see the Julia prompt (`julia>`). Run the following three commands in order:

```julia
using Pkg
Pkg.activate(".")      # point Julia at this folder's environment
Pkg.resolve()          # verify the dependency graph matches Project.toml
Pkg.instantiate()      # download and install GLMakie and StatsBase
```

This takes a few minutes the first time. When it finishes, exit the REPL:

```julia
exit()
```

### Run

From the same `WaveNode` folder:

```bash
julia --project=. wavenode.jl
```

The window opens after a brief JIT warm-up. The animation starts immediately. You must always run this command from inside the `WaveNode` folder — `--project=.` tells Julia to use the environment in the current directory.

### REPL / testing use

```bash
julia --project=.
```

```julia
include("wavenode.jl")       # loads all functions without launching the UI
fig = run_wavenode()
screen = display(GLMakie.Screen(), fig)
wait(screen)
```

---

## Mathematical model

Dimensionless units: ℏ = m = ω = 1. Hamiltonian:

$$H = -\tfrac{1}{2}\nabla^2 + \tfrac{1}{2}(x^2 + y^2)$$

### Angular basis eigenstates

$$\chi_{n_d,n_g}(\eta,\varphi) = e^{i(n_d - n_g)\varphi}\; f_{n_d,n_g}(\eta)\; \chi_{00}(\eta), \qquad \eta = \sqrt{x^2+y^2}$$

Ground-state envelope:

$$\chi_{00}(\eta) = \frac{1}{\sqrt{\pi}}\,e^{-\eta^2/2}$$

Radial factor:

$$f_{n_d,n_g}(\eta) = (-1)^k \sqrt{\frac{k!}{(k+m)!}}\;\eta^m\;L_k^{m}(\eta^2), \qquad k = \min(n_d,n_g),\quad m = |n_d - n_g|$$

Energy eigenvalues: $E_{n_d,n_g} = n_d + n_g + 1$.

### Time evolution

$$\psi(\mathbf{r};\,T) = \sum_{n_d,n_g} C_{n_d,n_g}\;e^{-i(n_d+n_g+1)T}\;\chi_{n_d,n_g}(\mathbf{r})$$

Since all $E \in \mathbb{Z}$, the state is **exactly periodic with period $2\pi$** — this is physics, not a numerical approximation.

Coefficients are complex: $C = a\,e^{i\varphi}$. In the UI, **Amplitude** = $a$ and **Phase** = $\varphi$ in degrees.

---

## Node detection

Nodes (phase vortices) are located by computing the discrete winding number on each grid plaquette:

$$w = \sum_{\text{loop}} \Delta\theta, \qquad q = \left\lfloor\frac{w}{2\pi} + \frac{1}{2}\right\rfloor$$

where each $\Delta\theta$ is the wrapped phase difference between adjacent corners. A non-zero integer $q$ signals a quantised vortex. Red markers indicate $q = +1$, blue markers $q = -1$. Node locations are accurate to one grid cell (~0.05 oscillator lengths at default resolution).

---

## Interface

### Central plot

| Element | Meaning |
|---|---|
| Heatmap | Born density $\|\psi\|^2$ |
| White contours | Iso-probability lines |
| Red dots | Phase vortex, charge $q = +1$ |
| Blue dots | Phase vortex, charge $q = -1$ |
| Bottom bar | Progress through the current $2\pi$ period |

### Left panel — Playback and random states

| Control | Effect |
|---|---|
| Pause / Play | Freeze or resume time evolution |
| Reset time → 0 | Return to start of period |
| Speed | Time increment per frame (default ≈ 800 frames/period) |
| Max energy | Truncation level $n_\text{max}$: only states with $n_d + n_g \leq n_\text{max}$ are included |
| Terms | Number of eigenstates in the superposition |
| Seed | Integer seed for reproducible random states |
| ↺ Reset State | Regenerate from current seed/terms/n_max |
| Randomise everything | Randomise all three simultaneously |

### Right panel — Manual state and save/load

Enter quantum numbers $n_d$, $n_g$, an amplitude, and a phase (degrees), then click **+ Add |nd,ng⟩**. The coefficient vector is automatically renormalised after each addition.

---

## Saving and loading states

States persist between sessions in `wavenode_states.txt`. A curated set (including `banger`, `swirl`, `pulse`, and others) is included.

File format:

```
STATE:<name>
NMAX:<nmax>
TERM:<nd>,<ng>,<amplitude>,<phase_degrees>
...
END
```

---

## Verification against Mathematica

The analytic basis was cross-checked against an independent Mathematica implementation (`verify_wavenode.wl`). The pointwise test evaluates the same two-term superposition at a specific $(x, y, T)$ in both environments.

### Convention note

Both implementations use $\varphi = \text{atan2}(y,x)$:

| Environment | Expression |
|---|---|
| Julia | `atan(y, x)` |
| Mathematica | `ArcTan[x, y]` |

These are identical — both equal the angle of $x + iy$.

### Running the check

```bash
julia --project=. verify.jl
```

### Result

Test point: $x = 0.7$, $y = -0.4$, $T = 1.2$, superposition $|2,1\rangle + |1,0\rangle$ (raw coefficients):

| | $\psi(x,y;T)$ |
|---|---|
| Julia | $-0.499444 - 0.330235\,i$ |
| Mathematica | $-0.499444 - 0.330235\,i$ |

Agreement to all printed digits — the angular basis, Laguerre recurrence, and time-phase conventions are verified correct.

---

## Notes and limitations

- Node positions have grid-cell resolution (~0.05 oscillator lengths at N_grid = 300).
- Very high $n_\text{max}$ may require a larger spatial window; the default is sized for $n_\text{max} \leq 8$.
- GLMakie performance depends on GPU driver quality. On WSL or X-forwarding, rendering may be slower.
- The colorbar scale uses an asymmetric EMA: it rises rapidly to new peaks and decays over ~2000 frames, keeping frames within a single state visually comparable.

---
- Underwood (2018), [arXiv:1705.06757](https://arxiv.org/abs/1705.06757) was used as reference material throughout development.