# P-Bit Ising Array Factorization Engine

I, Darío Clavijo can only take credit for prompting several LLMs to make this piece of work.

An interactive browser-based simulator for exploring probabilistic-bit (p-bit) networks applied to integer factorization using an Ising-inspired optimization process.

The application combines stochastic optimization, configurable network topologies, error-correction strategies, and multiple real-time visualizations that expose different representations of the evolving p-bit state.

> **Disclaimer**
>
> This project is an experimental simulator intended for research and educational purposes. It is not a demonstrated polynomial-time factoring algorithm.

---

# Files

| File | Description |
|------|-------------|
| `pbit_factorization.html` | Main p-bit factorization simulator |
| `pbit_image-difussion.html` | p-Bit lattice image diffusion simulator with webcam capture |
| `pbit_lattice_ec.html` | Lattice simulation with error correction |
| `pbit_factorizer.py` | Python CLI factorizer |

---

# Features

- Factor arbitrary odd integers.
- Configurable p-bit network size.
- Dynamic thermal annealing.
- Multiple Ising connectivity models.
- Long-range random couplings.
- Automatic bit freezing.
- Error-correction mechanisms.
- Automatic hyperparameter tuning.
- Live convergence statistics.
- Multiple visualization modes (Ising, Phase Field, Lattice Sum, Binary Decode, QUBO Energy Landscape).
- QUBO encoding option that formulates the multiplication circuit as a constraint satisfaction problem with structured energy landscape (partial product, adder, and product constraints).
- Penalty weights A1, A2, A3 configurable; A3 (product constraint) dominates.
- BigInt support for all integer state.
- Real-time rendering at 256×256 resolution.

---

# p-Bit Lattice Image Diffusion (`pbit_image-difussion.html`)

A standalone simulator that evolves a 1024×1024 p-bit lattice toward a target image. The target image provides a local bias field (h_i) that guides the stochastic p-bit dynamics, producing a diffusion process where the lattice gradually converges to a pixelated reconstruction of the input.

## Target Image Input Modes

- **File Upload**: Drag & drop or browse for an image file.
- **Webcam Capture**: Live webcam feed with continuous frame updates.

## Webcam Capture

The webcam mode provides a live video preview and continuous frame capture:

1. Click **Start Webcam** to begin the feed (requires camera permission).
2. The webcam preview appears and the p-bit lattice continuously diffuses toward the live camera frame.
3. Click **Capture Frame** to freeze the current frame and hold it as the target.
4. Click **Stop** to end the webcam session and return to the idle state.

The webcam feed is converted to grayscale luminance and scaled to the [-1, +1] bias field, identical to the file upload pipeline.

- Factor arbitrary odd integers.
- Configurable p-bit network size.
- Dynamic thermal annealing.
- Multiple Ising connectivity models.
- Long-range random couplings.
- Automatic bit freezing.
- Error-correction mechanisms.
- Automatic hyperparameter tuning.
- Live convergence statistics.
- Multiple visualization modes (Ising, Phase Field, Lattice Sum, Binary Decode, QUBO Energy Landscape).
- QUBO encoding option that formulates the multiplication circuit as a constraint satisfaction problem with structured energy landscape (partial product, adder, and product constraints).
- Penalty weights A1, A2, A3 configurable; A3 (product constraint) dominates.
- BigInt support for all integer state.
- Real-time rendering at 256×256 resolution.

---

# Theory

The simulator maintains two probabilistic binary vectors

- **X**
- **Y**

representing candidate factors of

```
N = X × Y
```

Unlike ordinary binary variables, each bit stores a probability

```
0 ≤ p ≤ 1
```

rather than a fixed value.

Each iteration performs:

1. Sample candidate factors.
2. Compute

```
X × Y
```

3. Evaluate

```
|N − XY|
```

4. Update the p-bit probabilities according to

- thermal fluctuations
- coupling strength
- feedback gain
- network connectivity

The objective is to minimize the multiplication error until a non-trivial divisor of **N** is discovered.

---

# Visualization Modes

The simulator contains several independent visualization engines. None of them render the semiprime directly; instead they visualize transformations of the current p-bit probability vectors.

## 1. Ising Interaction Matrix

Displays the network as a stochastic Ising field.

Features include:

- thermal fluctuations
- highlighted clamped bits
- frozen states
- dynamic interaction patterns

---

## 2. Phase Field

Transforms the p-bit probabilities into a continuous interference field.

For every pixel

```
phase =
a·r
+
b·r²
+
φx
+
φy
+
noise
```

where

```
φx = 2π px
φy = 2π py
```

The displayed value is

```
sin(phase)
```

producing curved wavefronts whose geometry changes as the network evolves.

---

## 3. Lattice Sum

A fast separable approximation of the lattice sum visualization.

Each lattice site contributes a standing wave whose frequency is modulated by the p-bit probabilities at that site. The X and Y contributions are computed independently and combined as a product, producing periodic interference patterns that reflect the current p-bit state.

The pattern resembles a square lattice of circular features with local radial symmetry at each lattice site, with the interference creating the characteristic ring-like appearance.

---

## 4. Stripe Lattice

A separable visualization that independently projects the X and Y p-bit vectors onto horizontal and vertical stripe fields.

Conceptually,

```
X probabilities
        │
        ▼
Horizontal stripes

Y probabilities
        │
        ▼
Vertical stripes

Pixel = F(X,Y)
```

The resulting image consists of highly regular horizontal and vertical bands forming repeating square structures.

Compared with the other visualization modes, this representation preserves significantly more information about the underlying p-bit vectors and is therefore much easier to analyze or invert.

---

# Error Correction

Three operating modes are available.

## None

Pure stochastic evolution.

---

## Clamping

When the target factorization is known, bits that repeatedly match the expected solution become permanently clamped.

This demonstrates the effect of externally imposed constraints.

---

## Checkpoint / Rollback

The simulator periodically stores the lowest-energy state.

If the system diverges significantly, it restores the best previous configuration to continue searching from a lower-energy region.

---

# Connectivity Models

Supported network topologies include:

- None
- Von Neumann
- Hexagonal
- Moore
- Fully Connected

Optional random long-range links can be added to introduce small-world interactions.

---

# Hyperparameters

| Parameter | Description |
|-----------|-------------|
| Temperature | Controls stochasticity |
| Coupling Strength | Neighbor interaction weight |
| Feedback Gain | Error-driven bias |
| Connectivity | Network topology |
| Remote Links | Number of long-range connections |
| Remote Weight | Strength of remote interactions |
| Network Multiplier | Scales simulated p-bit count |

---

# Live Statistics

The interface continuously displays

- Current factor X
- Current factor Y
- Current product
- Residual error
- Greatest common divisor
- Number of clamped bits
- Number of frozen bits
- Simulation step
- Error convergence graph

---

# Automatic Hyperparameter Search

The simulator can automatically evaluate combinations of

- temperature
- coupling
- feedback
- connectivity
- error-correction mode

and select the configuration producing the lowest average residual error.

---

## 5. QUBO Energy Landscape

Encodes the multiplication circuit as a Quadratic Unconstrained Binary Optimization (QUBO) problem.

Instead of the scalar objective |N − X·Y|, the QUBO mode uses a structured energy landscape with three penalty terms:

- **Partial Product Error (A1)**: penalizes deviations of the partial product matrix from the expected xᵢ·yⱼ values.
- **Adder Constraint Error (A2)**: enforces consistency of the carry chain across the addition of partial products.
- **Product Constraint Error (A3)**: enforces that the computed product bits match N's bits (XOR penalty, quadratic in binary variables).

Penalty weights A1, A2, A3 are configurable via sliders. A3 (product constraint) should dominate to ensure the product constraint is the primary objective.

QUBO mode is limited to BITS ≤ 30 to keep the QUBO variable count manageable (~1800 variables at BITS=30 vs ~3025 for BITS=55).

---

# Data Flow

```
              Target Integer N
                     │
                     ▼
           Candidate Factors X,Y
                     │
                     ▼
              Compute X × Y
                     │
                     ▼
           Residual Error |N−XY|
                     │
                     ▼
        Update P-Bit Probabilities
                     │
         ┌───────────┼───────────┐
         ▼           ▼           ▼
      Ising      Phase Field   Stripe
       View      Lattice Sum   Lattice

         ┌───────────┐
         ▼           ▼
      QUBO Energy   Binary Decode
      Landscape     (threshold 0.5)
```

The visualizations are deterministic transformations of the evolving p-bit probability vectors.

They are **representations of the optimization state**, not direct visual encodings of the target semiprime.

---

# Running

Simply open

```
pbit_factorization.html
```

in any modern browser.

No installation or external dependencies are required.

---

# Applications

This simulator serves as an interactive environment for studying

- probabilistic computing
- p-bit networks
- stochastic optimization
- Ising-inspired dynamics
- thermal annealing
- error-correcting optimization
- lattice visualizations
- interference-based representations
- network topology effects

---

# Future Work

Potential research directions include

- inverse reconstruction of p-bit states from visualizations
- alternative lattice embeddings
- Fourier-domain analysis
- adaptive connectivity
- hardware p-bit implementations
- GPU acceleration
- visualization-assisted optimization
- higher-dimensional Ising networks

---

# License

MIT License.
