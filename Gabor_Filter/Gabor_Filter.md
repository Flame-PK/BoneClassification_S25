# Gabor Filter

## Overview
Similar to the visual cells in the human eye, the Gabor filter identifies objects by perceiving texture.

It consists of two formulas:
1. Detects a sine wave (cosine function) of a specific spatial frequency.
2. The Gaussian envelope localizes the wave in space to prevent infinite oscillations.

---

## Defining a Sinusoidal Plane Wave

\[
s(x, y) = \cos(2\pi f x + \phi)
\]

Where:
- \( f = \frac{1}{\lambda} \) is the spatial frequency.
- \( \phi \) is the phase offset, shifting the wave horizontally.

If rotation is required, use \( x' \) and \( y' \):

\[
x' = x \cos(\theta) + y \sin(\theta)
\]

\[
y' = -x \sin(\theta) + y \cos(\theta)
\]

Thus, the transformed wave equation:

\[
s(x, y) = \cos(2\pi f x' + \phi)
\]

---

## Applying a Gaussian Envelope

A sinusoidal plane wave will oscillate infinitely. To prevent an overly large shock wave, we use a Gaussian envelope to limit the oscillation range. The shock wave is strongest at the center and weakens as it moves farther away.

### Parameters:
- **\( \sigma \)** controls the spread (standard deviation) of the Gaussian function.
- **\( \gamma \)** is the aspect ratio (controls elongation along the y-axis).

---

## Combining Both Components

To create the Gabor filter, we simply multiply both components:

\[
G(x, y) = \exp \left( - \frac{x'^2 + \gamma^2 y'^2}{2 \sigma^2} \right) \cos(2\pi f x' + \phi)
\]

(This is similar to vector projection in 3D.)
