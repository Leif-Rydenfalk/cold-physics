# cold_physics

A Blood library for 2D smoothed particle hydrodynamics and circular contacts.
`cold_physics.source()` returns OpenCL C 1.2 source. The host chooses the
device and owns the queue, compiled kernels, and buffers.

## One tick

For `n` particles use five distinct device buffers. Positions and velocities
share a `float4[n]` array named `posvel` in x, y, u, v order. Each `attr`
entry is a `float2` containing a positive radius and nonnegative inverse mass.
An inverse mass of zero pins the particle. For equal material density, eco uses
`1 / (radius² + 0.000001)`.

Allocate `heads` as `uint[cols * rows]`, `next` as `uint[n]` and `out`
as `float4[n]`. The contact support is 1.6 times the sum of the two radii.
Choose a positive cell width of **at least 3.2 times the largest radius**
so each particle can find all neighbors in the surrounding nine bins.
Use `ceil(width / cell)` columns and `ceil(height / cell)` rows.

Enqueue these passes in order with exact one-dimensional global sizes.
Use unsigned 32-bit integers for dimensions and FP32 for the other scalars.

| Kernel | Arguments in order | Work items |
| --- | --- | --- |
| clear_grid | heads | cols × rows |
| index_grid | posvel, heads, next, cols, rows, cell | n |
| density_grid | posvel, attr, heads, next, out, cols, rows, cell | n |
| solve_grid | posvel, attr, heads, next, out, cols, rows, cell | n |
| integrate | posvel, attr, out, width, height, dt | n |

Skip a tick for an empty batch. After `solve_grid`, each output contains
velocity changes du and dv, density including self, and overlap count.
Hosts with their own integrator can stop here. Otherwise `integrate`
advances in place by `dt` ticks in a box from (0,0) to (width,height).
Both dimensions must accommodate the largest diameter. A full tick uses
`dt = 1`. Rebuild the grid after moving particles.

The GPU uses linked lists with no per-cell capacity limit. Storage is
44 bytes per particle plus four bytes per cell. Dense clusters can still
require quadratic work. Atomic insertion order can vary between runs.

## Reference

`cold_physics.reference(particles)` evaluates every pair in double precision
for small validation scenes. Compare against GPU results with a tolerance
for FP32 rounding. `cold_physics.advance` implements the same wall response
and semi-implicit integration for one particle. Run `blood test` for the CPU
reference tests.

MIT licensed.
