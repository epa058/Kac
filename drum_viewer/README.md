# Kac drum viewer

Draw a polygon in the browser, compute its Dirichlet eigenmodes in Python, and look at
them as level curves (2D) or as surfaces over the domain (3D), optionally oscillating in
time according to the wave equation.

## Running

Requires Python 3.8+ with numpy and scipy.

```
python -m pip install -r requirements.txt
python app.py
```

This starts a local server at http://127.0.0.1:8000 and opens it in your browser.
On Windows you can also double-click `run_windows.bat`. Stop the server with Ctrl+C
(or by closing the console window). Options: `--port 8123`, `--no-browser`.

Everything runs locally; three.js is bundled in `static/vendor`, so no internet
connection is needed.

## Using it

- **Click** on the plane to add vertices; the polygon closes itself. A dashed preview
  shows where the next vertex will go. With three or more vertices, a new vertex is
  inserted between the last and the first; if that would make the boundary cross
  itself, it goes into the edge where it fits with the least added perimeter.
- **Click an edge** to insert a vertex on it, **drag** a vertex or an edge to move it,
  **right-click** a vertex (or hover and press Delete) to remove it. Any change that
  would make the boundary self-intersect is refused.
- **Drag** empty space to pan, **scroll** to zoom. Snap rounds vertices to the minor
  grid. Ctrl+Z / Ctrl+Y undo and redo.
- **Continue** sends the polygon to Python, which meshes it and computes the requested
  number of modes. The list on the right shows each eigenvalue ω_n with a thumbnail
  (↑/↓ step through it). **Edit polygon** goes back to editing.
- **2D / 3D** switches between level curves on the plane and the surface
  z ∝ u_n(x, y) over the domain (drag to rotate, right-drag to pan, scroll to zoom).
- **▶** (or space) plays u(x, t) = u_n(x) cos(√ω_n t). The clock is scaled so that
  mode 1 has a 2-second period at 1× speed; ratios of frequencies between modes are
  exact. In 2D the level curves are drawn at fixed values of the displacement, so they
  contract onto the nodal lines and expand again as the amplitude passes through zero.

## Numerics (`solver.py`)

- Problem: −Δu = ω u in Ω, u = 0 on ∂Ω, eigenfunctions normalised by ∫_Ω u_m u_n dx = δ_mn
  (the sign of each u_n is fixed so that its largest value is positive).
- Mesh: boundary nodes spaced ≈ h on every edge, a hexagonal lattice in the interior,
  scipy Delaunay triangulation, removal of triangles outside the polygon, and a few
  rounds of Laplacian smoothing. h is chosen from the requested number of nodes.
- Discretisation: piecewise-linear (P1) finite elements; the generalised eigenproblem
  K u = ω M u on the interior nodes is solved by shift-invert Lanczos (`scipy.sparse.linalg.eigsh`).
- Accuracy (P1 eigenvalues converge from above at rate O(h²), slower near re-entrant
  corners): unit square with ~10k nodes gives ω₁ = 19.742 (exact 2π² = 19.739);
  the L-shape [−1,1]² minus a quadrant with ~4k nodes gives ω₁ = 9.663 (reference 9.6397).

`python solver.py` runs these checks. The solver can also be used on its own:

```python
from solver import dirichlet_modes
r = dirichlet_modes([[0, 0], [1, 0], [1, 1], [0, 1]], n_modes=20, target_nodes=8000)
r["eigenvalues"], r["modes"], r["nodes"], r["triangles"]
```

## Files

```
app.py              HTTP server (standard library) and the /api/solve endpoint
solver.py           polygon checks, mesher, P1 FEM, eigensolver
static/index.html   page layout
static/style.css
static/js/main.js       UI state, solve requests, mode list, animation loop
static/js/view2d.js     2D plane: grid, pan/zoom, polygon editor, level curves
static/js/view3d.js     3D view (three.js)
static/js/field.js      colour map, rasterisation, marching-triangle contours
static/js/geometry.js   simple-polygon tests, vertex insertion
static/vendor/          three.js r160 (MIT licence)
```
