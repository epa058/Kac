# Kac drum viewer

Draw a polygon, compute its Dirichlet eigenmodes, and look at them as level curves
(2D) or as surfaces over the domain (3D), optionally oscillating in time according to
the wave equation.

Live: https://epa058.github.io/Kac/web/

## Two ways to run it

The computation is always `solver.py` (numpy + scipy). Only where it runs differs.

**On the website (GitHub Pages).** There is no server, so the page runs `solver.py`
inside the browser with [Pyodide](https://pyodide.org) (CPython, numpy and scipy compiled
to WebAssembly, loaded from the jsDelivr CDN). The first visit downloads about 30 MB;
the browser caches it afterwards. Solving is slower than native Python (expect a few
seconds for the default mesh). The runtime starts loading as soon as the page opens, and
the panel shows its status.

**Locally, with native Python** (faster, works offline):

```
python -m pip install -r requirements.txt
python serve.py
```

This opens http://127.0.0.1:8000. On Windows you can double-click `run_windows.bat`.
The page notices the local server and sends the polygon to it. To try the in-browser
engine locally (the same code path as the website), open
http://127.0.0.1:8000/?engine=pyodide.

## Using it

- **Click** to add vertices; the polygon closes itself. A dashed preview shows where the
  next vertex goes: between the last and the first vertex, or, if that would make the
  boundary cross itself, into the edge where it fits with the least added perimeter.
- **Click an edge** to insert a vertex on it, **drag** a vertex or an edge to move it,
  **right-click** a vertex (or hover and press Delete) to remove it. Changes that would
  make the boundary self-intersect are refused.
- **Drag** empty space to pan, **scroll** to zoom. Snap rounds vertices to the minor grid.
  Ctrl+Z / Ctrl+Y undo and redo.
- **Continue** meshes the polygon and computes the requested number of modes. The list
  on the right shows each eigenvalue ω_n with a thumbnail (↑/↓ step through it).
  **Edit polygon** goes back to editing.
- **2D / 3D** switches between level curves on the plane and the surface z ∝ u_n(x, y)
  over the domain (drag to rotate, right-drag to pan, scroll to zoom).
- **▶** (or space) plays u(x, t) = u_n(x) cos(√ω_n t). The clock is scaled so that mode 1
  has a 2-second period at 1× speed; ratios of frequencies between modes are exact. In 2D
  the level curves are drawn at fixed values of the displacement, so they contract onto
  the nodal lines and expand again as the amplitude passes through zero.

## Numerics (`solver.py`)

- Problem: −Δu = ω u in Ω, u = 0 on ∂Ω, with ∫_Ω u_m u_n dx = δ_mn (the sign of each u_n
  is fixed so that its largest value is positive).
- Mesh: boundary nodes spaced ≈ h on every edge, a hexagonal lattice inside, scipy
  Delaunay triangulation, removal of triangles outside the polygon, a few rounds of
  Laplacian smoothing. h is chosen from the requested number of nodes.
- Discretisation: piecewise-linear (P1) finite elements. The generalised eigenproblem
  K u = ω M u on the interior nodes is solved by shift-invert Lanczos: ARPACK
  (`scipy.sparse.linalg.eigsh`) when available, otherwise a built-in Lanczos iteration
  with full reorthogonalisation that needs only numpy and SuperLU (it agrees with ARPACK
  to ~1e-15). The panel reports which one ran.
- Accuracy: P1 eigenvalues converge from above at rate O(h²), more slowly near
  re-entrant corners. Unit square, ~10k nodes: ω₁ = 19.742 (exact 2π² = 19.739).
  L-shape [−1,1]² minus a quadrant, ~4k nodes: ω₁ = 9.663 (reference 9.6397).

`python solver.py` runs these checks. The solver can be used on its own:

```python
from solver import dirichlet_modes
r = dirichlet_modes([[0, 0], [1, 0], [1, 1], [0, 1]], n_modes=20, target_nodes=8000)
r["eigenvalues"], r["modes"], r["nodes"], r["triangles"]
```

## Files

```
index.html, style.css     page
solver.py                 polygon checks, mesher, P1 FEM, eigensolvers, JSON interface
serve.py                  optional local server (native Python), serves this folder
js/main.js                UI state, mode list, animation loop
js/engine.js              chooses the local server or the in-browser engine
js/pyodide-worker.js      runs solver.py under Pyodide in a Web Worker
js/view2d.js              2D plane: grid, pan/zoom, polygon editor, level curves
js/view3d.js              3D view (three.js)
js/field.js               colour map, rasterisation, marching-triangle contours
js/geometry.js            simple-polygon tests, vertex insertion
vendor/                   three.js r160 (MIT licence)
```

The repository root contains an empty `.nojekyll` file so that GitHub Pages serves these
files as they are.
