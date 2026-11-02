// kac_eigs.cpp: the lowest eigenpairs of the discrete Dirichlet problem K v = omega M v.
//
// A drop-in replacement for solver._lowest_eigenpairs (scipy's ARPACK + SuperLU), for
// the Kac viewer. K and M are the P1 stiffness and mass matrices restricted to the
// interior nodes (symmetric positive definite, sparse), as assembled by solver.py.
//
// Method (the same as solver.lanczos_shift_invert, without Python in the loop):
//   1. sparse Cholesky K = L L^T with an approximate minimum degree ordering (Eigen);
//   2. Lanczos for A = K^{-1} M, which is self-adjoint in the M-inner product; its
//      largest eigenvalues theta = 1/omega belong to the smallest omega. Every new
//      vector is orthogonalised against all previous ones (a second pass only when
//      the first removed a lot);
//      the Krylov space grows until the Ritz residuals |beta_m s_mi| are below
//      tol * theta_i for all k wanted pairs;
//   3. Ritz vectors V = Q S, M-orthonormal.
// Small problems (n <= 600) use a dense generalized eigensolver instead.
//
// Part of kac_core, which builds
//   - natively, as a shared library loaded from Python with ctypes (serve.py), and
//   - with Emscripten, as WebAssembly for the browser (GitHub Pages).
// See build.sh and README.md.
//
// Requires Eigen 3.4 (header only).

#include <Eigen/Dense>
#include <Eigen/OrderingMethods>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

#include "kac_api.h"

namespace {

using SpMat = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;

double now() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Deterministic normal deviates (splitmix64 + Box-Muller), so results do not depend on
// the platform's random library.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed + 0x9E3779B97F4A7C15ULL) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double uniform() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }  // (0, 1)
  double normal() {
    return std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform());
  }
};

struct Stats {
  double t_factor = 0, t_lanczos = 0, t_ritz = 0;
  int steps = 0, passes = 0;
};

int g_check_every = 0;  // diagnostics only (kac_eigs_set_check_every); 0 = default

// M-orthogonalise w against the first j columns of Q (two classical Gram-Schmidt passes;
// used for fresh random directions). Returns the sum of the two coefficient vectors.
Vec orthogonalise(const Mat& Q, int j, const SpMat& M, Vec& w, Vec& Mw) {
  Vec h = Vec::Zero(j);
  for (int pass = 0; pass < 2; ++pass) {
    Mw.noalias() = M * w;
    Vec c = Q.leftCols(j).transpose() * Mw;
    w.noalias() -= Q.leftCols(j) * c;
    h += c;
  }
  return h;
}

int lanczos_shift_invert(const SpMat& K, const SpMat& M, int k, double tol, uint64_t seed,
                         Vec& omega, Mat& V, Stats& st) {
  const int n = static_cast<int>(K.rows());
  double t0 = now();
  Eigen::SimplicialLLT<SpMat, Eigen::Lower, Eigen::AMDOrdering<int>> chol(K);
  if (chol.info() != Eigen::Success) return -2;  // K not positive definite
  st.t_factor = now() - t0;
  t0 = now();

  Rng rng(seed);
  Mat Q(n, std::min(n, 2 * k + 40));                    // grows if needed
  std::vector<double> alpha, beta;
  Vec w(n), Mw(n), Mq(n);

  for (int i = 0; i < n; ++i) w[i] = rng.normal();
  Mq.noalias() = M * w;
  double nq = std::sqrt(w.dot(Mq));
  Q.col(0) = w / nq;
  Mq /= nq;

  // first convergence check after k + max(20, k/4) steps, then every max(4, k/10) steps
  int check_at = std::min(n, k + std::max(20, k / 4));
  const int every = g_check_every > 0 ? g_check_every : std::max(4, k / 10);
  Vec theta;
  Mat S;
  while (true) {
    const int j = static_cast<int>(alpha.size());  // the new column Q(:, j) is in place
    w = chol.solve(Mq);                              // w = K^{-1} M q_j
    double a = w.dot(Mq);                            // alpha_j = q_j^T M K^{-1} M q_j
    w -= a * Q.col(j);                               // three-term recurrence
    if (j > 0) w -= beta[j - 1] * Q.col(j - 1);
    // Full reorthogonalisation against all previous vectors: one Gram-Schmidt pass, and a
    // second one only if the first removed more than half of |w|^2 (Daniel-Gragg-Kaufman-
    // Stewart criterion). After the recurrence the remaining components are small, so a
    // second pass is rarely needed; this halves the dominant cost compared with always two.
    Mw.noalias() = M * w;
    double s0 = w.dot(Mw);
    for (int pass = 0; pass < 2; ++pass) {
      Vec c = Q.leftCols(j + 1).transpose() * Mw;
      w.noalias() -= Q.leftCols(j + 1) * c;
      a += c[j];
      Mw.noalias() = M * w;
      const double s1 = w.dot(Mw);
      ++st.passes;
      if (s1 > 0.5 * s0) break;
      s0 = s1;
    }
    alpha.push_back(a);
    double b = std::sqrt(std::max(w.dot(Mw), 0.0));  // Mw = M w after the last pass

    const int m = j + 1;
    if (m == check_at || m == n) {
      // Ritz values of the tridiagonal T_m and their residual estimates |b * S(m-1, i)|
      Vec d = Eigen::Map<Vec>(alpha.data(), m);
      Vec e = m > 1 ? Vec(Eigen::Map<Vec>(beta.data(), m - 1)) : Vec();
      Eigen::SelfAdjointEigenSolver<Mat> es;
      es.computeFromTridiagonal(d, e, Eigen::ComputeEigenvectors);
      theta = es.eigenvalues();  // ascending: the wanted ones are the last k
      S = es.eigenvectors();
      bool ok = true;
      for (int i = m - k; i < m && ok; ++i)
        ok = std::abs(b * S(m - 1, i)) <= tol * std::abs(theta[i]);
      if (ok || m == n) {
        st.steps = m;
        st.t_lanczos = now() - t0;
        t0 = now();
        omega.resize(k);
        V.noalias() = Q.leftCols(m) * S.rightCols(k);
        for (int i = 0; i < k; ++i) omega[i] = 1.0 / theta[m - 1 - i];
        V.rowwise().reverseInPlace();  // ascending omega
        st.t_ritz = now() - t0;
        return 0;
      }
      check_at = std::min(n, m + every);
    }

    if (m == Q.cols()) Q.conservativeResize(Eigen::NoChange, std::min(n, std::max(m + 16, 3 * m / 2)));
    if (b <= 1e-12 * std::max(std::abs(alpha.back()), 1e-300)) {
      // invariant subspace: continue with a fresh direction orthogonal to the basis
      for (int i = 0; i < n; ++i) w[i] = rng.normal();
      orthogonalise(Q, m, M, w, Mw);
      double nw = std::sqrt(std::max(w.dot(Mw), 0.0));
      beta.push_back(0.0);
      Q.col(m) = w / nw;
      Mq = Mw / nw;
    } else {
      beta.push_back(b);
      Q.col(m) = w / b;
      Mq = Mw / b;
    }
  }
}

int dense_eigs(const SpMat& K, const SpMat& M, int k, Vec& omega, Mat& V, Stats& st) {
  double t0 = now();
  const Mat Kd(K), Md(M);
  Eigen::GeneralizedSelfAdjointEigenSolver<Mat> es(Kd, Md);
  if (es.info() != Eigen::Success) return -3;
  omega = es.eigenvalues().head(k);
  V = es.eigenvectors().leftCols(k);
  st.t_lanczos = now() - t0;
  st.steps = static_cast<int>(K.rows());
  return 0;
}

}  // namespace

// The lowest k eigenpairs of K v = omega M v.
//
//   n            size of K and M (interior nodes)
//   Kp, Ki, Kx   K in compressed sparse column form (scipy's csc_matrix: indptr,
//                indices, data), both triangles stored; int32 indices
//   Mp, Mi, Mx   the same for M
//   k            number of eigenpairs (1 <= k < n)
//   tol          relative residual tolerance of the Ritz values (1e-10 is plenty)
//   seed         seed of the Lanczos start vector (results are deterministic)
//   omega_out    k doubles: the eigenvalues, ascending
//   V_out        n*k doubles: the eigenvectors, column-major (eigenvector j is
//                V_out[j*n ... j*n + n-1]), M-orthonormal
//   info_out     5 doubles or NULL: factorisation time, Lanczos time, Ritz-vector
//                time (s), number of Lanczos steps, number of Gram-Schmidt passes
//
// Returns 0 on success, -1 for bad arguments, -2 if K is not positive definite,
// -3 if the dense solver failed.
KAC_API int kac_eigs_csc(int n, const int* Kp, const int* Ki, const double* Kx,
                         const int* Mp, const int* Mi, const double* Mx, int k, double tol,
                         int seed, double* omega_out, double* V_out, double* info_out) {
  if (n < 2 || k < 1 || k >= n || !Kp || !Ki || !Kx || !Mp || !Mi || !Mx || !omega_out || !V_out)
    return -1;
  Eigen::Map<const SpMat> K(n, n, Kp[n], Kp, Ki, Kx);
  Eigen::Map<const SpMat> M(n, n, Mp[n], Mp, Mi, Mx);
  SpMat Ks(K), Ms(M);

  Vec omega;
  Mat V;
  Stats st;
  int rc = n <= 600 ? dense_eigs(Ks, Ms, k, omega, V, st)
                    : lanczos_shift_invert(Ks, Ms, k, tol, static_cast<uint64_t>(seed), omega, V, st);
  if (rc != 0) return rc;

  std::copy(omega.data(), omega.data() + k, omega_out);
  std::copy(V.data(), V.data() + static_cast<size_t>(n) * k, V_out);
  if (info_out) {
    info_out[0] = st.t_factor;
    info_out[1] = st.t_lanczos;
    info_out[2] = st.t_ritz;
    info_out[3] = st.steps;
    info_out[4] = st.passes;
  }
  return 0;
}

// Diagnostics: check convergence every `every` Lanczos steps (0 restores the default).
KAC_API void kac_eigs_set_check_every(int every) { g_check_every = every; }

// Version number, so the callers can check what they loaded.
KAC_API int kac_core_version() { return 2; }
