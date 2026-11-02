// kac_kernels.cpp: the large linear-algebra steps of the reconstruction, cut into pieces
// that can run side by side (in the browser, one per Web Worker; see js/kac_pool.js).
//
//   kac_lambda_rows    rows [r0, r1) of the pair matrix C[(ij),(kl)] = lambda sum_x
//                      w_x u_i u_j u_k u_l (solver.vertex_tensor), columns [c0, P);
//   kac_matmul_rows    a block of rows of a matrix product (reconstruct._low_rank_factor);
//   kac_power_iterate  the tensor power method with the Newton finish of
//                      reconstruct.localized_states, for a subset of the random starts.
//
// Pairs (i, j), i <= j, are numbered as numpy's triu_indices(N). All matrices are
// row-major, as numpy stores them.

#include "kac_api.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <vector>

#ifndef KAC_CHUNK
#define KAC_CHUNK 256  // nodes per block in kac_lambda_rows
#endif

namespace {

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using RMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

void pair_index(int N, std::vector<int>& iu, std::vector<int>& ju) {
  iu.clear(), ju.clear();
  for (int i = 0; i < N; ++i)
    for (int j = i; j < N; ++j) iu.push_back(i), ju.push_back(j);
}

}  // namespace

// U: N x m (mode values at the m nodes that carry weight), w: m quadrature weights.
// out: (r1 - r0) x (P - c0), row-major. Returns 0 or -1.
KAC_API int kac_lambda_rows(int N, int m, const double* Up, const double* w, double coupling,
                            int r0, int r1, int c0, double* out) {
  const int P = N * (N + 1) / 2;
  if (N < 1 || m < 1 || !Up || !w || !out || r0 < 0 || r1 > P || r0 >= r1 || c0 < 0 || c0 >= P)
    return -1;
  std::vector<int> iu, ju;
  pair_index(N, iu, ju);
  Eigen::Map<const RMat> U(Up, N, m);
  const int br = r1 - r0, bc = P - c0;
  // OutT (bc x br, column-major) has the memory layout of the row-major output
  Mat OutT = Mat::Zero(bc, br);
  const int chunk = KAC_CHUNK;
  Mat Zr(chunk, br), Zc(chunk, bc);
  Vec sw(chunk);
  for (int x0 = 0; x0 < m; x0 += chunk) {
    const int cs = std::min(chunk, m - x0);
    for (int x = 0; x < cs; ++x) sw[x] = std::sqrt(std::max(w[x0 + x], 0.0));
    for (int a = 0; a < br; ++a) {
      const int p = r0 + a;
      Zr.col(a).head(cs) = sw.head(cs).cwiseProduct(U.row(iu[p]).segment(x0, cs).transpose())
                               .cwiseProduct(U.row(ju[p]).segment(x0, cs).transpose());
    }
    for (int b = 0; b < bc; ++b) {
      const int p = c0 + b;
      Zc.col(b).head(cs) = sw.head(cs).cwiseProduct(U.row(iu[p]).segment(x0, cs).transpose())
                               .cwiseProduct(U.row(ju[p]).segment(x0, cs).transpose());
    }
    OutT.noalias() += Zc.topRows(cs).transpose() * Zr.topRows(cs);
  }
  OutT *= coupling;
  std::copy(OutT.data(), OutT.data() + static_cast<size_t>(bc) * br, out);
  return 0;
}

// out (rows x k) = A (rows x n) B (n x k). Returns 0 or -1.
KAC_API int kac_matmul_rows(int rows, int n, int k, const double* Ap, const double* Bp, double* out) {
  if (rows < 1 || n < 1 || k < 1 || !Ap || !Bp || !out) return -1;
  Eigen::Map<const RMat> A(Ap, rows, n), B(Bp, n, k);
  Eigen::Map<RMat> O(out, rows, k);
  O.noalias() = A * B;
  return 0;
}

// The power iteration of reconstruct.localized_states for s starts V (s x N, row-major,
// overwritten), with the low-rank factor B (P x r) of the normalised pair matrix.
// Same rules as the Python code: v <- Lambda(v,v,v,.)/|...|, a Newton step on the
// sphere once a step is below newton_below (used if A is positive definite and
// |eta| < trust), stop a start once its step is below tol, at most iters rounds.
// Returns the number of rounds, or -1.
KAC_API int kac_power_iterate(int N, int r, int s, const double* Bp, double* Vp, int iters,
                              double tol, double newton_below, double trust) {
  const int P = N * (N + 1) / 2;
  if (N < 1 || r < 1 || s < 1 || !Bp || !Vp) return -1;
  std::vector<int> iu, ju;
  pair_index(N, iu, ju);
  Eigen::Map<const RMat> B(Bp, P, r);
  Eigen::Map<RMat> V(Vp, s, N);
  std::vector<char> active(s, 1);
  std::vector<int> idx;
  RMat Xs, Y, X;
  Mat M(N, N), A(N, N);
  Vec v(N), mv(N), g(N);
  int round = 0;
  for (; round < iters; ++round) {
    idx.clear();
    for (int a = 0; a < s; ++a)
      if (active[a]) idx.push_back(a);
    if (idx.empty()) break;
    const int na = static_cast<int>(idx.size());
    Xs.resize(na, P);
    for (int a = 0; a < na; ++a) {
      const auto row = V.row(idx[a]);
      for (int p = 0; p < P; ++p) Xs(a, p) = row[iu[p]] * row[ju[p]] * (iu[p] == ju[p] ? 1.0 : 2.0);
    }
    Y.noalias() = Xs * B;              // (na x r)
    X.noalias() = Y * B.transpose();   // xi_kl(v) = <v, T_kl v>, (na x P)
    for (int a = 0; a < na; ++a) {
      for (int p = 0; p < P; ++p) M(iu[p], ju[p]) = M(ju[p], iu[p]) = X(a, p);
      v = V.row(idx[a]).transpose();
      mv.noalias() = M * v;                       // Lambda(v, v, v, .) / lambda
      const double q = mv.dot(v);
      g = mv / mv.norm();
      const double step = 1.0 - std::abs(g.dot(v));
      if (step < newton_below && step >= tol) {
        A = -3.0 * M + 3.0 * (v * mv.transpose() + mv * v.transpose());
        A.diagonal().array() += q;
        A += (1.0 - 4.0 * q) * v * v.transpose();
        Eigen::LLT<Mat> llt(A);
        if (llt.info() == Eigen::Success) {
          const Vec eta = llt.solve(mv - q * v);
          if (eta.allFinite() && eta.norm() < trust) {
            const Vec wv = v + eta;
            g = wv / wv.norm();
          }
        }
      }
      V.row(idx[a]) = g.transpose();
      if (step < tol) active[idx[a]] = 0;
    }
  }
  return round;
}
