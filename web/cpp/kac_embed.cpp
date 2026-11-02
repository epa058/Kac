// kac_embed.cpp: the planar embedding of reconstruct.py (step 4) in C++.
//
//   kac_glue    = reconstruct.glue_patches: an initial chart from flat local pieces,
//                 oriented by eigenvector synchronisation and placed by least squares;
//   kac_smacof  = reconstruct._smacof: weighted stress majorisation.
//
// Both follow the Python code line by line, so the two give the same charts up to
// round-off. Eigenvectors have no natural sign or phase; both implementations fix them
// the same way (the entry of largest magnitude is made real and positive), so the charts
// also come out in the same pose.

#include "kac_api.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace {

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using RMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Mat2 = Eigen::Matrix2d;

// The sign convention shared with reconstruct.py: the first entry of largest magnitude
// is made positive (real vectors) or real and positive (complex vectors).
template <class V>
Eigen::Index argmax_abs(const V& v) {
  Eigen::Index k = 0;
  double best = -1.0;
  for (Eigen::Index i = 0; i < v.size(); ++i)
    if (std::abs(v[i]) > best) best = std::abs(v[i]), k = i;
  return k;
}
void canon(Vec& v) {
  if (v.size() && v[argmax_abs(v)] < 0) v = -v;
}
void canon(Eigen::VectorXcd& u) {
  if (!u.size()) return;
  const std::complex<double> c = u[argmax_abs(u)];
  if (std::abs(c) > 0) u *= std::conj(c) / std::abs(c);
}

double sign(double x) { return x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0); }

// Classical scaling of a small distance matrix to the plane (reconstruct._cmds).
Mat cmds(const Mat& Dsub) {
  const Eigen::Index m = Dsub.rows();
  const Mat J = Mat::Identity(m, m) - Mat::Constant(m, m, 1.0 / m);
  const Mat G = -0.5 * (J * Dsub.cwiseAbs2()) * J;
  Eigen::SelfAdjointEigenSolver<Mat> es(G);
  Mat Y(m, 2);
  for (int c = 0; c < 2; ++c) {  // the second largest, then the largest eigenvalue
    Vec e = es.eigenvectors().col(m - 2 + c);
    canon(e);
    Y.col(c) = e * std::sqrt(std::max(es.eigenvalues()[m - 2 + c], 0.0));
  }
  return Y;
}

struct Pair {
  int i, j;
  Mat2 M;
  double w;
};

}  // namespace

// reconstruct.glue_patches(D, A): D and A are n x n, row-major (A > 0 marks the local
// pairs). Writes n x 2 positions (row-major) to X. Returns 0, or -1 for bad arguments,
// -2 if the least-squares system could not be solved.
KAC_API int kac_glue(int n, const double* Dp, const double* Ap, double* X) {
  if (n < 1 || !Dp || !Ap || !X) return -1;
  Eigen::Map<const RMat> D(Dp, n, n), A(Ap, n, n);

  // each point's piece: the point itself, then its neighbours in index order
  std::vector<std::vector<int>> nb(n);
  for (int i = 0; i < n; ++i) {
    nb[i].push_back(i);
    for (int j = 0; j < n; ++j)
      if (A(i, j) > 0) nb[i].push_back(j);
  }
  std::vector<Mat> Y(n);
  std::vector<char> has(n, 0);
  std::vector<int> where(static_cast<size_t>(n) * n, -1);  // where[i*n + k]: row of k in piece i
  for (int i = 0; i < n; ++i) {
    const auto& ix = nb[i];
    for (size_t a = 0; a < ix.size(); ++a) where[static_cast<size_t>(i) * n + ix[a]] = static_cast<int>(a);
    if (ix.size() < 3) continue;
    Mat Ds(ix.size(), ix.size());
    for (size_t a = 0; a < ix.size(); ++a)
      for (size_t b = 0; b < ix.size(); ++b) Ds(a, b) = D(ix[a], ix[b]);
    Y[i] = cmds(Ds);
    has[i] = 1;
  }

  // relative orthogonal maps of overlapping pieces (Procrustes on the shared points)
  std::vector<Pair> pairs;
  std::vector<int> si, sj, com;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (!(A(i, j) > 0) || !has[i] || !has[j]) continue;
      si = nb[i], sj = nb[j];
      std::sort(si.begin(), si.end());
      std::sort(sj.begin(), sj.end());
      com.clear();
      std::set_intersection(si.begin(), si.end(), sj.begin(), sj.end(), std::back_inserter(com));
      com.erase(std::unique(com.begin(), com.end()), com.end());
      if (com.size() < 3) continue;
      const Eigen::Index c = static_cast<Eigen::Index>(com.size());
      Mat Yi(c, 2), Yj(c, 2);
      for (Eigen::Index a = 0; a < c; ++a) {
        Yi.row(a) = Y[i].row(where[static_cast<size_t>(i) * n + com[a]]);
        Yj.row(a) = Y[j].row(where[static_cast<size_t>(j) * n + com[a]]);
      }
      const Mat Yic = Yi.rowwise() - Yi.colwise().mean();
      const Mat Yjc = Yj.rowwise() - Yj.colwise().mean();
      const Mat2 Cm = Yjc.transpose() * Yic;
      Eigen::JacobiSVD<Mat2> svd(Cm, Eigen::ComputeFullU | Eigen::ComputeFullV);
      const auto S = svd.singularValues();
      if (S[1] < 1e-3 * std::max(S[0], 1e-300)) continue;  // shared points on a line
      pairs.push_back({i, j, svd.matrixU() * svd.matrixV().transpose(), static_cast<double>(c)});
    }
  }

  // orient all pieces at once: reflections, then rotations (eigenvector synchronisation)
  std::vector<Mat2> O(n, Mat2::Identity());
  if (!pairs.empty()) {
    Mat Z = Mat::Zero(n, n);
    for (const auto& p : pairs) Z(p.i, p.j) = Z(p.j, p.i) = p.w * sign(p.M.determinant());
    Eigen::SelfAdjointEigenSolver<Mat> ez(Z);
    Vec zv = ez.eigenvectors().col(n - 1);
    canon(zv);
    std::vector<double> z(n);
    for (int i = 0; i < n; ++i) z[i] = sign(zv[i]) == 0 ? 1.0 : sign(zv[i]);
    Eigen::MatrixXcd H = Eigen::MatrixXcd::Zero(n, n);
    for (const auto& p : pairs) {
      const Mat2 Mr = Eigen::Vector2d(1.0, z[p.j]).asDiagonal() * p.M * Eigen::Vector2d(1.0, z[p.i]).asDiagonal();
      const std::complex<double> h = p.w * std::polar(1.0, std::atan2(Mr(0, 1), Mr(0, 0)));
      H(p.i, p.j) = h;
      H(p.j, p.i) = std::conj(h);
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eh(H);
    Eigen::VectorXcd u = eh.eigenvectors().col(n - 1);
    canon(u);
    for (int i = 0; i < n; ++i) {
      const double f = -std::arg(u[i]);
      Mat2 R;
      R << std::cos(f), std::sin(f), -std::sin(f), std::cos(f);
      O[i] = Eigen::Vector2d(1.0, z[i]).asDiagonal() * R;
    }
  }

  // Points and translations by least squares: point k of piece c should sit at
  // G_c(k) + t_c, with G_c = Y_c O_c, and point 0 at the origin. Eliminating the
  // translations (t_c = mean over the piece of X - G_c) leaves the Laplacian system
  // L X = b, L = sum_c (I_c - 1 1^T / s_c), b = sum_c (G_c - mean G_c), which is solved
  // with point 0 fixed. This is the same least-squares solution as reconstruct.py's
  // dense lstsq, at a fraction of the cost.
  Mat L = Mat::Zero(n, n);
  Mat b = Mat::Zero(n, 2);
  for (int i = 0; i < n; ++i) {
    if (!has[i]) continue;
    const auto& ix = nb[i];
    const double s = static_cast<double>(ix.size());
    const Mat G = Y[i] * O[i];
    const Eigen::RowVector2d gm = G.colwise().mean();
    for (size_t a = 0; a < ix.size(); ++a) {
      L(ix[a], ix[a]) += 1.0;
      for (size_t c = 0; c < ix.size(); ++c) L(ix[a], ix[c]) -= 1.0 / s;
      b.row(ix[a]) += G.row(a) - gm;
    }
  }
  Mat sol = Mat::Zero(n, 2);
  if (n > 1) {
    const Mat Ls = L.bottomRightCorner(n - 1, n - 1);
    Eigen::LDLT<Mat> ldlt(Ls);
    bool ok = ldlt.info() == Eigen::Success && ldlt.isPositive();
    if (ok) {
      const double dmax = ldlt.vectorD().cwiseAbs().maxCoeff();
      const double dmin = ldlt.vectorD().cwiseAbs().minCoeff();
      ok = dmin > 1e-12 * dmax;
    }
    if (ok) {
      sol.bottomRows(n - 1) = ldlt.solve(b.bottomRows(n - 1));
    } else {
      // rank deficient (pieces that do not overlap): the minimum-norm solution of the
      // full least-squares problem, as numpy's lstsq gives it
      std::vector<int> used;
      size_t rows = 0;
      for (int i = 0; i < n; ++i)
        if (has[i]) used.push_back(i), rows += nb[i].size();
      Mat M = Mat::Zero(rows + 1, n + used.size());
      Mat B = Mat::Zero(rows + 1, 2);
      size_t r = 0;
      for (size_t c = 0; c < used.size(); ++c) {
        const int i = used[c];
        const Mat G = Y[i] * O[i];
        for (size_t a = 0; a < nb[i].size(); ++a, ++r) {
          M(r, nb[i][a]) = 1.0;
          M(r, n + c) = -1.0;
          B.row(r) = G.row(a);
        }
      }
      M(rows, 0) = 1.0;
      Eigen::CompleteOrthogonalDecomposition<Mat> cod(M);
      const Mat full = cod.solve(B);
      if (!full.allFinite()) return -2;
      sol = full.topRows(n);
    }
  }
  if (!sol.allFinite()) return -2;
  Eigen::Map<RMat>(X, n, 2) = sol;
  return 0;
}

// reconstruct._smacof(D, W, X): minimise sum W_rs (|X_r - X_s| - D_rs)^2 from the start
// X (n x 2, row-major, overwritten with the result). D and W are n x n, row-major.
// out[0] = the stress, out[1] = the number of iterations. Returns 0, or -1.
KAC_API int kac_smacof(int n, const double* Dp, const double* Wp, double* Xp, int iters,
                       double tol, double* out) {
  if (n < 1 || !Dp || !Wp || !Xp) return -1;
  const Mat D = Eigen::Map<const RMat>(Dp, n, n);
  const Mat W = Eigen::Map<const RMat>(Wp, n, n);
  Mat X = Eigen::Map<const RMat>(Xp, n, 2);

  Mat Vm = -W;
  Vm.diagonal().setZero();
  Vm.diagonal() = -Vm.rowwise().sum();
  // pseudo-inverse as scipy.linalg.pinvh: eigenvalues up to n * eps * max|s| dropped
  Eigen::SelfAdjointEigenSolver<Mat> es(Vm);
  const Vec s = es.eigenvalues();
  const double cut = n * std::numeric_limits<double>::epsilon() * s.cwiseAbs().maxCoeff();
  Vec inv = Vec::Zero(n);
  for (int i = 0; i < n; ++i)
    if (std::abs(s[i]) > cut) inv[i] = 1.0 / s[i];
  const Mat Vp = es.eigenvectors() * inv.asDiagonal() * es.eigenvectors().transpose();

  double prev = std::numeric_limits<double>::infinity(), stress = 0.0;
  Mat dX(n, n), Bm(n, n);
  int it = 0;
  for (; it < iters; ++it) {
    for (int r = 0; r < n; ++r)
      for (int c = 0; c < n; ++c) dX(r, c) = (X.row(r) - X.row(c)).norm();
    stress = (W.array() * (dX - D).array().square()).sum() / 2;
    if (prev - stress < tol * std::max(prev, 1e-300)) break;
    prev = stress;
    dX = (dX.array() == 0).select(1e-12, dX);
    Bm = -(W.array() * D.array() / dX.array()).matrix();
    Bm.diagonal().setZero();
    Bm.diagonal() = -Bm.rowwise().sum();
    X = Vp * (Bm * X);
  }
  Eigen::Map<RMat>(Xp, n, 2) = X;
  if (out) out[0] = stress, out[1] = it;
  return 0;
}
