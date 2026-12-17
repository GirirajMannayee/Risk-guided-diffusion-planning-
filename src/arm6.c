
// arm6: six-axis arm, capsule collision model, time-indexed obstacles, CHOMP / MPC / space-time RRT*
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define NW 65
#define NC 16
#define NF 12
#define NJ 6
#define MAXS 4
#define MAXD 8
#define TH 4.0
typedef double V3[3];
static const double D1 = .33, A1 = .05, A2 = .33, A3 = .035, D4 = .335, LT = .20;
static const double RB = .09, RC[3] = {.065, .055, .045};
double QMIN[6] = {-2.96, -1.75, -1.30, -3.30, -2.10, -3.30}, QMAX[6] = {2.96, 2.20, 2.60, 3.30, 2.10, 3.30};
double VMAX[6] = {2.6, 2.6, 2.6, 4.0, 4.0, 4.5}, AMAX[6] = {12, 12, 12, 20, 20, 25};
static double B[NW][NC];
static double Ainv[NF][NF], Lch[NF][NF], Rm[NC][NC];
typedef struct {
  int ns, nd;
  double st[MAXS][4];
  double rad[MAXD];
  double p[MAXD][NW][3];
  double infl[MAXD][NW];
} Scene;
#define DOT(a, b) ((a)[0] * (b)[0] + (a)[1] * (b)[1] + (a)[2] * (b)[2])
static inline void cross(const double* a, const double* b, double* c) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}
static inline double clampd(double x, double a, double b) { return x < a ? a : (x > b ? b : x); }
typedef struct {
  V3 sh, el, ea, wc, tcp;
  V3 ax[5];
  V3 org[5];
} Kin;
void fk(const double* q, Kin* k) {
  double c1 = cos(q[0]), s1 = sin(q[0]);
  V3 x = {c1, s1, 0}, y = {-s1, c1, 0};
  double s2 = sin(q[1]), c2 = cos(q[1]), ps = q[1] + q[2], sp = sin(ps), cp = cos(ps);
  double s4 = sin(q[3]), c4 = cos(q[3]), s5 = sin(q[4]), c5 = cos(q[4]);
  V3 f = {cp * x[0], cp * x[1], -sp}, u = {sp * x[0], sp * x[1], cp}, n;
  int i;
  for (i = 0; i < 3; i++) {
    k->sh[i] = A1 * x[i];
  }
  k->sh[2] += D1;
  for (i = 0; i < 3; i++) k->el[i] = k->sh[i] + A2 * s2 * x[i];
  k->el[2] += A2 * c2;
  for (i = 0; i < 3; i++) {
    k->ea[i] = k->el[i] + A3 * u[i];
    k->wc[i] = k->ea[i] + D4 * f[i];
    n[i] = -c4 * u[i] + s4 * y[i];
  }
  for (i = 0; i < 3; i++) k->tcp[i] = k->wc[i] + LT * (c5 * f[i] + s5 * n[i]);
  k->ax[0][0] = 0;
  k->ax[0][1] = 0;
  k->ax[0][2] = 1;
  for (i = 0; i < 3; i++) {
    k->ax[1][i] = k->ax[2][i] = y[i];
    k->ax[3][i] = f[i];
    k->org[0][i] = 0;
    k->org[1][i] = k->sh[i];
    k->org[2][i] = k->el[i];
    k->org[3][i] = k->wc[i];
    k->org[4][i] = k->wc[i];
  }
  cross(f, n, k->ax[4]);
}
void fk_points(const double* q, double* out) {
  Kin k;
  fk(q, &k);
  memcpy(out, k.sh, 24);
  memcpy(out + 3, k.el, 24);
  memcpy(out + 6, k.ea, 24);
  memcpy(out + 9, k.wc, 24);
  memcpy(out + 12, k.tcp, 24);
}
static double segpt(const double* a, const double* b, const double* p, double* ca) {
  V3 d, w;
  int i;
  for (i = 0; i < 3; i++) {
    d[i] = b[i] - a[i];
    w[i] = p[i] - a[i];
  }
  double t = clampd(DOT(w, d) / (DOT(d, d) + 1e-12), 0, 1);
  for (i = 0; i < 3; i++) ca[i] = a[i] + t * d[i];
  double s = 0;
  for (i = 0; i < 3; i++) s += (ca[i] - p[i]) * (ca[i] - p[i]);
  return sqrt(s);
}
static double segseg(const double* p1, const double* q1, const double* p2, const double* q2, double* c1,
                     double* c2) {
  V3 d1, d2, r;
  int i;
  for (i = 0; i < 3; i++) {
    d1[i] = q1[i] - p1[i];
    d2[i] = q2[i] - p2[i];
    r[i] = p1[i] - p2[i];
  }
  double a = DOT(d1, d1), e = DOT(d2, d2), f = DOT(d2, r), c = DOT(d1, r), b = DOT(d1, d2),
         den = a * e - b * b, s, t;
  s = den > 1e-10 ? clampd((b * f - c * e) / den, 0, 1) : 0;
  t = (b * s + f) / (e + 1e-12);
  if (t < 0) {
    t = 0;
    s = clampd(-c / (a + 1e-12), 0, 1);
  } else if (t > 1) {
    t = 1;
    s = clampd((b - c) / (a + 1e-12), 0, 1);
  }
  double h = 0;
  for (i = 0; i < 3; i++) {
    c1[i] = p1[i] + s * d1[i];
    c2[i] = p2[i] + t * d2[i];
    h += (c1[i] - c2[i]) * (c1[i] - c2[i]);
  }
  return sqrt(h);
}
// add w * d(dist)/dq where dist grows along n at robot point p carried by joints 0..nj-1
static inline void addg(const Kin* k, const double* p, const double* n, int nj, double w, double* g) {
  for (int j = 0; j < nj; j++) {
    V3 r, c;
    for (int i = 0; i < 3; i++) r[i] = p[i] - k->org[j][i];
    cross(k->ax[j], r, c);
    g[j] += w * DOT(c, n);
  }
}
static inline double hinge(double d, double e, double* dd) {
  if (d >= e) {
    *dd = 0;
    return 0;
  }
  if (d < 0) {
    *dd = -1;
    return -d + .5 * e;
  }
  *dd = (d - e) / e;
  return (e - d) * (e - d) / (2 * e);
}
static const int NJC[3] = {2, 3, 5};
// clearance at waypoint; cls: 0 dyn,1 static,2 table,3 self ; optional gradient of hinge cost with margin eps
// uses obstacle time index k; inflate: subtract infl
static double wp(const Scene* s, const double* q, int kt, double eps, int useinf, double* cost, double* g,
                 double* cl) {
  Kin K;
  fk(q, &K);
  const double *a[3] = {K.sh, K.ea, K.wc}, *b[3] = {K.el, K.wc, K.tcp};
  double m = 1e9, d, dd;
  V3 c1, c2, n;
  int i, c, o;
  if (cl)
    for (i = 0; i < 4; i++) cl[i] = 1e9;
#define ACC(cls, dist, e, pt, nj, wt)               \
  {                                                 \
    d = (dist);                                     \
    if (cl && d < cl[cls]) cl[cls] = d;             \
    if (d < m) m = d;                               \
    if (cost) {                                     \
      double h_ = hinge(d, e, &dd);                 \
      if (dd != 0) {                                \
        *cost += wt * h_;                           \
        if (g) {                                    \
          double L = 1e-9;                          \
          for (i = 0; i < 3; i++) L += n[i] * n[i]; \
          L = sqrt(L);                              \
          for (i = 0; i < 3; i++) n[i] /= L;        \
          addg(&K, pt, n, nj, wt * dd, g);          \
        }                                           \
      }                                             \
    }                                               \
  }
  for (c = 0; c < 3; c++) {
    for (o = 0; o < s->nd; o++) {
      const double* p = s->p[o][kt];
      double ds = segpt(a[c], b[c], p, c1);
      for (i = 0; i < 3; i++) n[i] = c1[i] - p[i];
      double e = eps + (useinf ? s->infl[o][kt] : 0);
      ACC(0, ds - RC[c] - s->rad[o], e, c1, NJC[c], 1.0)
    }
    for (o = 0; o < s->ns; o++) {
      V3 lo = {s->st[o][0], s->st[o][1], 0}, hi = {s->st[o][0], s->st[o][1], s->st[o][2]};
      double ds = segseg(a[c], b[c], lo, hi, c1, c2);
      for (i = 0; i < 3; i++) n[i] = c1[i] - c2[i];
      ACC(1, ds - RC[c] - s->st[o][3], eps, c1, NJC[c], 1.0)
    }
    if (c > 0) {
      const double* pz = a[c][2] < b[c][2] ? a[c] : b[c];
      n[0] = n[1] = 0;
      n[2] = 1;
      ACC(2, pz[2] - RC[c], eps, pz, NJC[c], 1.0)
    }
    if (c > 0) {
      V3 lo = {0, 0, 0}, hi = {0, 0, D1};
      double ds = segseg(a[c], b[c], lo, hi, c1, c2);
      for (i = 0; i < 3; i++) n[i] = c1[i] - c2[i];
      ACC(3, ds - RC[c] - RB, eps, c1, NJC[c], 1.0)
    }
  }
  {
    double ds = segseg(K.wc, K.tcp, K.sh, K.el, c1, c2);
    d = ds - RC[2] - RC[0];
    if (cl && d < cl[3]) cl[3] = d;
    if (d < m) m = d;
    if (cost) {
      double h = hinge(d, eps, &dd);
      if (dd != 0) {
        *cost += h;
        if (g) {
          double L = 1e-9;
          for (i = 0; i < 3; i++) {
            n[i] = c1[i] - c2[i];
            L += n[i] * n[i];
          }
          L = sqrt(L);
          for (i = 0; i < 3; i++) n[i] /= L;
          V3 nm = {-n[0], -n[1], -n[2]};
          addg(&K, c1, n, 5, dd, g);
          addg(&K, c2, nm, 2, dd, g);
        }
      }
    }
  }
  return m;
}
double wp_clear(const Scene* s, const double* q, int kt, double* cl) {
  return wp(s, q, kt, 0, 0, NULL, NULL, cl);
}
static double bsp(int j, double x, const double* kn) {
  double N[NC + 3];
  int i, p;
  for (i = 0; i < NC + 3; i++) N[i] = (x >= kn[i] && x < kn[i + 1]) ? 1 : 0;
  if (x >= 1.0 - 1e-12) {
    for (i = 0; i < NC + 3; i++) N[i] = 0;
    N[NC - 1] = 1;
  }
  for (p = 1; p <= 3; p++)
    for (i = 0; i < NC + 3 - p; i++) {
      double a = kn[i + p] - kn[i], b = kn[i + p + 1] - kn[i + 1];
      N[i] = (a > 0 ? (x - kn[i]) / a * N[i] : 0) + (b > 0 ? (kn[i + p + 1] - x) / b * N[i + 1] : 0);
    }
  return N[j];
}
static int inited = 0;
static double KN[NC + 4];
void basis_row(double x, double* row) {
  for (int j = 0; j < NC; j++) row[j] = bsp(j, x, KN);
}
void init(void) {
  if (inited) return;
  inited = 1;
  int i, j, k;
  for (i = 0; i < NC + 4; i++) KN[i] = clampd((i - 3) / (double)(NC - 3), 0, 1);
  for (k = 0; k < NW; k++) basis_row(k / (double)(NW - 1), B[k]);
  memset(Rm, 0, sizeof Rm);
  for (k = 1; k < NW - 1; k++) {
    double v[NC];
    for (j = 0; j < NC; j++)
      v[j] = (B[k + 1][j] - 2 * B[k][j] + B[k - 1][j]) * (NW - 1) * (NW - 1) / (TH * TH);
    for (i = 0; i < NC; i++)
      for (j = 0; j < NC; j++) Rm[i][j] += v[i] * v[j] / (NW - 2);
  }
  double M[NF][2 * NF];
  for (i = 0; i < NF; i++)
    for (j = 0; j < NF; j++) {
      M[i][j] = Rm[i + 2][j + 2] + (i == j ? 1e-6 : 0);
      M[i][j + NF] = i == j;
    }
  for (i = 0; i < NF; i++) {
    double p = M[i][i];
    for (j = 0; j < 2 * NF; j++) M[i][j] /= p;
    for (k = 0; k < NF; k++)
      if (k != i) {
        double f = M[k][i];
        for (j = 0; j < 2 * NF; j++) M[k][j] -= f * M[i][j];
      }
  }
  double mx = 0;
  for (i = 0; i < NF; i++)
    for (j = 0; j < NF; j++) {
      Ainv[i][j] = M[i][j + NF];
      if (Ainv[i][j] > mx) mx = Ainv[i][j];
    }
  for (i = 0; i < NF; i++)
    for (j = 0; j < NF; j++) Ainv[i][j] /= mx;
  for (i = 0; i < NF; i++)
    for (j = 0; j <= i; j++) {
      double s = Ainv[i][j];
      for (k = 0; k < j; k++) s -= Lch[i][k] * Lch[j][k];
      Lch[i][j] = i == j ? sqrt(s + 1e-9) : s / Lch[j][j];
    }
}
void get_mats(double* b, double* ai, double* l) {
  memcpy(b, B, sizeof B);
  memcpy(ai, Ainv, sizeof Ainv);
  memcpy(l, Lch, sizeof Lch);
}
static void expand(const double* P, double Q[NW][6]) {
  for (int k = 0; k < NW; k++)
    for (int j = 0; j < 6; j++) {
      double s = 0;
      for (int i = 0; i < NC; i++) s += B[k][i] * P[i * 6 + j];
      Q[k][j] = s;
    }
}
// trajectory cost gradient on control points. ws smooth, wc collision. returns min raw clearance
double costgrad(const Scene* s, const double* P, double eps, int useinf, double ws, double wc, double* G,
                double* parts) {
  double Q[NW][6];
  expand(P, Q);
  double gq[NW][6];
  memset(gq, 0, sizeof gq);
  double cc = 0, m = 1e9, cl = 0, cv = 0;
  int k, i, j;
  const double h = TH / (NW - 1);
  for (k = 0; k < NW; k++) {
    double d = wp(s, Q[k], k, eps, useinf, &cc, G ? gq[k] : NULL, NULL);
    if (d < m) m = d;
    for (j = 0; j < 6; j++) {
      double o = Q[k][j] > QMAX[j] - .03 ? Q[k][j] - QMAX[j] + .03
                                         : (Q[k][j] < QMIN[j] + .03 ? Q[k][j] - QMIN[j] - .03 : 0);
      cl += o * o;
      gq[k][j] += 4 * o;
    }
  }
  for (k = 0; k < NW - 1; k++)
    for (j = 0; j < 6; j++) {
      double v = (Q[k + 1][j] - Q[k][j]) / h, L = .92 * VMAX[j];
      double o = v > L ? v - L : (v < -L ? v + L : 0);
      if (o != 0) {
        cv += o * o * .1;
        double g = .2 * o / h / wc * .5;
        gq[k + 1][j] += g;
        gq[k][j] -= g;
      }
    }
  double sm = 0;
  if (G) memset(G, 0, sizeof(double) * NC * 6);
  for (j = 0; j < 6; j++)
    for (i = 0; i < NC; i++) {
      double v = 0;
      for (k = 0; k < NC; k++) v += Rm[i][k] * P[k * 6 + j];
      sm += v * P[i * 6 + j];
      if (G) G[i * 6 + j] += ws * 2 * v;
    }
  if (G)
    for (i = 0; i < NC; i++)
      for (k = 0; k < NW; k++)
        if (B[k][i] != 0)
          for (j = 0; j < 6; j++) G[i * 6 + j] += wc * B[k][i] * gq[k][j];
  if (parts) {
    parts[0] = cc;
    parts[1] = sm;
    parts[2] = cl;
    parts[3] = cv;
  }
  return m;
}
void costgrad_batch(const Scene* s, const double* P, int n, double eps, int useinf, double ws, double wc,
                    double* G, double* cost) {
  for (int i = 0; i < n; i++) {
    double p[4];
    costgrad(s, P + i * 96, eps, useinf, ws, wc, G + i * 96, p);
    cost[i] = p[0];
  }
}
// metrics of sampled trajectory Q[NW]: out[0..3]=class clearances,4 joint viol,5 vel viol ratio,6 acc ratio,7
// joint path len,8 tcp len,9 rms acc, 10 rms jerk, 11 min inflated dyn clearance,12 argmin k
static void metrics_Q(const Scene* s, double Q[NW][6], double* o) {
  int k, j, i;
  double h = TH / (NW - 1);
  for (i = 0; i < 4; i++) o[i] = 1e9;
  for (i = 4; i < 13; i++) o[i] = 0;
  o[11] = 1e9;
  double mm = 1e9;
  V3 pt = {0};
  for (k = 0; k < NW; k++) {
    double cl[4];
    double d = wp(s, Q[k], k, 0, 0, NULL, NULL, cl);
    for (i = 0; i < 4; i++)
      if (cl[i] < o[i]) o[i] = cl[i];
    if (d < mm) {
      mm = d;
      o[12] = k;
    }
    double im = 0;
    for (i = 0; i < s->nd; i++)
      if (s->infl[i][k] > im) im = s->infl[i][k];
    if (cl[0] - im < o[11]) o[11] = cl[0] - im;
    for (j = 0; j < 6; j++)
      if (Q[k][j] > QMAX[j] + 1e-6 || Q[k][j] < QMIN[j] - 1e-6) o[4] = 1;
    Kin K;
    fk(Q[k], &K);
    if (k) {
      double l = 0, t = 0;
      for (j = 0; j < 6; j++) {
        double v = Q[k][j] - Q[k - 1][j];
        l += v * v;
        double r = fabs(v) / h / VMAX[j];
        if (r > o[5]) o[5] = r;
      }
      for (i = 0; i < 3; i++) t += (K.tcp[i] - pt[i]) * (K.tcp[i] - pt[i]);
      o[7] += sqrt(l);
      o[8] += sqrt(t);
    }
    memcpy(pt, K.tcp, 24);
  }
  double a = 0, je = 0;
  for (k = 1; k < NW - 1; k++)
    for (j = 0; j < 6; j++) {
      double v = (Q[k + 1][j] - 2 * Q[k][j] + Q[k - 1][j]) / h / h;
      a += v * v;
      double r = fabs(v) / AMAX[j];
      if (r > o[6]) o[6] = r;
    }
  for (k = 1; k < NW - 2; k++)
    for (j = 0; j < 6; j++) {
      double v = (Q[k + 2][j] - 3 * Q[k + 1][j] + 3 * Q[k][j] - Q[k - 1][j]) / h / h / h;
      je += v * v;
    }
  o[9] = sqrt(a / (NW - 2));
  o[10] = sqrt(je / (NW - 3));
}
void metrics(const Scene* s, const double* P, int n, double* o) {
  for (int i = 0; i < n; i++) {
    double Q[NW][6];
    expand(P + i * 96, Q);
    metrics_Q(s, Q, o + 13 * i);
  }
}
void metrics_traj(const Scene* s, const double* Q, double* o) {
  double q[NW][6];
  memcpy(q, Q, sizeof q);
  metrics_Q(s, q, o);
}
// dense check against true motion sampled on ND points; returns min clearance, class, time idx
double dense(const double* Q, int nd_t, const Scene* stat, int nobs, const double* rad, const double* pos,
             double* out) {  // pos [nobs][nd_t][3], Q [nd_t][6]
  Scene s;
  s.ns = stat->ns;
  memcpy(s.st, stat->st, sizeof s.st);
  s.nd = nobs;
  double m = 1e9;
  int i, k;
  for (i = 0; i < nobs; i++) s.rad[i] = rad[i];
  for (i = 0; i < 4; i++) out[i] = 1e9;
  out[4] = -1;
  for (k = 0; k < nd_t; k++) {
    double cl[4];
    for (i = 0; i < nobs; i++) memcpy(s.p[i][0], pos + (i * nd_t + k) * 3, 24);
    double d = wp(&s, Q + 6 * k, 0, 0, 0, NULL, NULL, cl);
    for (i = 0; i < 4; i++)
      if (cl[i] < out[i]) out[i] = cl[i];
    if (d < m) m = d;
    if (d <= 0 && out[4] < 0) out[4] = k;
  }
  return m;
}
// covariant gradient descent (CHOMP) on free control points [f0..NF); P in/out
int chomp(const Scene* s, double* P, int iters, double eps, double ws, double wc, double eta, int f0,
          double dstop) {
  int it, i, j, k;
  double G[NC * 6];
  for (it = 0; it < iters; it++) {
    double pr[4];
    double m = costgrad(s, P, eps, 1, ws, wc, G, pr);
    if (it >= 15 && m > dstop && pr[0] < 1e-4 && pr[2] == 0 && pr[3] == 0) break;
    for (j = 0; j < 6; j++) {
      double dP[NF];
      double mx = 0;
      for (i = f0; i < NF; i++) {
        double v = 0;
        for (k = f0; k < NF; k++) v += Ainv[i][k] * G[(k + 2) * 6 + j];
        dP[i] = eta * v;
        if (fabs(dP[i]) > mx) mx = fabs(dP[i]);
      }
      double sc = mx > .12 ? .12 / mx : 1;
      for (i = f0; i < NF; i++) P[(i + 2) * 6 + j] -= sc * dP[i];
    }
  }
  return it;
}
void chomp_batch(const Scene* s, double* P, int n, int iters, double eps, double ws, double wc, double eta,
                 int f0, double dstop, int* its) {
  for (int i = 0; i < n; i++) {
    int r = chomp(s, P + 96 * i, iters, eps, ws, wc, eta, f0, dstop);
    if (its) its[i] = r;
  }
}
static unsigned long long rs = 1;
void seed(unsigned long long x) { rs = x * 6364136223846793005ULL + 88172645463325252ULL; }
static double U(void) {
  rs ^= rs << 13;
  rs ^= rs >> 7;
  rs ^= rs << 17;
  return (rs >> 11) * (1.0 / 9007199254740992.0);
}
static double N01(void) { return sqrt(-2 * log(U() + 1e-300)) * cos(6.283185307179586 * U()); }
void rinit(const double* qs, const double* qg, int n, double sig, double* P) {
  for (int m = 0; m < n; m++)
    for (int j = 0; j < 6; j++) {
      double z[NF];
      for (int i = 0; i < NF; i++) z[i] = N01();
      for (int i = 0; i < NC; i++) {
        double x = 0;
        for (int t = 0; t < 3; t++) x += KN[i + 1 + t] / 3.;
        double u = x * x * x * (10 - 15 * x + 6 * x * x);
        double v = qs[j] + (qg[j] - qs[j]) * u;
        if (i < 2) v = qs[j];
        if (i >= NC - 2) v = qg[j];
        if (i >= 2 && i < NC - 2 && m > 0) {
          double w = 0;
          for (int k = 0; k <= i - 2; k++) w += Lch[i - 2][k] * z[k];
          v += sig * (j < 3 ? 1 : .8) * w;
        }
        P[m * 96 + i * 6 + j] = v;
      }
    }
}
// ---- space-time RRT*
#define RMAX 6000
static int edge(const Scene* s, const double* a, double ta, const double* b, double tb, double dm,
                int useinf) {
  double h = TH / (NW - 1);
  int n = (int)ceil((tb - ta) / (h * .5));
  double L = 0;
  for (int j = 0; j < 6; j++) {
    double v = fabs(b[j] - a[j]);
    if (v > L) L = v;
  }
  int n2 = (int)ceil(L / .06);
  if (n2 > n) n = n2;
  if (n < 1) n = 1;
  for (int i = 1; i <= n; i++) {
    double u = i / (double)n, q[6];
    for (int j = 0; j < 6; j++) q[j] = a[j] + u * (b[j] - a[j]);
    double t = (ta + u * (tb - ta)) / h;
    int k = (int)(t + .5);
    if (k >= NW) k = NW - 1;
    double cl[4];
    wp(s, q, k, 0, 0, NULL, NULL, cl);
    double im = 0;
    if (useinf)
      for (int o = 0; o < s->nd; o++)
        if (s->infl[o][k] > im) im = s->infl[o][k];
    if (cl[0] < dm + im || cl[1] < dm || cl[2] < .002 || cl[3] < .002) return 0;
  }
  return 1;
}
static int velok(const double* a, double ta, const double* b, double tb) {
  if (tb - ta < 1e-6) return 0;
  for (int j = 0; j < 6; j++)
    if (fabs(b[j] - a[j]) > .85 * VMAX[j] * (tb - ta)) return 0;
  return 1;
}
static double jd(const double* a, const double* b) {
  double s = 0;
  for (int j = 0; j < 6; j++) s += (a[j] - b[j]) * (a[j] - b[j]);
  return sqrt(s);
}
int rrtstar(const Scene* s, const double* qs, const double* qg, int iters, double dm, int useinf,
            double* Qout, int* nodes) {
  static double q[RMAX][6], t[RMAX], c[RMAX];
  static int par[RMAX];
  int n = 1, i, j, it;
  memcpy(q[0], qs, 48);
  t[0] = 0;
  c[0] = 0;
  par[0] = -1;
  int best = -1;
  double bc = 1e9;
  double lo[6], hi[6];
  for (j = 0; j < 6; j++) {
    double a = fmin(qs[j], qg[j]), b = fmax(qs[j], qg[j]);
    lo[j] = fmax(QMIN[j] + .02, a - 1.0);
    hi[j] = fmin(QMAX[j] - .02, b + 1.0);
  }
  for (it = 0; it < iters && n < RMAX - 1; it++) {
    double x[6], tx;
    if (U() < .1) {
      memcpy(x, qg, 48);
      tx = TH * (.5 + .5 * U());
    } else {
      tx = .1 + U() * (TH - .2);
      double u = tx / TH;
      int nr = U() < .4;
      for (j = 0; j < 6; j++)
        x[j] = nr ? clampd(qs[j] + u * (qg[j] - qs[j]) + .45 * N01(), lo[j], hi[j])
                  : lo[j] + U() * (hi[j] - lo[j]);
    }
    int nb = -1;
    double bd = 1e9;
    for (i = 0; i < n; i++)
      if (t[i] < tx - .05) {
        double d = jd(q[i], x) + .3 * (tx - t[i]);
        if (d < bd) {
          bd = d;
          nb = i;
        }
      }
    if (nb < 0) continue;
    double dt = tx - t[nb], sc = 1;
    if (dt > .6) sc = .6 / dt;
    double dl = jd(q[nb], x);
    if (dl * sc > .7) sc = .7 / dl;
    double y[6], ty;
    for (j = 0; j < 6; j++) y[j] = q[nb][j] + sc * (x[j] - q[nb][j]);
    ty = t[nb] + sc * dt;
    if (!velok(q[nb], t[nb], y, ty)) {
      double r = 1;
      for (j = 0; j < 6; j++) {
        double z = fabs(y[j] - q[nb][j]) / (.85 * VMAX[j] * (ty - t[nb]));
        if (z > r) r = z;
      }
      r *= 1.001;
      for (j = 0; j < 6; j++) y[j] = q[nb][j] + (y[j] - q[nb][j]) / r;
    }
    if (!edge(s, q[nb], t[nb], y, ty, dm, useinf)) continue;
    double rad = .9;
    int p = nb;
    double pc = c[nb] + jd(q[nb], y);
    for (i = 0; i < n; i++)
      if (i != nb && t[i] < ty && t[i] > ty - 1.0) {
        double d = jd(q[i], y);
        if (d < rad && c[i] + d < pc && velok(q[i], t[i], y, ty) && edge(s, q[i], t[i], y, ty, dm, useinf)) {
          pc = c[i] + d;
          p = i;
        }
      }
    memcpy(q[n], y, 48);
    t[n] = ty;
    c[n] = pc;
    par[n] = p;
    for (i = 1; i < n; i++)
      if (t[i] > ty && t[i] < ty + 1.0) {
        double d = jd(q[i], y);
        if (d < rad && pc + d < c[i] && velok(y, ty, q[i], t[i]) && edge(s, y, ty, q[i], t[i], dm, useinf)) {
          c[i] = pc + d;
          par[i] = n;
        }
      }
    double dg = jd(y, qg);
    if (pc + dg < bc && velok(y, ty, qg, TH) && edge(s, y, ty, qg, TH, dm, useinf)) {
      bc = pc + dg;
      best = n;
    }
    n++;
  }
  *nodes = n;
  if (best < 0) return 0;
  static double W[RMAX][6], Tt[RMAX];
  int m = 0;
  for (i = best; i >= 0; i = par[i]) {
    memcpy(W[m], q[i], 48);
    Tt[m] = t[i];
    m++;
  }
  for (i = 0; i < m / 2; i++) {
    double z[6];
    memcpy(z, W[i], 48);
    memcpy(W[i], W[m - 1 - i], 48);
    memcpy(W[m - 1 - i], z, 48);
    double zt = Tt[i];
    Tt[i] = Tt[m - 1 - i];
    Tt[m - 1 - i] = zt;
  }
  memcpy(W[m], qg, 48);
  Tt[m] = TH;
  m++;
  for (it = 0; it < 150 && m > 2; it++) {
    int a = (int)(U() * (m - 1)), b = a + 2 + (int)(U() * 3);
    if (b >= m) continue;
    if (velok(W[a], Tt[a], W[b], Tt[b]) && edge(s, W[a], Tt[a], W[b], Tt[b], dm, useinf)) {
      int r = b - a - 1;
      for (i = a + 1; i < m - r; i++) {
        memcpy(W[i], W[i + r], 48);
        Tt[i] = Tt[i + r];
      }
      m -= r;
    }
  }
  int seg = 0;
  for (i = 0; i < NW; i++) {
    double T = i * TH / (NW - 1);
    while (seg < m - 2 && Tt[seg + 1] < T) seg++;
    double u = clampd((T - Tt[seg]) / (Tt[seg + 1] - Tt[seg]), 0, 1);
    for (j = 0; j < 6; j++) Qout[i * 6 + j] = W[seg][j] + u * (W[seg + 1][j] - W[seg][j]);
  }
  return m;
}
// ---- MPC step: state q,v at waypoint index k0; horizon H waypoints; optimise accelerations U_[H/2][6] (held
// for 2 waypoints)
#define HM 20
double mpc(const Scene* s, const double* q0, const double* v0, int k0, const double* qg, int iters,
           double eps, double wcol, double* Ua, double* Qn) {
  double h = TH / (NW - 1);
  int nb = HM / 2, it, i, j, k;
  double best = 1e18, bU[HM / 2 * 6];
  static double mom[HM / 2 * 6], vel[HM / 2 * 6];
  memset(mom, 0, sizeof mom);
  memset(vel, 0, sizeof vel);
  double Q[HM + 1][6], Vv[HM + 1][6];
  for (it = 0; it <= iters; it++) {
    memcpy(Q[0], q0, 48);
    memcpy(Vv[0], v0, 48);
    double J = 0;
    double gq[HM + 1][6], gv[HM + 1][6];
    memset(gq, 0, sizeof gq);
    memset(gv, 0, sizeof gv);
    double gU[HM / 2 * 6];
    for (k = 0; k < HM; k++)
      for (j = 0; j < 6; j++) {
        double a = Ua[(k / 2) * 6 + j];
        Vv[k + 1][j] = Vv[k][j] + h * a;
        Q[k + 1][j] = Q[k][j] + h * Vv[k][j] + .5 * h * h * a;
      }
    for (k = 1; k <= HM; k++) {
      int kt = k0 + k;
      if (kt >= NW) kt = NW - 1;
      double cc = 0, gg[6] = {0};
      wp(s, Q[k], kt, eps, 1, &cc, gg, NULL);
      J += wcol * cc;
      for (j = 0; j < 6; j++) gq[k][j] += wcol * gg[j];
      double rem = (NW - 1 - k0) * h, u = rem > 1e-9 ? clampd(k * h / rem, 0, 1) : 1;
      double tt = u;
      for (j = 0; j < 6; j++) {
        double ref = q0[j] + (qg[j] - q0[j]) * tt;
        double w = k == HM ? 6.0 : .25;
        if (kt >= NW - 1) w *= 8;
        double e = Q[k][j] - ref;
        J += w * e * e;
        gq[k][j] += 2 * w * e;
        double o = Vv[k][j] > .9 * VMAX[j] ? Vv[k][j] - .9 * VMAX[j]
                                           : (Vv[k][j] < -.9 * VMAX[j] ? Vv[k][j] + .9 * VMAX[j] : 0);
        J += 5 * o * o;
        gv[k][j] += 10 * o;
        if (kt >= NW - 1) {
          J += .5 * Vv[k][j] * Vv[k][j];
          gv[k][j] += Vv[k][j];
        }
        o = Q[k][j] > QMAX[j] - .03 ? Q[k][j] - QMAX[j] + .03
                                    : (Q[k][j] < QMIN[j] + .03 ? Q[k][j] - QMIN[j] - .03 : 0);
        J += 50 * o * o;
        gq[k][j] += 100 * o;
      }
    }
    for (i = 0; i < nb * 6; i++) {
      J += 2e-4 * Ua[i] * Ua[i];
      gU[i] = 4e-4 * Ua[i];
    }
    double lq[6] = {0}, lv[6] = {0};
    for (k = HM; k >= 1; k--)
      for (j = 0; j < 6; j++) {
        lq[j] += gq[k][j];
        lv[j] += gv[k][j];
        gU[((k - 1) / 2) * 6 + j] += lv[j] * h + lq[j] * .5 * h * h;
        lv[j] += h * lq[j];
      }
    if (J < best) {
      best = J;
      memcpy(bU, Ua, sizeof bU);
    }
    if (it == iters) break;
    double b1 = 1, b2 = 1;
    for (i = 0; i <= it; i++) {
      b1 *= .85;
      b2 *= .99;
    }
    for (i = 0; i < nb * 6; i++) {
      mom[i] = .85 * mom[i] + .15 * gU[i];
      vel[i] = .99 * vel[i] + .01 * gU[i] * gU[i];
      Ua[i] -= 1.0 * (mom[i] / (1 - b1)) / (sqrt(vel[i] / (1 - b2)) + 1e-8);
      Ua[i] = clampd(Ua[i], -.9 * AMAX[i % 6], .9 * AMAX[i % 6]);
    }
  }
  memcpy(Ua, bU, sizeof bU);
  memcpy(Q[0], q0, 48);
  memcpy(Vv[0], v0, 48);
  for (k = 0; k < HM; k++)
    for (j = 0; j < 6; j++) {
      double a = Ua[(k / 2) * 6 + j];
      Vv[k + 1][j] = Vv[k][j] + h * a;
      Q[k + 1][j] = Q[k][j] + h * Vv[k][j] + .5 * h * h * a;
    }
  for (k = 0; k <= HM; k++) {
    memcpy(Qn + k * 12, Q[k], 48);
    memcpy(Qn + k * 12 + 6, Vv[k], 48);
  }
  return best;
}
int scene_size(void) { return sizeof(Scene); }

// share of K sampled obstacle futures that touch the moving links; S [K][nd][NR][3] single precision, NR
// waypoints every 2nd grid point
#define NR 33
void risk_mc(const double* P, int n, int K, int nd, const double* rad, const float* S, int k0, double* p,
             double* soft) {
  for (int m = 0; m < n; m++) {
    double Q[NW][6];
    expand(P + 96 * m, Q);
    float a[NR][3][3], d[NR][3][3], il[NR][3];
    for (int k = 0; k < NR; k++) {
      Kin X;
      fk(Q[2 * k], &X);
      const double *A[3] = {X.sh, X.ea, X.wc}, *Bb[3] = {X.el, X.wc, X.tcp};
      for (int c = 0; c < 3; c++) {
        float l = 0;
        for (int i = 0; i < 3; i++) {
          a[k][c][i] = A[c][i];
          d[k][c][i] = Bb[c][i] - A[c][i];
          l += d[k][c][i] * d[k][c][i];
        }
        il[k][c] = 1.f / l;
      }
    }
    int hit = 0;
    double sf = 0;
    for (int s = 0; s < K; s++) {
      float mn = 1e9f;
      for (int o = 0; o < nd; o++) {
        const float* q = S + ((size_t)(s * nd + o) * NR) * 3;
        for (int k = k0; k < NR; k++)
          for (int c = 0; c < 3; c++) {
            float w0 = q[3 * k] - a[k][c][0], w1 = q[3 * k + 1] - a[k][c][1], w2 = q[3 * k + 2] - a[k][c][2];
            float t = (w0 * d[k][c][0] + w1 * d[k][c][1] + w2 * d[k][c][2]) * il[k][c];
            t = t < 0 ? 0 : (t > 1 ? 1 : t);
            w0 -= t * d[k][c][0];
            w1 -= t * d[k][c][1];
            w2 -= t * d[k][c][2];
            float g = sqrtf(w0 * w0 + w1 * w1 + w2 * w2) - (float)(RC[c] + rad[o]);
            if (g < mn) mn = g;
          }
      }
      if (mn <= 0) hit++;
      sf += mn < .03f ? (mn < 0 ? 1. : (1 - mn / .03)) : 0;
    }
    p[m] = hit / (double)K;
    soft[m] = sf / K;
  }
}
