// Fused SMEM-cached CUDA physics & exact GJK kernels for XLand 2.0 via XLA FFI.
//
// Exports two XLA FFI handlers:
//   1. xland_compute_entity_distances_cuda:
//      Exact symmetric (N+1, N+1) surface & center distance matrices via 8-vertex
//      polytope GJK + sphere/capsule inflation radii, skipping inactive pairs and
//      early-exiting on GJK convergence.
//   2. xland_step_physics_cuda:
//      Full fused SMEM port of JAXPhysicsBackend.step_physics (1 warp / 32 threads
//      per environment): gaze raycast grab, spring-damper held object, drop/throw,
//      player locomotion/jump/gravity, static floor/perimeter/box/ramp SDF contacts,
//      dynamic player-object & object-object contacts (sphere-any, 15-axis OBB-OBB
//      SAT, pyramid-any vertex+center SDF with opposing-normal guard), Jacobi PGS
//      impulse iterations, velocity clamps, position/quaternion integration,
//      split-impulse projection, arena containment clamps, sleep damping, and fused
//      final (N+1, N+1) GJK surface distance matrix.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kMaxBoxes = 64;
constexpr int kMaxRamps = 32;
constexpr int kMaxObjsGjk = 32;
constexpr int kMaxTotGjk = kMaxObjsGjk + 1;
constexpr int kMaxObjsPhys = 24;
constexpr int kMaxTotPhys = kMaxObjsPhys + 1;
constexpr int kMaxPairs = 32;

constexpr int kShapeWall = 1;
constexpr int kShapeCube = 2;
constexpr int kShapeSphere = 3;
constexpr int kShapePyramid = 4;

constexpr float kCubeHalfX = 0.30f;
constexpr float kCubeHalfY = 0.30f;
constexpr float kCubeHalfZ = 0.30f;
constexpr float kSphereRadius = 0.30f;
constexpr float kPyrHalfBase = 0.30f;
constexpr float kPyrHalfHeight = 0.30f;
constexpr float kWallHalfX = 0.15f;
constexpr float kWallHalfY = 0.65f;
constexpr float kWallHalfZ = 0.75f;

constexpr float kCubeMass = 2.5f;
constexpr float kWallMass = 6.0f;
constexpr float kPlayerMass = 20.0f;

constexpr float kParkingPosZ = -50.0f;
constexpr float kSentinelDist = 1e6f;
constexpr float kGravity = 9.81f;
constexpr float kTMiss = 1e9f;
constexpr float kEps = 1e-8f;
constexpr float kEpsNorm = 1e-12f;

struct Vec3 {
  float x, y, z;
};

__device__ __forceinline__ Vec3 v3(float x, float y, float z) {
  return {x, y, z};
}
__device__ __forceinline__ Vec3 operator+(Vec3 a, Vec3 b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__device__ __forceinline__ Vec3 operator-(Vec3 a, Vec3 b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ __forceinline__ Vec3 operator-(Vec3 a) {
  return {-a.x, -a.y, -a.z};
}
__device__ __forceinline__ Vec3 operator*(float s, Vec3 a) {
  return {s * a.x, s * a.y, s * a.z};
}
__device__ __forceinline__ Vec3 operator*(Vec3 a, float s) {
  return {a.x * s, a.y * s, a.z * s};
}
__device__ __forceinline__ float dot3(Vec3 a, Vec3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ Vec3 cross3(Vec3 a, Vec3 b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}
__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}
__device__ __forceinline__ Vec3 clamp_norm3(Vec3 v, float max_n) {
  float sq = dot3(v, v);
  if (sq > kEpsNorm) {
    float n = sqrtf(sq);
    if (n > max_n) {
      float s = max_n / n;
      return {v.x * s, v.y * s, v.z * s};
    }
  }
  return v;
}

__device__ __forceinline__ int slot_shape_of(
    int idx, int n_cubes, int n_spheres, int n_pyramids) {
  if (idx < n_cubes) return kShapeCube;
  if (idx < n_cubes + n_spheres) return kShapeSphere;
  if (idx < n_cubes + n_spheres + n_pyramids) return kShapePyramid;
  return kShapeWall;
}

__device__ __forceinline__ void safe_quat_normalize(
    float& w, float& x, float& y, float& z) {
  float sq = w * w + x * x + y * y + z * z;
  if (sq > kEpsNorm) {
    float inv = rsqrtf(sq);
    w *= inv;
    x *= inv;
    y *= inv;
    z *= inv;
  } else {
    w = 1.0f;
    x = 0.0f;
    y = 0.0f;
    z = 0.0f;
  }
}

__device__ __forceinline__ void safe_quat_to_mat(
    float w, float x, float y, float z, float R[9]) {
  safe_quat_normalize(w, x, y, z);
  float xx = x * x, yy = y * y, zz = z * z;
  float xy = x * y, xz = x * z, yz = y * z;
  float wx = w * x, wy = w * y, wz = w * z;
  R[0] = 1.0f - 2.0f * (yy + zz);
  R[1] = 2.0f * (xy - wz);
  R[2] = 2.0f * (xz + wy);
  R[3] = 2.0f * (xy + wz);
  R[4] = 1.0f - 2.0f * (xx + zz);
  R[5] = 2.0f * (yz - wx);
  R[6] = 2.0f * (xz - wy);
  R[7] = 2.0f * (yz + wx);
  R[8] = 1.0f - 2.0f * (xx + yy);
}

__device__ __forceinline__ Vec3 mat3_mul(const float R[9], Vec3 v) {
  return {
      R[0] * v.x + R[1] * v.y + R[2] * v.z,
      R[3] * v.x + R[4] * v.y + R[5] * v.z,
      R[6] * v.x + R[7] * v.y + R[8] * v.z,
  };
}

__device__ __forceinline__ Vec3 mat3_tmul(const float R[9], Vec3 v) {
  return {
      R[0] * v.x + R[3] * v.y + R[6] * v.z,
      R[1] * v.x + R[4] * v.y + R[7] * v.z,
      R[2] * v.x + R[5] * v.y + R[8] * v.z,
  };
}

__device__ __forceinline__ Vec3 sym3_mul(const float I[6], Vec3 v) {
  // I = [xx, xy, xz, yy, yz, zz]
  return {
      I[0] * v.x + I[1] * v.y + I[2] * v.z,
      I[1] * v.x + I[3] * v.y + I[4] * v.z,
      I[2] * v.x + I[4] * v.y + I[5] * v.z,
  };
}

// =============================================================================
// Exact 8-Vertex Polytope GJK Helpers (matching geometry.py)
// =============================================================================
__device__ __forceinline__ void build_entity_verts(
    int shp, Vec3 pos, const float R[9],
    float verts[8][3], float& rad, uint8_t& n_uniq) {
  if (shp == kShapeSphere) {
    rad = kSphereRadius;
    n_uniq = 1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      verts[k][0] = pos.x;
      verts[k][1] = pos.y;
      verts[k][2] = pos.z;
    }
    return;
  }
  rad = 0.0f;
  if (shp == kShapePyramid) {
    n_uniq = 5;
    const float lv[5][3] = {
        {-0.30f, -0.30f, -0.30f},
        { 0.30f, -0.30f, -0.30f},
        { 0.30f,  0.30f, -0.30f},
        {-0.30f,  0.30f, -0.30f},
        { 0.00f,  0.00f,  0.30f},
    };
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      Vec3 w = pos + mat3_mul(R, v3(lv[k][0], lv[k][1], lv[k][2]));
      verts[k][0] = w.x;
      verts[k][1] = w.y;
      verts[k][2] = w.z;
    }
#pragma unroll
    for (int k = 5; k < 8; ++k) {
      verts[k][0] = verts[4][0];
      verts[k][1] = verts[4][1];
      verts[k][2] = verts[4][2];
    }
    return;
  }
  // Cube or Wall
  n_uniq = 8;
  float hx = (shp == kShapeWall) ? kWallHalfX : kCubeHalfX;
  float hy = (shp == kShapeWall) ? kWallHalfY : kCubeHalfY;
  float hz = (shp == kShapeWall) ? kWallHalfZ : kCubeHalfZ;
  const float sx[8] = {-1, 1, 1, -1, -1, 1, 1, -1};
  const float sy[8] = {-1, -1, 1, 1, -1, -1, 1, 1};
  const float sz[8] = {-1, -1, -1, -1, 1, 1, 1, 1};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    Vec3 w = pos + mat3_mul(R, v3(sx[k] * hx, sy[k] * hy, sz[k] * hz));
    verts[k][0] = w.x;
    verts[k][1] = w.y;
    verts[k][2] = w.z;
  }
}

__device__ __forceinline__ void build_player_verts(
    Vec3 p_pos, float player_radius, float player_height,
    float verts[8][3], float& rad, uint8_t& n_uniq) {
  float hl = fmaxf(0.0f, 0.5f * player_height - player_radius);
  rad = player_radius;
  n_uniq = (hl > 0.0f) ? 2 : 1;
  verts[0][0] = p_pos.x;
  verts[0][1] = p_pos.y;
  verts[0][2] = p_pos.z - hl;
#pragma unroll
  for (int k = 1; k < 8; ++k) {
    verts[k][0] = p_pos.x;
    verts[k][1] = p_pos.y;
    verts[k][2] = p_pos.z + hl;
  }
}

__device__ __forceinline__ Vec3 gjk_support(
    const float va[8][3], int na,
    const float vb[8][3], int nb,
    Vec3 dir) {
  int best_a = 0;
  float max_a = va[0][0] * dir.x + va[0][1] * dir.y + va[0][2] * dir.z;
  for (int k = 1; k < na; ++k) {
    float d = va[k][0] * dir.x + va[k][1] * dir.y + va[k][2] * dir.z;
    if (d > max_a) {
      max_a = d;
      best_a = k;
    }
  }
  int best_b = 0;
  float min_b = vb[0][0] * dir.x + vb[0][1] * dir.y + vb[0][2] * dir.z;
  for (int k = 1; k < nb; ++k) {
    float d = vb[k][0] * dir.x + vb[k][1] * dir.y + vb[k][2] * dir.z;
    if (d < min_b) {
      min_b = d;
      best_b = k;
    }
  }
  return v3(va[best_a][0] - vb[best_b][0],
            va[best_a][1] - vb[best_b][1],
            va[best_a][2] - vb[best_b][2]);
}

__device__ __forceinline__ Vec3 closest_on_segment(
    Vec3 a, Vec3 b, Vec3 pts[4], int& n_v) {
  Vec3 ab = b - a;
  float denom = dot3(ab, ab);
  float t = (denom > 1e-12f) ? clampf(-dot3(a, ab) / denom, 0.0f, 1.0f) : 0.0f;
  Vec3 v = a + t * ab;
  if (t > 1e-6f && t < 1.0f - 1e-6f) {
    pts[0] = a;
    pts[1] = b;
    n_v = 2;
  } else {
    pts[0] = (t >= 1.0f - 1e-6f) ? b : a;
    n_v = 1;
  }
  return v;
}

__device__ __forceinline__ Vec3 closest_on_triangle(
    Vec3 a, Vec3 b, Vec3 c, Vec3 pts[4], int& n_v) {
  Vec3 p_ab[4], p_ac[4], p_bc[4];
  int n_ab, n_ac, n_bc;
  Vec3 v_ab = closest_on_segment(a, b, p_ab, n_ab);
  Vec3 v_ac = closest_on_segment(a, c, p_ac, n_ac);
  Vec3 v_bc = closest_on_segment(b, c, p_bc, n_bc);
  float d2_ab = dot3(v_ab, v_ab);
  float d2_ac = dot3(v_ac, v_ac);
  float d2_bc = dot3(v_bc, v_bc);

  Vec3 ab = b - a;
  Vec3 ac = c - a;
  Vec3 n = cross3(ab, ac);
  float n_sq = dot3(n, n);
  float area_scale = dot3(ab, ab) * dot3(ac, ac);
  bool non_deg = n_sq > 1e-12f * fmaxf(area_scale, 1e-12f);

  float d2_face = 1e12f;
  Vec3 p_plane = a;
  if (non_deg) {
    p_plane = (dot3(a, n) / n_sq) * n;
    Vec3 ap = p_plane - a;
    float w_c = dot3(cross3(ab, ap), n) / n_sq;
    float w_b = dot3(cross3(ap, ac), n) / n_sq;
    float w_a = 1.0f - w_b - w_c;
    if (w_a >= 0.0f && w_b >= 0.0f && w_c >= 0.0f) {
      d2_face = dot3(p_plane, p_plane);
    }
  }

  // Pick minimum across [ab, ac, bc, face]
  float best_d2 = d2_ab;
  int best = 0;
  if (d2_ac < best_d2) { best_d2 = d2_ac; best = 1; }
  if (d2_bc < best_d2) { best_d2 = d2_bc; best = 2; }
  if (d2_face < best_d2) { best = 3; }

  if (best == 0) {
    pts[0] = p_ab[0]; pts[1] = p_ab[1]; n_v = n_ab; return v_ab;
  } else if (best == 1) {
    pts[0] = p_ac[0]; pts[1] = p_ac[1]; n_v = n_ac; return v_ac;
  } else if (best == 2) {
    pts[0] = p_bc[0]; pts[1] = p_bc[1]; n_v = n_bc; return v_bc;
  } else {
    pts[0] = a; pts[1] = b; pts[2] = c; n_v = 3; return p_plane;
  }
}

__device__ __forceinline__ bool face_outside_origin(
    Vec3 p0, Vec3 p1, Vec3 p2, Vec3 opp) {
  Vec3 n = cross3(p1 - p0, p2 - p0);
  if (dot3(n, opp - p0) > 0.0f) n = -n;
  return dot3(n, -p0) > 1e-12f;
}

__device__ __forceinline__ Vec3 closest_on_tetrahedron(
    Vec3 a, Vec3 b, Vec3 c, Vec3 d,
    Vec3 pts[4], int& n_v, bool& origin_inside) {
  float vol = fabsf(dot3(d - a, cross3(b - a, c - a)));
  bool deg = (vol <= 1e-12f);
  bool out_abc = face_outside_origin(a, b, c, d);
  bool out_acd = face_outside_origin(a, c, d, b);
  bool out_adb = face_outside_origin(a, d, b, c);
  bool out_bcd = face_outside_origin(b, c, d, a);
  origin_inside = (!deg) && !(out_abc || out_acd || out_adb || out_bcd);
  if (origin_inside) {
    pts[0] = a; pts[1] = b; pts[2] = c; pts[3] = d;
    n_v = 4;
    return v3(0.0f, 0.0f, 0.0f);
  }

  float best_d2 = 1e12f;
  Vec3 best_v = a;
  Vec3 best_p[4] = {a, b, c, d};
  int best_n = 1;

  auto try_face = [&](bool active, Vec3 f0, Vec3 f1, Vec3 f2) {
    if (!active) return;
    Vec3 tp[4];
    int tn;
    Vec3 tv = closest_on_triangle(f0, f1, f2, tp, tn);
    float d2 = dot3(tv, tv);
    if (d2 < best_d2) {
      best_d2 = d2;
      best_v = tv;
      best_n = tn;
      best_p[0] = tp[0];
      best_p[1] = tp[1];
      best_p[2] = tp[2];
    }
  };
  try_face(out_abc || deg, a, b, c);
  try_face(out_acd || deg, a, c, d);
  try_face(out_adb || deg, a, d, b);
  try_face(out_bcd || deg, b, c, d);

  pts[0] = best_p[0];
  pts[1] = best_p[1];
  pts[2] = best_p[2];
  n_v = best_n;
  return best_v;
}

__device__ __forceinline__ float gjk_polytope_distance(
    const float va[8][3], int na,
    const float vb[8][3], int nb) {
  // Fast exact path for sphere-sphere (1 unique vertex each)
  if (na == 1 && nb == 1) {
    float dx = va[0][0] - vb[0][0];
    float dy = va[0][1] - vb[0][1];
    float dz = va[0][2] - vb[0][2];
    float d = sqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 0.0f));
    return (d < 1e-6f) ? 0.0f : d;
  }

  // Initial search direction from 8-vertex mean (matches geometry.py)
  Vec3 ca = v3(0.0f, 0.0f, 0.0f);
  Vec3 cb = v3(0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ca.x += va[k][0]; ca.y += va[k][1]; ca.z += va[k][2];
    cb.x += vb[k][0]; cb.y += vb[k][1]; cb.z += vb[k][2];
  }
  Vec3 d0 = 0.125f * (ca - cb);
  if (dot3(d0, d0) <= 1e-10f) {
    d0 = v3(1.0f, 0.0f, 0.0f);
  }

  Vec3 w0 = gjk_support(va, na, vb, nb, -d0);
  Vec3 v = w0;
  Vec3 simplex[4] = {w0, v3(0, 0, 0), v3(0, 0, 0), v3(0, 0, 0)};
  int n_v = 1;
  bool inside = false;

  for (int iter = 0; iter < 16; ++iter) {
    float v_sq = dot3(v, v);
    if (v_sq <= 1e-12f) break;
    Vec3 w = gjk_support(va, na, vb, nb, -v);
    float vw_diff = v_sq - dot3(v, w);
    float v_norm = sqrtf(v_sq);
    float w_norm = sqrtf(fmaxf(dot3(w, w), 0.0f));
    float tol = 1e-6f * v_norm * w_norm + 1e-12f;
    if (vw_diff <= tol) break;

    int ins = (n_v < 3) ? n_v : 3;
    simplex[ins] = w;

    Vec3 new_p[4];
    int new_n = 1;
    Vec3 new_v;
    bool hit_inside = false;
    if (n_v == 1) {
      new_v = closest_on_segment(simplex[0], simplex[1], new_p, new_n);
    } else if (n_v == 2) {
      new_v = closest_on_triangle(simplex[0], simplex[1], simplex[2], new_p, new_n);
    } else {
      new_v = closest_on_tetrahedron(
          simplex[0], simplex[1], simplex[2], simplex[3], new_p, new_n, hit_inside);
    }

    if (hit_inside) {
      inside = true;
      break;
    }
    float new_v_sq = dot3(new_v, new_v);
    if (new_v_sq >= v_sq - 1e-13f) break;

    v = new_v;
    n_v = new_n;
    simplex[0] = new_p[0];
    simplex[1] = new_p[1];
    simplex[2] = new_p[2];
    simplex[3] = new_p[3];
  }

  if (inside) return 0.0f;
  float dist = sqrtf(fmaxf(dot3(v, v), 0.0f));
  return (dist < 1e-6f) ? 0.0f : dist;
}

__device__ __forceinline__ void decode_upper_pair(int p, int& a, int& b) {
  // Maps 0 <= p < m*(m-1)/2 to unique (a, b) with 0 <= a < b < m
  int bi = (int)((1.0f + sqrtf(1.0f + 8.0f * (float)p)) * 0.5f);
  while (bi * (bi - 1) / 2 > p) --bi;
  while ((bi + 1) * bi / 2 <= p) ++bi;
  b = bi;
  a = p - bi * (bi - 1) / 2;
}

// =============================================================================
// Kernel 1: xland_compute_entity_distances_cuda
// =============================================================================
struct __align__(16) SharedGjk {
  float verts[kMaxTotGjk][8][3];
  float pos[kMaxTotGjk][3];
  float rad[kMaxTotGjk];
  uint8_t n_uniq[kMaxTotGjk];
  uint8_t active[kMaxTotGjk];
  uint8_t act_idx[kMaxTotGjk];
  int n_act;
};

__global__ void xland_compute_entity_distances_kernel(
    const float* __restrict__ player_pos,
    const float* __restrict__ obj_pos,
    const float* __restrict__ obj_quat,
    const bool* __restrict__ obj_active,
    float* __restrict__ surf_out,
    float* __restrict__ cent_out,
    int total_batch,
    int n_objs,
    int n_cubes,
    int n_spheres,
    int n_pyramids,
    float player_radius,
    float player_height) {
  int env_idx = blockIdx.x;
  if (env_idx >= total_batch) return;
  int tid = threadIdx.x;
  int n_tot = n_objs + 1;

  __shared__ SharedGjk sg;

  const float* p_ptr = player_pos + (size_t)env_idx * 3;
  const float* op_ptr = obj_pos + (size_t)env_idx * n_objs * 3;
  const float* oq_ptr = obj_quat + (size_t)env_idx * n_objs * 4;
  const bool* oa_ptr = obj_active + (size_t)env_idx * n_objs;

  if (tid < n_tot) {
    if (tid < n_objs) {
      bool act = oa_ptr[tid];
      sg.active[tid] = act ? 1 : 0;
      Vec3 p = v3(op_ptr[tid * 3 + 0], op_ptr[tid * 3 + 1], op_ptr[tid * 3 + 2]);
      sg.pos[tid][0] = p.x;
      sg.pos[tid][1] = p.y;
      sg.pos[tid][2] = p.z;
      if (act) {
        float R[9];
        safe_quat_to_mat(oq_ptr[tid * 4 + 0], oq_ptr[tid * 4 + 1],
                         oq_ptr[tid * 4 + 2], oq_ptr[tid * 4 + 3], R);
        int shp = slot_shape_of(tid, n_cubes, n_spheres, n_pyramids);
        build_entity_verts(shp, p, R, sg.verts[tid], sg.rad[tid], sg.n_uniq[tid]);
      } else {
        sg.rad[tid] = 0.0f;
        sg.n_uniq[tid] = 1;
      }
    } else {
      sg.active[tid] = 1;
      Vec3 p = v3(p_ptr[0], p_ptr[1], p_ptr[2]);
      sg.pos[tid][0] = p.x;
      sg.pos[tid][1] = p.y;
      sg.pos[tid][2] = p.z;
      build_player_verts(p, player_radius, player_height,
                         sg.verts[tid], sg.rad[tid], sg.n_uniq[tid]);
    }
  }
  __syncthreads();

  // Initialize output matrices to sentinel 1e6f (coalesced) & compact active list
  size_t mat_elems = (size_t)n_tot * (size_t)n_tot;
  float* s_env = surf_out + (size_t)env_idx * mat_elems;
  float* c_env = cent_out + (size_t)env_idx * mat_elems;
  for (int idx = tid; idx < (int)mat_elems; idx += blockDim.x) {
    s_env[idx] = kSentinelDist;
    c_env[idx] = kSentinelDist;
  }
  if (tid == 0) {
    int na = 0;
    for (int i = 0; i < n_tot; ++i) {
      if (sg.active[i]) sg.act_idx[na++] = (uint8_t)i;
    }
    sg.n_act = na;
  }
  __syncthreads();

  int n_act = sg.n_act;
  int n_pairs = n_act * (n_act - 1) / 2;
  for (int p = tid; p < n_pairs; p += blockDim.x) {
    int a, b;
    decode_upper_pair(p, a, b);
    int i = sg.act_idx[a];
    int j = sg.act_idx[b];

    float dx = sg.pos[i][0] - sg.pos[j][0];
    float dy = sg.pos[i][1] - sg.pos[j][1];
    float dz = sg.pos[i][2] - sg.pos[j][2];
    float d_cent = sqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 0.0f));

    float d_poly = gjk_polytope_distance(
        sg.verts[i], sg.n_uniq[i], sg.verts[j], sg.n_uniq[j]);
    float d_surf = fmaxf(d_poly - (sg.rad[i] + sg.rad[j]), 0.0f);

    s_env[i * n_tot + j] = d_surf;
    s_env[j * n_tot + i] = d_surf;
    c_env[i * n_tot + j] = d_cent;
    c_env[j * n_tot + i] = d_cent;
  }
}

ffi::Error ComputeEntityDistancesFfiImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> player_pos,
    ffi::Buffer<ffi::F32> obj_pos,
    ffi::Buffer<ffi::F32> obj_quat,
    ffi::Buffer<ffi::PRED> obj_active,
    ffi::ResultBuffer<ffi::F32> surf_out,
    ffi::ResultBuffer<ffi::F32> cent_out,
    int32_t n_objs,
    int32_t n_cubes,
    int32_t n_spheres,
    int32_t n_pyramids,
    float player_radius,
    float player_height) {
  if (n_objs <= 0 || n_objs > kMaxObjsGjk) {
    return ffi::Error::InvalidArgument("n_objs out of CUDA GJK limits (1..32).");
  }
  int64_t n_tot = (int64_t)n_objs + 1;
  int64_t total_elems = surf_out->element_count();
  int total_batch = (int)(total_elems / (n_tot * n_tot));
  if (total_batch <= 0) return ffi::Error::Success();

  constexpr int kThreads = 64;
  dim3 grid((unsigned int)total_batch);
  dim3 block(kThreads);
  xland_compute_entity_distances_kernel<<<grid, block, 0, stream>>>(
      player_pos.typed_data(),
      obj_pos.typed_data(),
      obj_quat.typed_data(),
      obj_active.typed_data(),
      surf_out->typed_data(),
      cent_out->typed_data(),
      total_batch,
      n_objs,
      n_cubes,
      n_spheres,
      n_pyramids,
      player_radius,
      player_height);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// =============================================================================
// Analytical SDF, Raycast, & OBB-OBB SAT Primitives for Physics Step
// =============================================================================
__device__ __forceinline__ Vec3 local_sample_pt(int shp, int s) {
  if (shp == kShapeSphere) return v3(0.0f, 0.0f, 0.0f);
  if (shp == kShapeCube) {
    static constexpr float kPts[10][3] = {
        {-0.30f, -0.30f, -0.30f}, { 0.30f, -0.30f, -0.30f},
        { 0.30f,  0.30f, -0.30f}, {-0.30f,  0.30f, -0.30f},
        {-0.30f, -0.30f,  0.30f}, { 0.30f, -0.30f,  0.30f},
        { 0.30f,  0.30f,  0.30f}, {-0.30f,  0.30f,  0.30f},
        { 0.00f,  0.00f, -0.30f}, { 0.00f,  0.00f,  0.30f},
    };
    return v3(kPts[s][0], kPts[s][1], kPts[s][2]);
  }
  if (shp == kShapeWall) {
    static constexpr float kPts[10][3] = {
        {-0.15f, -0.65f, -0.75f}, { 0.15f, -0.65f, -0.75f},
        { 0.15f,  0.65f, -0.75f}, {-0.15f,  0.65f, -0.75f},
        {-0.15f, -0.65f,  0.75f}, { 0.15f, -0.65f,  0.75f},
        { 0.15f,  0.65f,  0.75f}, {-0.15f,  0.65f,  0.75f},
        { 0.00f, -0.65f,  0.00f}, { 0.00f,  0.65f,  0.00f},
    };
    return v3(kPts[s][0], kPts[s][1], kPts[s][2]);
  }
  // Pyramid
  static constexpr float kPts[10][3] = {
      {-0.30f, -0.30f, -0.30f}, { 0.30f, -0.30f, -0.30f},
      { 0.30f,  0.30f, -0.30f}, {-0.30f,  0.30f, -0.30f},
      { 0.00f,  0.00f,  0.30f}, { 0.00f,  0.00f, -0.30f},
      { 0.00f, -0.30f, -0.30f}, { 0.30f,  0.00f, -0.30f},
      { 0.00f,  0.30f, -0.30f}, {-0.30f,  0.00f, -0.30f},
  };
  return v3(kPts[s][0], kPts[s][1], kPts[s][2]);
}

__device__ __forceinline__ void closest_point_aabb_local(
    Vec3 p, Vec3 half, Vec3& q_out, float& sd_out, Vec3& n_out) {
  Vec3 q = v3(clampf(p.x, -half.x, half.x),
              clampf(p.y, -half.y, half.y),
              clampf(p.z, -half.z, half.z));
  Vec3 diff = p - q;
  float dist_sq = dot3(diff, diff);
  if (dist_sq > 1e-12f) {
    float dist = sqrtf(dist_sq);
    q_out = q;
    sd_out = dist;
    n_out = (1.0f / dist) * diff;
    return;
  }
  float rx = half.x - fabsf(p.x);
  float ry = half.y - fabsf(p.y);
  float rz = half.z - fabsf(p.z);
  if (rx <= ry && rx <= rz) {
    float s = (p.x >= 0.0f) ? 1.0f : -1.0f;
    q_out = v3(s * half.x, p.y, p.z);
    sd_out = -rx;
    n_out = v3(s, 0.0f, 0.0f);
  } else if (ry <= rz) {
    float s = (p.y >= 0.0f) ? 1.0f : -1.0f;
    q_out = v3(p.x, s * half.y, p.z);
    sd_out = -ry;
    n_out = v3(0.0f, s, 0.0f);
  } else {
    float s = (p.z >= 0.0f) ? 1.0f : -1.0f;
    q_out = v3(p.x, p.y, s * half.z);
    sd_out = -rz;
    n_out = v3(0.0f, 0.0f, s);
  }
}

__device__ __forceinline__ void closest_point_pyramid_local(
    Vec3 p, Vec3& q_out, float& sd_out, Vec3& n_out) {
  constexpr float b = kPyrHalfBase;
  constexpr float h = kPyrHalfHeight;
  float inv_l = rsqrtf(4.0f * h * h + b * b);
  float nx = 2.0f * h * inv_l;
  float nz = b * inv_l;
  float d_side = b * h * inv_l;

  const Vec3 normals[5] = {
      {0.0f, 0.0f, -1.0f},
      {nx, 0.0f, nz},
      {-nx, 0.0f, nz},
      {0.0f, nx, nz},
      {0.0f, -nx, nz},
  };
  const float dists[5] = {h, d_side, d_side, d_side, d_side};

  int k_star = 0;
  float s_max = dot3(normals[0], p) - dists[0];
#pragma unroll
  for (int k = 1; k < 5; ++k) {
    float s = dot3(normals[k], p) - dists[k];
    if (s > s_max) {
      s_max = s;
      k_star = k;
    }
  }
  Vec3 n_in = normals[k_star];
  Vec3 q_in = p - s_max * n_in;
  if (s_max <= 0.0f) {
    q_out = q_in;
    sd_out = s_max;
    n_out = n_in;
    return;
  }
  Vec3 q_proj = v3(clampf(q_in.x, -b, b),
                   clampf(q_in.y, -b, b),
                   clampf(q_in.z, -h, h));
  Vec3 diff = p - q_proj;
  float d_sq = dot3(diff, diff);
  float d_out = sqrtf(fmaxf(d_sq, 1e-12f));
  q_out = q_proj;
  sd_out = d_out;
  n_out = (d_sq > 1e-12f) ? ((1.0f / d_out) * diff) : n_in;
}

__device__ __forceinline__ void closest_point_wedge_local(
    Vec3 p, Vec3 half, Vec3& q_out, float& sd_out, Vec3& n_out) {
  float u = p.x, v = p.y, w = p.z;
  float hx = fmaxf(half.x, 1e-5f);
  float hy = fmaxf(half.y, 1e-5f);
  float hz = fmaxf(half.z, 1e-5f);

  float inv_l = rsqrtf(hx * hx + hz * hz);
  float sx = -hz * inv_l;
  float sz = hx * inv_l;

  float s_all[5] = {-w - hz, u - hx, -v - hy, v - hy, sx * u + sz * w};
  int k_star = 0;
  float s_max = s_all[0];
#pragma unroll
  for (int k = 1; k < 5; ++k) {
    if (s_all[k] > s_max) {
      s_max = s_all[k];
      k_star = k;
    }
  }
  if (s_max <= 0.0f) {
    const Vec3 normals[5] = {
        {0.0f, 0.0f, -1.0f},
        {1.0f, 0.0f, 0.0f},
        {0.0f, -1.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {sx, 0.0f, sz},
    };
    n_out = normals[k_star];
    q_out = p - s_max * n_out;
    sd_out = s_max;
    return;
  }

  float q_v = clampf(v, -hy, hy);
  bool tri_inside = (s_all[0] <= 0.0f) && (s_all[1] <= 0.0f) && (s_all[4] <= 0.0f);
  float q_u = u, q_w = w;
  if (!tri_inside) {
    auto proj_seg = [&](float x0, float z0, float x1, float z1,
                        float& px, float& pz, float& d2) {
      float dx = x1 - x0, dz = z1 - z0;
      float den = fmaxf(dx * dx + dz * dz, kEpsNorm);
      float t = clampf(((u - x0) * dx + (w - z0) * dz) / den, 0.0f, 1.0f);
      px = x0 + t * dx;
      pz = z0 + t * dz;
      float ex = u - px, ez = w - pz;
      d2 = ex * ex + ez * ez;
    };
    float p0x, p0z, d0, p1x, p1z, d1, p2x, p2z, d2;
    proj_seg(-hx, -hz, hx, -hz, p0x, p0z, d0);
    proj_seg(hx, -hz, hx, hz, p1x, p1z, d1);
    proj_seg(hx, hz, -hx, -hz, p2x, p2z, d2);
    if (d0 <= d1 && d0 <= d2) {
      q_u = p0x; q_w = p0z;
    } else if (d1 <= d2) {
      q_u = p1x; q_w = p1z;
    } else {
      q_u = p2x; q_w = p2z;
    }
  }
  Vec3 q_ext = v3(q_u, q_v, q_w);
  Vec3 diff = p - q_ext;
  float dist_sq = dot3(diff, diff);
  float dist = sqrtf(fmaxf(dist_sq, kEpsNorm));
  q_out = q_ext;
  sd_out = dist;
  n_out = (dist_sq > kEpsNorm) ? ((1.0f / dist) * diff) : v3(sx, 0.0f, sz);
}

__device__ __forceinline__ float safe_inv_dir(float d) {
  float s = (d >= 0.0f) ? 1.0f : -1.0f;
  float ds = (fabsf(d) < kEps) ? (s * kEps) : d;
  return 1.0f / ds;
}

__device__ __forceinline__ float ray_aabb_hit_t(
    Vec3 o, Vec3 d, Vec3 pos, Vec3 half, float t_min, float t_max) {
  float ix = safe_inv_dir(d.x);
  float iy = safe_inv_dir(d.y);
  float iz = safe_inv_dir(d.z);
  float t1x = (pos.x - half.x - o.x) * ix;
  float t2x = (pos.x + half.x - o.x) * ix;
  float t1y = (pos.y - half.y - o.y) * iy;
  float t2y = (pos.y + half.y - o.y) * iy;
  float t1z = (pos.z - half.z - o.z) * iz;
  float t2z = (pos.z + half.z - o.z) * iz;
  float t_enter = fmaxf(fmaxf(fminf(t1x, t2x), fminf(t1y, t2y)), fminf(t1z, t2z));
  float t_exit  = fminf(fminf(fmaxf(t1x, t2x), fmaxf(t1y, t2y)), fmaxf(t1z, t2z));
  float t_hit = (t_enter > t_min) ? t_enter : t_exit;
  if (t_exit >= t_enter && t_hit > t_min && t_hit < t_max) return t_hit;
  return kTMiss;
}

__device__ __forceinline__ float ray_sphere_hit_t(
    Vec3 o, Vec3 d, Vec3 center, float radius, float t_min, float t_max) {
  Vec3 oc = o - center;
  float b = dot3(oc, d);
  Vec3 vp = oc - b * d;
  float disc = radius * radius - dot3(vp, vp);
  if (disc < 0.0f) return kTMiss;
  float sd = sqrtf(disc);
  float t0 = -b - sd;
  float t1 = -b + sd;
  float t_hit = (t0 > t_min) ? t0 : t1;
  return (t_hit > t_min && t_hit < t_max) ? t_hit : kTMiss;
}

__device__ __forceinline__ float ray_convex5_hit_t(
    Vec3 o, Vec3 d, const Vec3 normals[5], const float dists[5],
    float t_min, float t_max) {
  float t_enter = -kTMiss;
  float t_exit = kTMiss;
#pragma unroll
  for (int p = 0; p < 5; ++p) {
    float s = dot3(normals[p], o) - dists[p];
    float v = dot3(normals[p], d);
    if (fabsf(v) < kEps) {
      if (s > 0.0f) return kTMiss;
    } else {
      float tp = -s / v;
      if (v < -kEps) t_enter = fmaxf(t_enter, tp);
      if (v > kEps) t_exit = fminf(t_exit, tp);
    }
  }
  float t_hit = (t_enter > t_min) ? t_enter : t_exit;
  if (t_exit >= t_enter && t_hit > t_min && t_hit < t_max) return t_hit;
  return kTMiss;
}

__device__ __forceinline__ void sdf_entity_world(
    Vec3 pt_w, int shp, Vec3 pos, const float R[9], Vec3 tie_dir,
    float& sd_out, Vec3& n_world_out) {
  Vec3 pl = mat3_tmul(R, pt_w - pos);
  Vec3 q_dum, nl;
  if (shp == kShapeSphere) {
    float len_sq = dot3(pl, pl);
    float len_p = sqrtf(fmaxf(len_sq, 1e-12f));
    nl = (len_p > 1e-4f) ? ((1.0f / len_p) * pl) : tie_dir;
    sd_out = len_p - kSphereRadius;
  } else if (shp == kShapeWall) {
    closest_point_aabb_local(pl, v3(kWallHalfX, kWallHalfY, kWallHalfZ), q_dum, sd_out, nl);
  } else if (shp == kShapePyramid) {
    closest_point_pyramid_local(pl, q_dum, sd_out, nl);
  } else {
    closest_point_aabb_local(pl, v3(kCubeHalfX, kCubeHalfY, kCubeHalfZ), q_dum, sd_out, nl);
  }
  n_world_out = mat3_mul(R, nl);
}

__device__ __forceinline__ void closest_points_segments(
    Vec3 p0, Vec3 d0, float half0,
    Vec3 p1, Vec3 d1, float half1,
    Vec3& c0, Vec3& c1) {
  Vec3 r = p0 - p1;
  float a = dot3(d0, d0);
  float e = dot3(d1, d1);
  float f = dot3(d1, r);
  float b = dot3(d0, d1);
  float c = dot3(d0, r);
  float denom = a * e - b * b;
  float s_unc = (denom > 1e-6f) ? ((b * f - c * e) / denom) : 0.0f;
  float s = clampf(s_unc, -half0, half0);
  float t = clampf((b * s + f) / fmaxf(e, 1e-6f), -half1, half1);
  s = clampf((b * t - c) / fmaxf(a, 1e-6f), -half0, half0);
  c0 = p0 + s * d0;
  c1 = p1 + t * d1;
}

__device__ __forceinline__ void obb_obb_sat_contacts(
    Vec3 pa, const float ra[9], Vec3 ha,
    Vec3 pb, const float rb[9], Vec3 hb,
    Vec3 tie_dir,
    float out_d[4], Vec3 out_n[4], Vec3 out_pt[4]) {
  Vec3 d_vec = pa - pb;
  bool coincident = dot3(d_vec, d_vec) < 1e-6f;

  // Columns of ra and rb
  Vec3 ra_c[3] = {
      v3(ra[0], ra[3], ra[6]),
      v3(ra[1], ra[4], ra[7]),
      v3(ra[2], ra[5], ra[8]),
  };
  Vec3 rb_c[3] = {
      v3(rb[0], rb[3], rb[6]),
      v3(rb[1], rb[4], rb[7]),
      v3(rb[2], rb[5], rb[8]),
  };

  float ha_arr[3] = {ha.x, ha.y, ha.z};
  float hb_arr[3] = {hb.x, hb.y, hb.z};

  float absC[3][3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      absC[i][j] = fabsf(dot3(ra_c[i], rb_c[j]));
    }
  }

  int k_star = 0;
  float best_score = 1e9f;
  float sat_d = 1e9f;
  Vec3 sat_n = tie_dir;

  // 3 face axes of A (0..2)
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    float ta = dot3(ra_c[i], d_vec);
    float r_b = absC[i][0] * hb_arr[0] + absC[i][1] * hb_arr[1] + absC[i][2] * hb_arr[2];
    float pen = (ha_arr[i] + r_b) - fabsf(ta);
    if (pen < best_score) {
      best_score = pen;
      sat_d = pen;
      k_star = i;
      float sgn = (fabsf(ta) > 1e-5f)
                      ? ((ta >= 0.0f) ? 1.0f : -1.0f)
                      : ((dot3(ra_c[i], tie_dir) >= 0.0f) ? 1.0f : -1.0f);
      sat_n = sgn * ra_c[i];
    }
  }

  // 3 face axes of B (3..5)
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    float tb = dot3(rb_c[j], d_vec);
    float r_a = absC[0][j] * ha_arr[0] + absC[1][j] * ha_arr[1] + absC[2][j] * ha_arr[2];
    float pen = (r_a + hb_arr[j]) - fabsf(tb);
    if (pen < best_score) {
      best_score = pen;
      sat_d = pen;
      k_star = 3 + j;
      float sgn = (fabsf(tb) > 1e-5f)
                      ? ((tb >= 0.0f) ? 1.0f : -1.0f)
                      : ((dot3(rb_c[j], tie_dir) >= 0.0f) ? 1.0f : -1.0f);
      sat_n = sgn * rb_c[j];
    }
  }

  // 9 edge-edge axes (6..14)
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      Vec3 cr = cross3(ra_c[i], rb_c[j]);
      float lsq = dot3(cr, cr);
      if (lsq > 1e-5f) {
        Vec3 u = rsqrtf(lsq) * cr;
        float pd = dot3(u, d_vec);
        float ra_e = fabsf(dot3(u, ra_c[0])) * ha_arr[0] +
                     fabsf(dot3(u, ra_c[1])) * ha_arr[1] +
                     fabsf(dot3(u, ra_c[2])) * ha_arr[2];
        float rb_e = fabsf(dot3(u, rb_c[0])) * hb_arr[0] +
                     fabsf(dot3(u, rb_c[1])) * hb_arr[1] +
                     fabsf(dot3(u, rb_c[2])) * hb_arr[2];
        float pen = (ra_e + rb_e) - fabsf(pd);
        float score = pen + 1e-4f;
        if (score < best_score) {
          best_score = score;
          sat_d = pen;
          k_star = 6 + i * 3 + j;
          float sgn = (fabsf(pd) > 1e-5f)
                          ? ((pd >= 0.0f) ? 1.0f : -1.0f)
                          : ((dot3(u, tie_dir) >= 0.0f) ? 1.0f : -1.0f);
          sat_n = sgn * u;
        }
      }
    }
  }

  if (coincident) sat_n = tie_dir;

  // Early out if separated beyond speculative velocity margin
  if (sat_d <= -0.0005f) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      out_d[m] = -1.0f;
      out_n[m] = sat_n;
      out_pt[m] = pa;
    }
    return;
  }

  if (k_star < 6) {
    bool ref_is_a = (k_star < 3);
    int ref_ax = ref_is_a ? k_star : (k_star - 3);
    Vec3 ref_pos = ref_is_a ? pa : pb;
    const float* ref_rot = ref_is_a ? ra : rb;
    const float* ref_h = ref_is_a ? ha_arr : hb_arr;
    Vec3 inc_pos = ref_is_a ? pb : pa;
    const float* inc_rot = ref_is_a ? rb : ra;
    const float* inc_h = ref_is_a ? hb_arr : ha_arr;
    Vec3 n_ref = ref_is_a ? -sat_n : sat_n;

    int t1 = (ref_ax + 1) % 3;
    int t2 = (ref_ax + 2) % 3;
    Vec3 u_ax = v3(ref_rot[t1], ref_rot[3 + t1], ref_rot[6 + t1]);
    Vec3 v_ax = v3(ref_rot[t2], ref_rot[3 + t2], ref_rot[6 + t2]);
    Vec3 face_c = ref_pos + ref_h[ref_ax] * n_ref;
    Vec3 rel_inc = inc_pos - face_c;
    float c_u = dot3(rel_inc, u_ax);
    float c_v = dot3(rel_inc, v_ax);

    Vec3 inc_c0 = v3(inc_rot[0], inc_rot[3], inc_rot[6]);
    Vec3 inc_c1 = v3(inc_rot[1], inc_rot[4], inc_rot[7]);
    Vec3 inc_c2 = v3(inc_rot[2], inc_rot[5], inc_rot[8]);
    float e_inc_u = fabsf(dot3(u_ax, inc_c0)) * inc_h[0] +
                    fabsf(dot3(u_ax, inc_c1)) * inc_h[1] +
                    fabsf(dot3(u_ax, inc_c2)) * inc_h[2];
    float e_inc_v = fabsf(dot3(v_ax, inc_c0)) * inc_h[0] +
                    fabsf(dot3(v_ax, inc_c1)) * inc_h[1] +
                    fabsf(dot3(v_ax, inc_c2)) * inc_h[2];

    float lo_u = fmaxf(-ref_h[t1], c_u - e_inc_u);
    float hi_u = fminf( ref_h[t1], c_u + e_inc_u);
    float lo_v = fmaxf(-ref_h[t2], c_v - e_inc_v);
    float hi_v = fminf( ref_h[t2], c_v + e_inc_v);

    float cu_mid = 0.5f * (lo_u + hi_u);
    float cv_mid = 0.5f * (lo_v + hi_v);
    float eu = fmaxf(0.45f * (hi_u - lo_u), 0.0f);
    float ev = fmaxf(0.45f * (hi_v - lo_v), 0.0f);

    Vec3 patch_c = face_c + cu_mid * u_ax + cv_mid * v_ax;
    const float du_s[4] = {-1.0f, 1.0f, 1.0f, -1.0f};
    const float dv_s[4] = {-1.0f, -1.0f, 1.0f, 1.0f};

    Vec3 neg_nref = -n_ref;
    float d0 = dot3(inc_c0, neg_nref);
    float d1 = dot3(inc_c1, neg_nref);
    float d2 = dot3(inc_c2, neg_nref);
    int k_inc = 0;
    float best_abs = fabsf(d0);
    float best_dot = d0;
    Vec3 inc_ax = inc_c0;
    if (fabsf(d1) > best_abs) { k_inc = 1; best_abs = fabsf(d1); best_dot = d1; inc_ax = inc_c1; }
    if (fabsf(d2) > best_abs) { k_inc = 2; best_dot = d2; inc_ax = inc_c2; }
    float sgn_inc = (best_dot >= 0.0f) ? 1.0f : -1.0f;
    Vec3 n_inc_face = sgn_inc * inc_ax;
    Vec3 p_inc_face = inc_pos + inc_h[k_inc] * n_inc_face;
    float denom_cos = fmaxf(dot3(n_inc_face, neg_nref), 0.25f);

#pragma unroll
    for (int m = 0; m < 4; ++m) {
      Vec3 pt_patch = patch_c + (du_s[m] * eu) * u_ax + (dv_s[m] * ev) * v_ax;
      Vec3 pt_inc_l = mat3_tmul(inc_rot, pt_patch - inc_pos);
      Vec3 pt_clamped_l = v3(clampf(pt_inc_l.x, -inc_h[0], inc_h[0]),
                             clampf(pt_inc_l.y, -inc_h[1], inc_h[1]),
                             clampf(pt_inc_l.z, -inc_h[2], inc_h[2]));
      Vec3 pt_inc_clamped = inc_pos + mat3_mul(inc_rot, pt_clamped_l);
      float shift_n = dot3(face_c - pt_inc_clamped, n_ref);
      Vec3 pt_face = pt_inc_clamped + shift_n * n_ref;

      float df = dot3(p_inc_face - pt_face, n_inc_face) / denom_cos;
      df = fminf(df, sat_d);
      if (sat_d > 0.02f) df = sat_d;
      out_d[m] = df;
      out_n[m] = sat_n;
      out_pt[m] = pt_face;
    }
  } else {
    int e_idx = k_star - 6;
    int ei = e_idx / 3;
    int ej = e_idx % 3;
    Vec3 neg_n = -sat_n;
    Vec3 sa = v3((ei == 0) ? 0.0f : ((dot3(ra_c[0], neg_n) >= 0.0f ? 1.0f : -1.0f) * ha_arr[0]),
                 (ei == 1) ? 0.0f : ((dot3(ra_c[1], neg_n) >= 0.0f ? 1.0f : -1.0f) * ha_arr[1]),
                 (ei == 2) ? 0.0f : ((dot3(ra_c[2], neg_n) >= 0.0f ? 1.0f : -1.0f) * ha_arr[2]));
    Vec3 sb = v3((ej == 0) ? 0.0f : ((dot3(rb_c[0], sat_n) >= 0.0f ? 1.0f : -1.0f) * hb_arr[0]),
                 (ej == 1) ? 0.0f : ((dot3(rb_c[1], sat_n) >= 0.0f ? 1.0f : -1.0f) * hb_arr[1]),
                 (ej == 2) ? 0.0f : ((dot3(rb_c[2], sat_n) >= 0.0f ? 1.0f : -1.0f) * hb_arr[2]));
    Vec3 ca_e = pa + mat3_mul(ra, sa);
    Vec3 cb_e = pb + mat3_mul(rb, sb);
    Vec3 pt_ea, pt_eb;
    closest_points_segments(ca_e, ra_c[ei], ha_arr[ei], cb_e, rb_c[ej], hb_arr[ej], pt_ea, pt_eb);
    Vec3 pt_edge = 0.5f * (pt_ea + pt_eb);
    out_d[0] = sat_d;
    out_d[1] = -1.0f;
    out_d[2] = -1.0f;
    out_d[3] = -1.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      out_n[m] = sat_n;
      out_pt[m] = pt_edge;
    }
  }
}

// =============================================================================
// Kernel 2: xland_step_physics_cuda (1 warp / 32 threads per environment)
// =============================================================================
struct __align__(16) SharedPhys {
  // Compacted active static terrain
  int n_boxes;
  int n_ramps;
  float bx_pos[kMaxBoxes][3];
  float bx_size[kMaxBoxes][3];
  float rp_pos[kMaxRamps][3];
  float rp_size[kMaxRamps][3];
  float rp_cs[kMaxRamps][2];
  float rp_rbound[kMaxRamps];

  // Player & scalar env state
  float p_pos[3];
  float p_vel[3];
  float gaze_dir[3];
  float v_target_xy[2];
  float last_f[3];
  float p_stat_d[11];
  float p_stat_n[11][3];
  float p_omega;
  int new_held;
  int is_grounded;
  int want_jump;

  // Dynamic objects (up to 24)
  float o_pos[kMaxObjsPhys][3];
  float o_quat[kMaxObjsPhys][4];
  float o_vel[kMaxObjsPhys][3];
  float o_ang[kMaxObjsPhys][3];
  float o_rot[kMaxObjsPhys][9];
  float I_inv_w[kMaxObjsPhys][6];
  float inv_mass[kMaxObjsPhys];
  float o_omega[kMaxObjsPhys];
  uint8_t o_shape[kMaxObjsPhys];
  uint8_t o_active[kMaxObjsPhys];
  uint8_t o_immobile[kMaxObjsPhys];
  uint32_t touched_mask[kMaxTotPhys];

  // Accumulators (reused across PGS & projection)
  float acc_imp[kMaxObjsPhys][3];
  float acc_torq[kMaxObjsPhys][3];
  float o_cnt[kMaxObjsPhys];
  float world_h[kMaxObjsPhys][3];

  // Shared phase-disjoint buffers: contacts during microsteps, GJK at the end
  union {
    struct {
      float os_d[kMaxObjsPhys][10];
      float os_n[kMaxObjsPhys][10][3];
      float os_pt[kMaxObjsPhys][10][3];
      uint8_t os_ch[kMaxObjsPhys][10];
      float oo_d[kMaxPairs][4];
      float oo_n[kMaxPairs][4][3];
      float oo_pt[kMaxPairs][4][3];
      uint8_t pk_i[kMaxPairs];
      uint8_t pk_j[kMaxPairs];
      int n_pairs_cand;
      int n_pairs;
    } c;
    struct {
      float verts[kMaxTotPhys][8][3];
      float rad[kMaxTotPhys];
      uint8_t n_uniq[kMaxTotPhys];
      uint8_t act_idx[kMaxTotPhys];
      int n_act;
    } gjk;
  } u;
};

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__global__ void xland_step_physics_kernel(
    const float* __restrict__ in_p_pos,
    const float* __restrict__ in_p_vel,
    const float* __restrict__ in_o_pos,
    const float* __restrict__ in_o_quat,
    const float* __restrict__ in_o_vel,
    const float* __restrict__ in_o_ang,
    const bool* __restrict__ in_grounded,
    const float* __restrict__ in_bx_pos,
    const float* __restrict__ in_bx_size,
    const bool* __restrict__ in_bx_act,
    const float* __restrict__ in_rp_pos,
    const float* __restrict__ in_rp_yaw,
    const float* __restrict__ in_rp_size,
    const bool* __restrict__ in_rp_act,
    const bool* __restrict__ in_o_act,
    const bool* __restrict__ in_o_frz,
    const float* __restrict__ in_yaw,
    const float* __restrict__ in_pitch,
    const int32_t* __restrict__ in_action,
    const int32_t* __restrict__ in_held,
    float* __restrict__ out_p_pos,
    float* __restrict__ out_p_vel,
    float* __restrict__ out_o_pos,
    float* __restrict__ out_o_quat,
    float* __restrict__ out_o_vel,
    float* __restrict__ out_o_ang,
    bool* __restrict__ out_grounded,
    int32_t* __restrict__ out_held,
    float* __restrict__ out_h_dist,
    float* __restrict__ out_h_force,
    float* __restrict__ out_surf_dist,
    int total_batch,
    int n_objs,
    int n_cubes,
    int n_spheres,
    int n_pyramids,
    int n_boxes_in,
    int n_ramps_in,
    int total_ticks,
    int pgs_iters,
    float dt,
    float wx,
    float wy,
    float wall_height,
    float r_p,
    float player_height,
    float max_reach,
    float max_grip_force,
    float eye_height_offset) {
  int env_idx = blockIdx.x;
  if (env_idx >= total_batch) return;
  int tid = threadIdx.x;  // 0..31 (single warp)

  __shared__ SharedPhys sp;

  const float hl_p = fmaxf(0.0f, 0.5f * player_height - r_p);
  const float inv_m_p = 1.0f / kPlayerMass;

  // Base pointers for this env
  const float* p_pos_in = in_p_pos + (size_t)env_idx * 3;
  const float* p_vel_in = in_p_vel + (size_t)env_idx * 3;
  const float* o_pos_in = in_o_pos + (size_t)env_idx * n_objs * 3;
  const float* o_quat_in = in_o_quat + (size_t)env_idx * n_objs * 4;
  const float* o_vel_in = in_o_vel + (size_t)env_idx * n_objs * 3;
  const float* o_ang_in = in_o_ang + (size_t)env_idx * n_objs * 3;
  const float* bx_pos_in = in_bx_pos + (size_t)env_idx * n_boxes_in * 3;
  const float* bx_size_in = in_bx_size + (size_t)env_idx * n_boxes_in * 3;
  const bool* bx_act_in = in_bx_act + (size_t)env_idx * n_boxes_in;
  const float* rp_pos_in = in_rp_pos + (size_t)env_idx * n_ramps_in * 3;
  const float* rp_yaw_in = in_rp_yaw + (size_t)env_idx * n_ramps_in;
  const float* rp_size_in = in_rp_size + (size_t)env_idx * n_ramps_in * 3;
  const bool* rp_act_in = in_rp_act + (size_t)env_idx * n_ramps_in;
  const bool* o_act_in = in_o_act + (size_t)env_idx * n_objs;
  const bool* o_frz_in = in_o_frz + (size_t)env_idx * n_objs;
  const int32_t* act_in = in_action + (size_t)env_idx * 6;

  // Phase 0: Compact static terrain & load player/object state
  if (tid == 0) {
    int nb = 0;
    for (int i = 0; i < n_boxes_in; ++i) {
      if (!bx_act_in[i]) continue;
      sp.bx_pos[nb][0] = bx_pos_in[i * 3 + 0];
      sp.bx_pos[nb][1] = bx_pos_in[i * 3 + 1];
      sp.bx_pos[nb][2] = bx_pos_in[i * 3 + 2];
      sp.bx_size[nb][0] = bx_size_in[i * 3 + 0];
      sp.bx_size[nb][1] = bx_size_in[i * 3 + 1];
      sp.bx_size[nb][2] = bx_size_in[i * 3 + 2];
      ++nb;
    }
    sp.n_boxes = nb;

    int nr = 0;
    for (int i = 0; i < n_ramps_in; ++i) {
      if (!rp_act_in[i]) continue;
      float rx = rp_size_in[i * 3 + 0];
      float ry = rp_size_in[i * 3 + 1];
      float rz = rp_size_in[i * 3 + 2];
      float yaw = rp_yaw_in[i];
      sp.rp_pos[nr][0] = rp_pos_in[i * 3 + 0];
      sp.rp_pos[nr][1] = rp_pos_in[i * 3 + 1];
      sp.rp_pos[nr][2] = rp_pos_in[i * 3 + 2];
      sp.rp_size[nr][0] = rx;
      sp.rp_size[nr][1] = ry;
      sp.rp_size[nr][2] = rz;
      sp.rp_cs[nr][0] = cosf(yaw);
      sp.rp_cs[nr][1] = sinf(yaw);
      sp.rp_rbound[nr] = sqrtf(rx * rx + ry * ry + rz * rz);
      ++nr;
    }
    sp.n_ramps = nr;

    sp.p_pos[0] = p_pos_in[0];
    sp.p_pos[1] = p_pos_in[1];
    sp.p_pos[2] = p_pos_in[2];
    sp.p_vel[0] = p_vel_in[0];
    sp.p_vel[1] = p_vel_in[1];
    sp.p_vel[2] = p_vel_in[2];
    sp.is_grounded = in_grounded[env_idx] ? 1 : 0;
    sp.last_f[0] = 0.0f;
    sp.last_f[1] = 0.0f;
    sp.last_f[2] = 0.0f;

    float yaw = in_yaw[env_idx];
    float pitch = in_pitch[env_idx];
    float cp = cosf(pitch), cy = cosf(yaw), sy = sinf(yaw);
    sp.gaze_dir[0] = cp * cy;
    sp.gaze_dir[1] = cp * sy;
    sp.gaze_dir[2] = sinf(pitch);

    float fb = (act_in[0] == 1) ? 1.0f : ((act_in[0] == 2) ? -1.0f : 0.0f);
    float lr = (act_in[1] == 1) ? 1.0f : ((act_in[1] == 2) ? -1.0f : 0.0f);
    float mdx = fb * cy - lr * sy;
    float mdy = fb * sy + lr * cy;
    float mn = sqrtf(mdx * mdx + mdy * mdy);
    if (mn > 1e-5f) {
      float sc = 4.0f / mn;
      sp.v_target_xy[0] = mdx * sc;
      sp.v_target_xy[1] = mdy * sc;
    } else {
      sp.v_target_xy[0] = 0.0f;
      sp.v_target_xy[1] = 0.0f;
    }
    sp.want_jump = (act_in[4] == 1) ? 1 : 0;
  }

  if (tid < kMaxTotPhys) {
    sp.touched_mask[tid] = 0u;
  }
  // Per-thread object metadata & local inverse inertia (in registers!)
  Vec3 my_inv_I_loc = v3(0.0f, 0.0f, 0.0f);
  float my_point_rad = 0.0f;
  float my_rbound = 0.0f;
  Vec3 my_local_h = v3(kCubeHalfX, kCubeHalfY, kCubeHalfZ);
  if (tid < n_objs) {
    int shp = slot_shape_of(tid, n_cubes, n_spheres, n_pyramids);
    bool act = o_act_in[tid];
    bool frz = o_frz_in[tid];
    bool imm = frz || (!act);
    sp.o_shape[tid] = (uint8_t)shp;
    sp.o_active[tid] = act ? 1 : 0;
    sp.o_immobile[tid] = imm ? 1 : 0;

    float nom_m = (shp == kShapeWall) ? kWallMass : kCubeMass;
    sp.inv_mass[tid] = imm ? 0.0f : (1.0f / nom_m);

    if (!imm) {
      if (shp == kShapeSphere) {
        float ii = 1.0f / (0.4f * kCubeMass * kSphereRadius * kSphereRadius);
        my_inv_I_loc = v3(ii, ii, ii);
      } else if (shp == kShapeWall) {
        float ix = (1.0f / 3.0f) * kWallMass * (kWallHalfY * kWallHalfY + kWallHalfZ * kWallHalfZ);
        float iy = (1.0f / 3.0f) * kWallMass * (kWallHalfX * kWallHalfX + kWallHalfZ * kWallHalfZ);
        float iz = (1.0f / 3.0f) * kWallMass * (kWallHalfX * kWallHalfX + kWallHalfY * kWallHalfY);
        my_inv_I_loc = v3(1.0f / ix, 1.0f / iy, 1.0f / iz);
      } else {
        float i0 = (1.0f / 3.0f) * kCubeMass * (kCubeHalfY * kCubeHalfY + kCubeHalfZ * kCubeHalfZ);
        float ii = 1.0f / i0;
        my_inv_I_loc = v3(ii, ii, ii);
      }
    }
    if (shp == kShapeSphere) {
      my_point_rad = kSphereRadius;
      my_rbound = kSphereRadius;
      my_local_h = v3(kSphereRadius, kSphereRadius, kSphereRadius);
    } else if (shp == kShapeWall) {
      my_rbound = sqrtf(kWallHalfX * kWallHalfX + kWallHalfY * kWallHalfY + kWallHalfZ * kWallHalfZ);
      my_local_h = v3(kWallHalfX, kWallHalfY, kWallHalfZ);
    } else {
      my_rbound = sqrtf(kCubeHalfX * kCubeHalfX + kCubeHalfY * kCubeHalfY + kCubeHalfZ * kCubeHalfZ);
      my_local_h = v3(kCubeHalfX, kCubeHalfY, kCubeHalfZ);
    }

    if (act) {
      sp.o_pos[tid][0] = o_pos_in[tid * 3 + 0];
      sp.o_pos[tid][1] = o_pos_in[tid * 3 + 1];
      sp.o_pos[tid][2] = o_pos_in[tid * 3 + 2];
      float qw = o_quat_in[tid * 4 + 0], qx = o_quat_in[tid * 4 + 1];
      float qy = o_quat_in[tid * 4 + 2], qz = o_quat_in[tid * 4 + 3];
      safe_quat_normalize(qw, qx, qy, qz);
      sp.o_quat[tid][0] = qw; sp.o_quat[tid][1] = qx;
      sp.o_quat[tid][2] = qy; sp.o_quat[tid][3] = qz;
    } else {
      sp.o_pos[tid][0] = 0.0f;
      sp.o_pos[tid][1] = 0.0f;
      sp.o_pos[tid][2] = kParkingPosZ;
      sp.o_quat[tid][0] = 1.0f; sp.o_quat[tid][1] = 0.0f;
      sp.o_quat[tid][2] = 0.0f; sp.o_quat[tid][3] = 0.0f;
    }
    if (imm) {
      sp.o_vel[tid][0] = 0.0f; sp.o_vel[tid][1] = 0.0f; sp.o_vel[tid][2] = 0.0f;
      sp.o_ang[tid][0] = 0.0f; sp.o_ang[tid][1] = 0.0f; sp.o_ang[tid][2] = 0.0f;
    } else {
      sp.o_vel[tid][0] = o_vel_in[tid * 3 + 0];
      sp.o_vel[tid][1] = o_vel_in[tid * 3 + 1];
      sp.o_vel[tid][2] = o_vel_in[tid * 3 + 2];
      sp.o_ang[tid][0] = o_ang_in[tid * 3 + 0];
      sp.o_ang[tid][1] = o_ang_in[tid * 3 + 1];
      sp.o_ang[tid][2] = o_ang_in[tid * 3 + 2];
    }
  }
  __syncwarp();

  // Phase 0b: Grab / Hold / Drop / Throw state machine (thread 0)
  if (tid == 0) {
    Vec3 eye0 = v3(sp.p_pos[0], sp.p_pos[1], sp.p_pos[2] + eye_height_offset);
    Vec3 gdir = v3(sp.gaze_dir[0], sp.gaze_dir[1], sp.gaze_dir[2]);
    int32_t held_in = in_held[env_idx];
    int curr_held = -1;
    if (held_in >= 0 && held_in < n_objs && o_act_in[held_in] && !o_frz_in[held_in]) {
      float dx = o_pos_in[held_in * 3 + 0] - eye0.x;
      float dy = o_pos_in[held_in * 3 + 1] - eye0.y;
      float dz = o_pos_in[held_in * 3 + 2] - eye0.z;
      float dist = sqrtf(dx * dx + dy * dy + dz * dz);
      if (dist <= max_reach + 0.7f) curr_held = held_in;
    }

    int32_t interact = act_in[5];
    bool do_grab = (curr_held < 0) && (interact == 1);
    bool do_drop = (curr_held >= 0) && (interact == 2);
    bool do_release = (curr_held >= 0) && (interact == 2 || interact == 3);
    bool do_throw = (curr_held >= 0) && (interact == 3);

    int new_held = curr_held;
    if (do_release) {
      new_held = -1;
    } else if (do_grab) {
      // Exact gaze_raycast_grab against static terrain & all active objects
      float t_max_ray = max_reach + 0.1f;
      float t_terrain = kTMiss;
      // Floor z=0
      if (gdir.z < -kEps) {
        float t_fl = -eye0.z / gdir.z;
        if (t_fl > 1e-4f) t_terrain = fminf(t_terrain, t_fl);
      }
      // 4 perimeter walls
      float ht = 0.25f;
      float hh = 0.5f * wall_height;
      const Vec3 w_pos[4] = {
          {-ht, 0.5f * wy, hh},
          {wx + ht, 0.5f * wy, hh},
          {0.5f * wx, -ht, hh},
          {0.5f * wx, wy + ht, hh},
      };
      const Vec3 w_half[4] = {
          {ht, 0.5f * wy + 2.0f * ht, hh},
          {ht, 0.5f * wy + 2.0f * ht, hh},
          {0.5f * wx + 2.0f * ht, ht, hh},
          {0.5f * wx + 2.0f * ht, ht, hh},
      };
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        float tw = ray_aabb_hit_t(eye0, gdir, w_pos[w], w_half[w], 1e-4f, t_max_ray);
        t_terrain = fminf(t_terrain, tw);
      }
      // Active terrain boxes
      for (int b = 0; b < sp.n_boxes; ++b) {
        float tb = ray_aabb_hit_t(
            eye0, gdir,
            v3(sp.bx_pos[b][0], sp.bx_pos[b][1], sp.bx_pos[b][2]),
            v3(sp.bx_size[b][0], sp.bx_size[b][1], sp.bx_size[b][2]),
            1e-4f, t_max_ray);
        t_terrain = fminf(t_terrain, tb);
      }
      // Active ramps
      for (int r = 0; r < sp.n_ramps; ++r) {
        Vec3 rp = v3(sp.rp_pos[r][0], sp.rp_pos[r][1], sp.rp_pos[r][2]);
        float hx = sp.rp_size[r][0], hy = sp.rp_size[r][1], hz = sp.rp_size[r][2];
        float c = sp.rp_cs[r][0], s = sp.rp_cs[r][1];
        float lsq = hx * hx + hz * hz;
        float sx = 0.0f, sz = 1.0f;
        if (lsq > kEpsNorm) {
          float il = rsqrtf(lsq);
          sx = -hz * il;
          sz = hx * il;
        }
        Vec3 nl[5] = {{0, 0, -1}, {1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {sx, 0, sz}};
        float dl[5] = {hz, hx, hy, hy, 0.0f};
        Vec3 nw[5];
        float dw[5];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
          nw[p] = v3(c * nl[p].x - s * nl[p].y, s * nl[p].x + c * nl[p].y, nl[p].z);
          dw[p] = dl[p] + dot3(nw[p], rp);
        }
        float tr = ray_convex5_hit_t(eye0, gdir, nw, dw, 1e-4f, t_max_ray);
        t_terrain = fminf(t_terrain, tr);
      }

      // Dynamic objects (including frozen as occluders)
      int best_idx = 0;
      float t_best = kTMiss;
      for (int i = 0; i < n_objs; ++i) {
        if (!sp.o_active[i]) continue;
        Vec3 op = v3(o_pos_in[i * 3 + 0], o_pos_in[i * 3 + 1], o_pos_in[i * 3 + 2]);
        int shp = sp.o_shape[i];
        float to = kTMiss;
        if (shp == kShapeSphere) {
          to = ray_sphere_hit_t(eye0, gdir, op, kSphereRadius, 1e-4f, t_max_ray);
        } else {
          float R[9];
          safe_quat_to_mat(o_quat_in[i * 4 + 0], o_quat_in[i * 4 + 1],
                           o_quat_in[i * 4 + 2], o_quat_in[i * 4 + 3], R);
          if (shp == kShapePyramid) {
            constexpr float b = kPyrHalfBase, h = kPyrHalfHeight;
            float il = rsqrtf(4.0f * h * h + b * b);
            float nx = 2.0f * h * il, nz = b * il, ds = b * h * il;
            Vec3 nl[5] = {{0, 0, -1}, {nx, 0, nz}, {-nx, 0, nz}, {0, nx, nz}, {0, -nx, nz}};
            float dl[5] = {h, ds, ds, ds, ds};
            Vec3 nw[5];
            float dw[5];
#pragma unroll
            for (int p = 0; p < 5; ++p) {
              nw[p] = mat3_mul(R, nl[p]);
              dw[p] = dl[p] + dot3(nw[p], op);
            }
            to = ray_convex5_hit_t(eye0, gdir, nw, dw, 1e-4f, t_max_ray);
          } else {
            Vec3 half = (shp == kShapeWall)
                            ? v3(kWallHalfX, kWallHalfY, kWallHalfZ)
                            : v3(kCubeHalfX, kCubeHalfY, kCubeHalfZ);
            Vec3 ol = mat3_tmul(R, eye0 - op);
            Vec3 dl = mat3_tmul(R, gdir);
            to = ray_aabb_hit_t(ol, dl, v3(0, 0, 0), half, 1e-4f, t_max_ray);
          }
        }
        if (to < t_best) {
          t_best = to;
          best_idx = i;
        }
      }

      if (sp.o_active[best_idx] && !o_frz_in[best_idx] &&
          t_best <= max_reach && t_best < t_terrain) {
        new_held = best_idx;
      } else {
        new_held = -1;
      }
    }
    sp.new_held = new_held;

    if (do_drop && !sp.o_immobile[curr_held]) {
      sp.o_vel[curr_held][0] *= 0.35f;
      sp.o_vel[curr_held][1] *= 0.35f;
      sp.o_vel[curr_held][2] *= 0.35f;
      sp.o_ang[curr_held][0] *= 0.25f;
      sp.o_ang[curr_held][1] *= 0.25f;
      sp.o_ang[curr_held][2] *= 0.25f;
    }
    if (do_throw && !sp.o_immobile[curr_held]) {
      sp.o_vel[curr_held][0] = sp.p_vel[0] + 8.5f * gdir.x;
      sp.o_vel[curr_held][1] = sp.p_vel[1] + 8.5f * gdir.y;
      sp.o_vel[curr_held][2] = sp.p_vel[2] + 8.5f * gdir.z + 1.5f;
    }
  }
  __syncwarp();

  // ===========================================================================
  // Main Micro-Step Loop (default 4 * 2 = 8 microsteps)
  // ===========================================================================
  for (int i_tick = 0; i_tick < total_ticks; ++i_tick) {
    // 1. World rotation matrices & symmetric world inverse inertia tensors
    if (tid < n_objs) {
      float R[9];
      safe_quat_to_mat(sp.o_quat[tid][0], sp.o_quat[tid][1],
                       sp.o_quat[tid][2], sp.o_quat[tid][3], R);
#pragma unroll
      for (int k = 0; k < 9; ++k) sp.o_rot[tid][k] = R[k];

      // I_inv_w = R @ diag(my_inv_I_loc) @ R^T (symmetric 6 entries)
      float ix = my_inv_I_loc.x, iy = my_inv_I_loc.y, iz = my_inv_I_loc.z;
      sp.I_inv_w[tid][0] = R[0] * R[0] * ix + R[1] * R[1] * iy + R[2] * R[2] * iz;
      sp.I_inv_w[tid][1] = R[0] * R[3] * ix + R[1] * R[4] * iy + R[2] * R[5] * iz;
      sp.I_inv_w[tid][2] = R[0] * R[6] * ix + R[1] * R[7] * iy + R[2] * R[8] * iz;
      sp.I_inv_w[tid][3] = R[3] * R[3] * ix + R[4] * R[4] * iy + R[5] * R[5] * iz;
      sp.I_inv_w[tid][4] = R[3] * R[6] * ix + R[4] * R[7] * iy + R[5] * R[8] * iz;
      sp.I_inv_w[tid][5] = R[6] * R[6] * ix + R[7] * R[7] * iy + R[8] * R[8] * iz;
    }
    __syncwarp();

    Vec3 p_pos = v3(sp.p_pos[0], sp.p_pos[1], sp.p_pos[2]);

    // 2A. Player vs Static (Floor + 4 Walls + Top-4 Boxes + Top-2 Ramps = 11)
    if (tid == 0) {
      // Floor
      sp.p_stat_d[0] = r_p - (p_pos.z - hl_p);
      sp.p_stat_n[0][0] = 0.0f; sp.p_stat_n[0][1] = 0.0f; sp.p_stat_n[0][2] = 1.0f;
      // 4 perimeter walls
      sp.p_stat_d[1] = r_p - p_pos.x;
      sp.p_stat_n[1][0] = 1.0f; sp.p_stat_n[1][1] = 0.0f; sp.p_stat_n[1][2] = 0.0f;
      sp.p_stat_d[2] = p_pos.x - (wx - r_p);
      sp.p_stat_n[2][0] = -1.0f; sp.p_stat_n[2][1] = 0.0f; sp.p_stat_n[2][2] = 0.0f;
      sp.p_stat_d[3] = r_p - p_pos.y;
      sp.p_stat_n[3][0] = 0.0f; sp.p_stat_n[3][1] = 1.0f; sp.p_stat_n[3][2] = 0.0f;
      sp.p_stat_d[4] = p_pos.y - (wy - r_p);
      sp.p_stat_n[4][0] = 0.0f; sp.p_stat_n[4][1] = -1.0f; sp.p_stat_n[4][2] = 0.0f;

      // Top-4 terrain boxes
      float best_bs[4] = {-1e6f, -1e6f, -1e6f, -1e6f};
      int best_bi[4] = {-1, -1, -1, -1};
      for (int b = 0; b < sp.n_boxes; ++b) {
        float gx = fabsf(p_pos.x - sp.bx_pos[b][0]) - (sp.bx_size[b][0] + r_p);
        float gy = fabsf(p_pos.y - sp.bx_pos[b][1]) - (sp.bx_size[b][1] + r_p);
        float gz = fabsf(p_pos.z - sp.bx_pos[b][2]) - (sp.bx_size[b][2] + hl_p + r_p);
        float score = -fmaxf(fmaxf(gx, gy), gz);
        if (score > best_bs[3]) {
          int pos = 3;
          while (pos > 0 && score > best_bs[pos - 1]) {
            best_bs[pos] = best_bs[pos - 1];
            best_bi[pos] = best_bi[pos - 1];
            --pos;
          }
          best_bs[pos] = score;
          best_bi[pos] = b;
        }
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int b = best_bi[c];
        if (b < 0 || best_bs[c] <= -0.02f) {
          sp.p_stat_d[5 + c] = -1.0f;
          sp.p_stat_n[5 + c][0] = 0.0f; sp.p_stat_n[5 + c][1] = 0.0f; sp.p_stat_n[5 + c][2] = 1.0f;
        } else {
          Vec3 bp = v3(sp.bx_pos[b][0], sp.bx_pos[b][1], sp.bx_pos[b][2]);
          Vec3 bs = v3(sp.bx_size[b][0], sp.bx_size[b][1], sp.bx_size[b][2]);
          Vec3 rel = p_pos - bp;
          float p_bot = rel.z - hl_p, p_top = rel.z + hl_p;
          float z_lo = fmaxf(p_bot, -bs.z), z_hi = fminf(p_top, bs.z);
          float s_z = (z_lo <= z_hi) ? (0.5f * (z_lo + z_hi)) : clampf(0.0f, p_bot, p_top);
          Vec3 q_l, n_l;
          float sd;
          closest_point_aabb_local(v3(rel.x, rel.y, s_z), bs, q_l, sd, n_l);
          sp.p_stat_d[5 + c] = r_p - sd;
          sp.p_stat_n[5 + c][0] = n_l.x;
          sp.p_stat_n[5 + c][1] = n_l.y;
          sp.p_stat_n[5 + c][2] = n_l.z;
        }
      }

      // Top-2 ramps
      float best_rs[2] = {-1e6f, -1e6f};
      int best_ri[2] = {-1, -1};
      for (int r = 0; r < sp.n_ramps; ++r) {
        float dx = p_pos.x - sp.rp_pos[r][0];
        float dy = p_pos.y - sp.rp_pos[r][1];
        float dz = p_pos.z - sp.rp_pos[r][2];
        float score = (sp.rp_rbound[r] + hl_p + r_p + 0.1f) - sqrtf(dx * dx + dy * dy + dz * dz);
        if (score > best_rs[1]) {
          if (score > best_rs[0]) {
            best_rs[1] = best_rs[0]; best_ri[1] = best_ri[0];
            best_rs[0] = score; best_ri[0] = r;
          } else {
            best_rs[1] = score; best_ri[1] = r;
          }
        }
      }
      const float cap_dz[3] = {-hl_p, 0.0f, hl_p};
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        int r = best_ri[c];
        if (r < 0 || best_rs[c] <= -0.02f) {
          sp.p_stat_d[9 + c] = -1.0f;
          sp.p_stat_n[9 + c][0] = 0.0f; sp.p_stat_n[9 + c][1] = 0.0f; sp.p_stat_n[9 + c][2] = 1.0f;
        } else {
          Vec3 rp = v3(sp.rp_pos[r][0], sp.rp_pos[r][1], sp.rp_pos[r][2]);
          Vec3 rs = v3(sp.rp_size[r][0], sp.rp_size[r][1], sp.rp_size[r][2]);
          float cy = sp.rp_cs[r][0], sy = sp.rp_cs[r][1];
          float min_sd = 1e9f;
          Vec3 best_nl = v3(0, 0, 1);
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            Vec3 rel = v3(p_pos.x - rp.x, p_pos.y - rp.y, p_pos.z + cap_dz[k] - rp.z);
            Vec3 loc = v3(cy * rel.x + sy * rel.y, -sy * rel.x + cy * rel.y, rel.z);
            Vec3 ql, nl;
            float sd;
            closest_point_wedge_local(loc, rs, ql, sd, nl);
            if (sd < min_sd) {
              min_sd = sd;
              best_nl = nl;
            }
          }
          sp.p_stat_d[9 + c] = r_p - min_sd;
          sp.p_stat_n[9 + c][0] = cy * best_nl.x - sy * best_nl.y;
          sp.p_stat_n[9 + c][1] = sy * best_nl.x + cy * best_nl.y;
          sp.p_stat_n[9 + c][2] = best_nl.z;
        }
      }
    }

    // 2B. Player vs 24 Objects (in thread tid's registers!)
    // Exclude currently held object (tid == sp.new_held) to prevent prop-flying.
    float po_d = -1.0f;
    Vec3 po_n = v3(0, 0, 1);
    Vec3 po_pt = v3(0, 0, 0);
    if (tid < n_objs && sp.o_active[tid] && tid != sp.new_held) {
      Vec3 opos = v3(sp.o_pos[tid][0], sp.o_pos[tid][1], sp.o_pos[tid][2]);
      const float* R = sp.o_rot[tid];
      int shp = sp.o_shape[tid];
      float min_sd = 1e9f;
      Vec3 best_nl = v3(0, 0, 1);
      Vec3 best_ql = v3(0, 0, 0);
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        float t = -hl_p + (0.5f * hl_p) * (float)k;
        Vec3 pt_w = v3(p_pos.x, p_pos.y, p_pos.z + t);
        Vec3 pl = mat3_tmul(R, pt_w - opos);
        Vec3 ql, nl;
        float sd;
        if (shp == kShapeSphere) {
          float lp = sqrtf(fmaxf(dot3(pl, pl), 1e-12f));
          nl = (lp > 1e-6f) ? ((1.0f / lp) * pl) : v3(0, 0, 1);
          ql = kSphereRadius * nl;
          sd = lp - kSphereRadius;
        } else if (shp == kShapeWall) {
          closest_point_aabb_local(pl, v3(kWallHalfX, kWallHalfY, kWallHalfZ), ql, sd, nl);
        } else if (shp == kShapePyramid) {
          closest_point_pyramid_local(pl, ql, sd, nl);
        } else {
          closest_point_aabb_local(pl, v3(kCubeHalfX, kCubeHalfY, kCubeHalfZ), ql, sd, nl);
        }
        if (sd < min_sd) {
          min_sd = sd;
          best_nl = nl;
          best_ql = ql;
        }
      }
      po_d = r_p - min_sd;
      po_n = mat3_mul(R, best_nl);
      po_pt = opos + mat3_mul(R, best_ql);
      if (po_d >= -0.001f) {
        atomicOr(&sp.touched_mask[tid], (1u << n_objs));
        atomicOr(&sp.touched_mask[n_objs], (1u << tid));
      }
    }
    __syncwarp();

    // Grounded check (speculative margin -0.01m)
    bool my_po_ground = (tid < n_objs) && (po_d > -0.01f) && (po_n.z > 0.45f);
    bool any_po_ground = __any_sync(0xffffffffu, my_po_ground);
    if (tid == 0) {
      bool grd = any_po_ground;
#pragma unroll
      for (int k = 0; k < 11; ++k) {
        if (sp.p_stat_d[k] > -0.01f && sp.p_stat_n[k][2] > 0.45f) grd = true;
      }
      sp.is_grounded = grd ? 1 : 0;

      // 3. Player gravity, jump, horizontal locomotion
      sp.p_vel[2] -= kGravity * dt;
      if (sp.want_jump && grd && i_tick == 0 && sp.p_vel[2] <= 1.0f) {
        sp.p_vel[2] = 3.2f;
      }
      float blend = grd ? fminf(1.0f, 18.0f * dt) : fminf(1.0f, 4.0f * dt);
      sp.p_vel[0] += blend * (sp.v_target_xy[0] - sp.p_vel[0]);
      sp.p_vel[1] += blend * (sp.v_target_xy[1] - sp.p_vel[1]);
    }
    // Object gravity
    if (tid < n_objs && !sp.o_immobile[tid]) {
      sp.o_vel[tid][2] -= kGravity * dt;
    }
    __syncwarp();

    // Held-object PD spring (uses post-gravity o_vel and post-locomotion p_vel!)
    if (tid == 0) {
      int nh = sp.new_held;
      if (nh >= 0 && nh < n_objs) {
        Vec3 anchor = v3(sp.p_pos[0] + 1.25f * sp.gaze_dir[0],
                         sp.p_pos[1] + 1.25f * sp.gaze_dir[1],
                         fmaxf(sp.p_pos[2] + eye_height_offset + 1.25f * sp.gaze_dir[2], 0.28f));
        Vec3 f_raw = v3(
            160.0f * (anchor.x - sp.o_pos[nh][0]) + 28.0f * (sp.p_vel[0] - sp.o_vel[nh][0]),
            160.0f * (anchor.y - sp.o_pos[nh][1]) + 28.0f * (sp.p_vel[1] - sp.o_vel[nh][1]),
            160.0f * (anchor.z - sp.o_pos[nh][2]) + 28.0f * (sp.p_vel[2] - sp.o_vel[nh][2]));
        Vec3 f_sp = clamp_norm3(f_raw, max_grip_force);
        sp.last_f[0] = f_sp.x;
        sp.last_f[1] = f_sp.y;
        sp.last_f[2] = f_sp.z;
        float im = sp.inv_mass[nh];
        sp.o_vel[nh][0] += f_sp.x * im * dt;
        sp.o_vel[nh][1] += f_sp.y * im * dt;
        sp.o_vel[nh][2] += f_sp.z * im * dt;
        sp.o_ang[nh][0] *= 0.65f;
        sp.o_ang[nh][1] *= 0.65f;
        sp.o_ang[nh][2] *= 0.65f;
      } else {
        sp.last_f[0] = 0.0f;
        sp.last_f[1] = 0.0f;
        sp.last_f[2] = 0.0f;
      }
    }

    // 2C. 24 Objects vs Static World (thread tid owns object tid)
    if (tid < n_objs) {
      if (sp.o_immobile[tid]) {
#pragma unroll
        for (int s = 0; s < 10; ++s) {
          sp.u.c.os_d[tid][s] = -1.0f;
        }
      } else {
        Vec3 opos = v3(sp.o_pos[tid][0], sp.o_pos[tid][1], sp.o_pos[tid][2]);
        const float* R = sp.o_rot[tid];
        int shp = sp.o_shape[tid];
        float rad = my_point_rad;

        // Broadphase top-3 boxes
        float b_sc[3] = {-1e6f, -1e6f, -1e6f};
        int b_id[3] = {-1, -1, -1};
        for (int b = 0; b < sp.n_boxes; ++b) {
          float gx = fabsf(opos.x - sp.bx_pos[b][0]) - (sp.bx_size[b][0] + my_rbound);
          float gy = fabsf(opos.y - sp.bx_pos[b][1]) - (sp.bx_size[b][1] + my_rbound);
          float gz = fabsf(opos.z - sp.bx_pos[b][2]) - (sp.bx_size[b][2] + my_rbound);
          float sc = -fmaxf(fmaxf(gx, gy), gz);
          if (sc > b_sc[2]) {
            int pos = 2;
            while (pos > 0 && sc > b_sc[pos - 1]) {
              b_sc[pos] = b_sc[pos - 1];
              b_id[pos] = b_id[pos - 1];
              --pos;
            }
            b_sc[pos] = sc;
            b_id[pos] = b;
          }
        }
        // Broadphase top-1 ramp
        float r_best_sc = -1e6f;
        int r_best = -1;
        for (int r = 0; r < sp.n_ramps; ++r) {
          float dx = opos.x - sp.rp_pos[r][0];
          float dy = opos.y - sp.rp_pos[r][1];
          float dz = opos.z - sp.rp_pos[r][2];
          float sc = (sp.rp_rbound[r] + my_rbound + 0.1f) - sqrtf(dx * dx + dy * dy + dz * dz);
          if (sc > r_best_sc) {
            r_best_sc = sc;
            r_best = r;
          }
        }

        int n_samp = (shp == kShapeSphere) ? 1 : 10;
        for (int s = 0; s < n_samp; ++s) {
          Vec3 pt = opos + mat3_mul(R, local_sample_pt(shp, s));

          // Ch 0: Floor
          float best_d = rad - pt.z;
          Vec3 best_n = v3(0.0f, 0.0f, 1.0f);
          Vec3 best_pt = v3(pt.x, pt.y, pt.z - rad);
          uint8_t best_ch = 0;

          // Ch 1: Perimeter walls (deepest of 4)
          float pw_ds[4] = {rad - pt.x, pt.x - (wx - rad), rad - pt.y, pt.y - (wy - rad)};
          int kw = 0;
          float dw_max = pw_ds[0];
          if (pw_ds[1] > dw_max) { dw_max = pw_ds[1]; kw = 1; }
          if (pw_ds[2] > dw_max) { dw_max = pw_ds[2]; kw = 2; }
          if (pw_ds[3] > dw_max) { dw_max = pw_ds[3]; kw = 3; }
          if (dw_max > best_d) {
            const Vec3 pw_ns[4] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}};
            best_d = dw_max;
            best_n = pw_ns[kw];
            best_pt = pt - rad * best_n;
            best_ch = 1;
          }

          // Ch 2: Top-3 terrain boxes (skip boxes outside bounding sphere margin)
          float db_max = -1.0f;
          Vec3 nb_max = v3(0, 0, 1), ptb_max = pt;
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            int b = b_id[c];
            if (b < 0 || b_sc[c] <= -0.02f) break;
            Vec3 bp = v3(sp.bx_pos[b][0], sp.bx_pos[b][1], sp.bx_pos[b][2]);
            Vec3 bs = v3(sp.bx_size[b][0], sp.bx_size[b][1], sp.bx_size[b][2]);
            Vec3 ql, nl;
            float sd;
            closest_point_aabb_local(pt - bp, bs, ql, sd, nl);
            float pen = rad - sd;
            if (pen > db_max) {
              db_max = pen;
              nb_max = nl;
              ptb_max = bp + ql;
            }
          }
          if (db_max > best_d) {
            best_d = db_max;
            best_n = nb_max;
            best_pt = ptb_max;
            best_ch = 2;
          }

          // Ch 3: Top-1 ramp (skip if outside bounding sphere margin)
          if (r_best >= 0 && r_best_sc > -0.02f) {
            Vec3 rp = v3(sp.rp_pos[r_best][0], sp.rp_pos[r_best][1], sp.rp_pos[r_best][2]);
            Vec3 rs = v3(sp.rp_size[r_best][0], sp.rp_size[r_best][1], sp.rp_size[r_best][2]);
            float cy = sp.rp_cs[r_best][0], sy = sp.rp_cs[r_best][1];
            Vec3 rel = pt - rp;
            Vec3 loc = v3(cy * rel.x + sy * rel.y, -sy * rel.x + cy * rel.y, rel.z);
            Vec3 ql, nl;
            float sd;
            closest_point_wedge_local(loc, rs, ql, sd, nl);
            float dr = rad - sd;
            if (dr > best_d) {
              best_d = dr;
              best_n = v3(cy * nl.x - sy * nl.y, sy * nl.x + cy * nl.y, nl.z);
              best_pt = rp + v3(cy * ql.x - sy * ql.y, sy * ql.x + cy * ql.y, ql.z);
              best_ch = 3;
            }
          }

          sp.u.c.os_d[tid][s] = best_d;
          sp.u.c.os_n[tid][s][0] = best_n.x;
          sp.u.c.os_n[tid][s][1] = best_n.y;
          sp.u.c.os_n[tid][s][2] = best_n.z;
          sp.u.c.os_pt[tid][s][0] = best_pt.x;
          sp.u.c.os_pt[tid][s][1] = best_pt.y;
          sp.u.c.os_pt[tid][s][2] = best_pt.z;
          sp.u.c.os_ch[tid][s] = best_ch;
        }
        for (int s = n_samp; s < 10; ++s) {
          sp.u.c.os_d[tid][s] = -1.0f;
        }
      }

      // Compute world_h for object-object broadphase
      if (sp.o_shape[tid] == kShapeSphere) {
        sp.world_h[tid][0] = kSphereRadius;
        sp.world_h[tid][1] = kSphereRadius;
        sp.world_h[tid][2] = kSphereRadius;
      } else {
        const float* R = sp.o_rot[tid];
        sp.world_h[tid][0] = fabsf(R[0]) * my_local_h.x + fabsf(R[1]) * my_local_h.y + fabsf(R[2]) * my_local_h.z;
        sp.world_h[tid][1] = fabsf(R[3]) * my_local_h.x + fabsf(R[4]) * my_local_h.y + fabsf(R[5]) * my_local_h.z;
        sp.world_h[tid][2] = fabsf(R[6]) * my_local_h.x + fabsf(R[7]) * my_local_h.y + fabsf(R[8]) * my_local_h.z;
      }
    }
    if (tid == 0) sp.u.c.n_pairs_cand = 0;
    __syncwarp();

    // 2D. Object-Object Broadphase (top K <= 32 overlapping pairs)
    int tot_pairs = n_objs * (n_objs - 1) / 2;
    for (int p = tid; p < tot_pairs; p += 32) {
      int ia, ib;
      decode_upper_pair(p, ia, ib);
      if (sp.o_active[ia] && sp.o_active[ib] &&
          !(sp.o_immobile[ia] && sp.o_immobile[ib])) {
        float px = (sp.world_h[ia][0] + sp.world_h[ib][0] + 0.02f) - fabsf(sp.o_pos[ia][0] - sp.o_pos[ib][0]);
        float py = (sp.world_h[ia][1] + sp.world_h[ib][1] + 0.02f) - fabsf(sp.o_pos[ia][1] - sp.o_pos[ib][1]);
        float pz = (sp.world_h[ia][2] + sp.world_h[ib][2] + 0.02f) - fabsf(sp.o_pos[ia][2] - sp.o_pos[ib][2]);
        float margin = fminf(fminf(px, py), pz);
        if (margin > 0.0f) {
          int slot = atomicAdd(&sp.u.c.n_pairs_cand, 1);
          if (slot < kMaxPairs) {
            sp.u.c.pk_i[slot] = (uint8_t)ia;
            sp.u.c.pk_j[slot] = (uint8_t)ib;
          }
        }
      }
    }
    __syncwarp();

    // Overflow fallback when > 32 pairs simultaneously overlap (e.g. T13 dense cluster)
    if (tid == 0) {
      int nc = sp.u.c.n_pairs_cand;
      if (nc <= kMaxPairs) {
        sp.u.c.n_pairs = nc;
      } else {
        float top_m[kMaxPairs];
        uint8_t top_i[kMaxPairs], top_j[kMaxPairs];
        for (int k = 0; k < kMaxPairs; ++k) {
          top_m[k] = -1e6f;
          top_i[k] = 0;
          top_j[k] = 0;
        }
        int min_idx = 0;
        float min_val = -1e6f;
        for (int ia = 0; ia < n_objs; ++ia) {
          if (!sp.o_active[ia]) continue;
          for (int ib = ia + 1; ib < n_objs; ++ib) {
            if (!sp.o_active[ib] || (sp.o_immobile[ia] && sp.o_immobile[ib])) continue;
            float px = (sp.world_h[ia][0] + sp.world_h[ib][0] + 0.02f) - fabsf(sp.o_pos[ia][0] - sp.o_pos[ib][0]);
            float py = (sp.world_h[ia][1] + sp.world_h[ib][1] + 0.02f) - fabsf(sp.o_pos[ia][1] - sp.o_pos[ib][1]);
            float pz = (sp.world_h[ia][2] + sp.world_h[ib][2] + 0.02f) - fabsf(sp.o_pos[ia][2] - sp.o_pos[ib][2]);
            float m = fminf(fminf(px, py), pz);
            if (m > 0.0f && m > min_val) {
              top_m[min_idx] = m;
              top_i[min_idx] = (uint8_t)ia;
              top_j[min_idx] = (uint8_t)ib;
              min_idx = 0;
              min_val = top_m[0];
              for (int k = 1; k < kMaxPairs; ++k) {
                if (top_m[k] < min_val) {
                  min_val = top_m[k];
                  min_idx = k;
                }
              }
            }
          }
        }
        for (int k = 0; k < kMaxPairs; ++k) {
          sp.u.c.pk_i[k] = top_i[k];
          sp.u.c.pk_j[k] = top_j[k];
        }
        sp.u.c.n_pairs = kMaxPairs;
      }
    }
    __syncwarp();

    int n_pairs = sp.u.c.n_pairs;

    // 2E. Object-Object Narrowphase (thread tid owns pair tid)
    if (tid < n_pairs) {
      int ia = sp.u.c.pk_i[tid];
      int ib = sp.u.c.pk_j[tid];
      int shp_a = sp.o_shape[ia];
      int shp_b = sp.o_shape[ib];
      Vec3 pa = v3(sp.o_pos[ia][0], sp.o_pos[ia][1], sp.o_pos[ia][2]);
      Vec3 pb = v3(sp.o_pos[ib][0], sp.o_pos[ib][1], sp.o_pos[ib][2]);
      const float* ra = sp.o_rot[ia];
      const float* rb = sp.o_rot[ib];

      float angle = 2.3999632f * ((float)ia * 24.0f + (float)ib + 1.0f);
      Vec3 tie_raw = v3(cosf(angle), sinf(angle), 0.1f);
      Vec3 tie_dir = rsqrtf(dot3(tie_raw, tie_raw)) * tie_raw;

      float d4[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
      Vec3 n4[4] = {tie_dir, tie_dir, tie_dir, tie_dir};
      Vec3 pt4[4] = {pa, pa, pa, pa};

      bool is_a_sph = (shp_a == kShapeSphere);
      bool is_b_sph = (shp_b == kShapeSphere);
      bool is_a_box = (shp_a == kShapeCube || shp_a == kShapeWall);
      bool is_b_box = (shp_b == kShapeCube || shp_b == kShapeWall);

      if (is_a_sph || is_b_sph) {
        float sd;
        Vec3 n_raw;
        if (is_a_sph) {
          sdf_entity_world(pa, shp_b, pb, rb, tie_dir, sd, n_raw);
        } else {
          Vec3 na_out;
          sdf_entity_world(pb, shp_a, pa, ra, tie_dir, sd, na_out);
          n_raw = -na_out;
        }
        float sph_d = kSphereRadius - sd;
        bool coinc = dot3(pa - pb, pa - pb) < 1e-6f;
        Vec3 sph_n = coinc ? tie_dir : n_raw;
        Vec3 sph_pt = is_a_sph ? (pa - kSphereRadius * sph_n) : (pb + kSphereRadius * sph_n);
        d4[0] = sph_d;
        n4[0] = sph_n;
        pt4[0] = sph_pt;
      } else if (is_a_box && is_b_box) {
        Vec3 ha = (shp_a == kShapeWall) ? v3(kWallHalfX, kWallHalfY, kWallHalfZ)
                                        : v3(kCubeHalfX, kCubeHalfY, kCubeHalfZ);
        Vec3 hb = (shp_b == kShapeWall) ? v3(kWallHalfX, kWallHalfY, kWallHalfZ)
                                        : v3(kCubeHalfX, kCubeHalfY, kCubeHalfZ);
        obb_obb_sat_contacts(pa, ra, ha, pb, rb, hb, tie_dir, d4, n4, pt4);
      } else {
        // Pyramid-Any: 10 samples + body center for A in B (top-2) and B in A (top-2)
        auto top2_in = [&](int shp_src, Vec3 p_src, const float* r_src,
                           int shp_dst, Vec3 p_dst, const float* r_dst,
                           bool negate_n, float out_v[2], Vec3 out_nv[2], Vec3 out_pv[2]) {
          out_v[0] = -1e9f; out_v[1] = -1e9f;
          out_nv[0] = tie_dir; out_nv[1] = tie_dir;
          out_pv[0] = p_src; out_pv[1] = p_src;
          for (int s = 0; s < 11; ++s) {
            Vec3 pw = (s < 10) ? (p_src + mat3_mul(r_src, local_sample_pt(shp_src, s))) : p_src;
            float sd;
            Vec3 nw;
            sdf_entity_world(pw, shp_dst, p_dst, r_dst, tie_dir, sd, nw);
            float pen = -sd;
            if (negate_n) nw = -nw;
            if (pen > out_v[0]) {
              out_v[1] = out_v[0]; out_nv[1] = out_nv[0]; out_pv[1] = out_pv[0];
              out_v[0] = pen; out_nv[0] = nw; out_pv[0] = pw;
            } else if (pen > out_v[1]) {
              out_v[1] = pen; out_nv[1] = nw; out_pv[1] = pw;
            }
          }
        };
        float va[2], vb[2];
        Vec3 na2[2], nb2[2], pa2[2], pb2[2];
        top2_in(shp_a, pa, ra, shp_b, pb, rb, false, va, na2, pa2);
        top2_in(shp_b, pb, rb, shp_a, pa, ra, true, vb, nb2, pb2);
        d4[0] = va[0]; d4[1] = va[1]; d4[2] = vb[0]; d4[3] = vb[1];
        n4[0] = na2[0]; n4[1] = na2[1]; n4[2] = nb2[0]; n4[3] = nb2[1];
        pt4[0] = pa2[0]; pt4[1] = pa2[1]; pt4[2] = pb2[0]; pt4[3] = pb2[1];

        // Opposing-normal cancellation guard
        Vec3 sum_dn = v3(0, 0, 0);
        float sum_d = 0.0f;
        float d_deep = d4[0];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          float pd = fmaxf(d4[m], 0.0f);
          sum_d += pd;
          sum_dn = sum_dn + pd * n4[m];
          if (d4[m] > d_deep) d_deep = d4[m];
        }
        if (sum_d > 0.01f && sqrtf(dot3(sum_dn, sum_dn)) < 0.25f * sum_d) {
          Vec3 rel_ab = pa - pb;
          float rn = sqrtf(dot3(rel_ab, rel_ab));
          Vec3 fb_n = (rn > 1e-3f) ? ((1.0f / rn) * rel_ab) : tie_dir;
          d4[0] = d_deep; d4[1] = -1.0f; d4[2] = -1.0f; d4[3] = -1.0f;
#pragma unroll
          for (int m = 0; m < 4; ++m) n4[m] = fb_n;
        }
      }

#pragma unroll
      for (int m = 0; m < 4; ++m) {
        sp.u.c.oo_d[tid][m] = d4[m];
        sp.u.c.oo_n[tid][m][0] = n4[m].x;
        sp.u.c.oo_n[tid][m][1] = n4[m].y;
        sp.u.c.oo_n[tid][m][2] = n4[m].z;
        sp.u.c.oo_pt[tid][m][0] = pt4[m].x;
        sp.u.c.oo_pt[tid][m][1] = pt4[m].y;
        sp.u.c.oo_pt[tid][m][2] = pt4[m].z;
      }
      if (d4[0] >= -0.001f || d4[1] >= -0.001f || d4[2] >= -0.001f || d4[3] >= -0.001f) {
        int ia_t = sp.u.c.pk_i[tid];
        int ib_t = sp.u.c.pk_j[tid];
        atomicOr(&sp.touched_mask[ia_t], (1u << ib_t));
        atomicOr(&sp.touched_mask[ib_t], (1u << ia_t));
      }
    }

    // 4. Count active dynamic contacts (player-obj + obj-obj) for Jacobi relaxation.
    // Static object contacts are solved via in-place sequential Gauss-Seidel (no Jacobi attenuation).
    constexpr float v_margin = -0.0005f;
    constexpr float stat_spec_margin = -0.015f;
    bool po_vact = (tid < n_objs) && (po_d > v_margin);
    int po_vcnt_tot = __popc(__ballot_sync(0xffffffffu, po_vact));
    if (tid == 0) {
      float pc = (float)po_vcnt_tot;
#pragma unroll
      for (int k = 0; k < 11; ++k) {
        if (sp.p_stat_d[k] > v_margin) pc += 1.0f;
      }
      sp.p_omega = 1.0f / fmaxf(pc, 1.0f);
    }
    if (tid < n_objs) {
      sp.o_cnt[tid] = po_vact ? 1.0f : 0.0f;
    }
    __syncwarp();

    if (tid < n_pairs) {
      float c = 0.0f;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (sp.u.c.oo_d[tid][m] > v_margin) c += 1.0f;
      }
      if (c > 0.0f) {
        atomicAdd(&sp.o_cnt[sp.u.c.pk_i[tid]], c);
        atomicAdd(&sp.o_cnt[sp.u.c.pk_j[tid]], c);
      }
    }
    __syncwarp();

    if (tid < n_objs) {
      sp.o_omega[tid] = 1.0f / fmaxf(sp.o_cnt[tid], 1.0f);
    }
    __syncwarp();

    // 4b. Jacobi PGS Impulse Iterations (default 5)
    constexpr float kStMu[4] = {0.6f, 0.0f, 0.6f, 0.25f};
    for (int it = 0; it < pgs_iters; ++it) {
      if (tid < n_objs) {
        sp.acc_imp[tid][0] = 0.0f; sp.acc_imp[tid][1] = 0.0f; sp.acc_imp[tid][2] = 0.0f;
        sp.acc_torq[tid][0] = 0.0f; sp.acc_torq[tid][1] = 0.0f; sp.acc_torq[tid][2] = 0.0f;
      }
      __syncwarp();

      // Object-Object impulses (pair tid)
      if (tid < n_pairs) {
        int ia = sp.u.c.pk_i[tid];
        int ib = sp.u.c.pk_j[tid];
        Vec3 pa = v3(sp.o_pos[ia][0], sp.o_pos[ia][1], sp.o_pos[ia][2]);
        Vec3 pb = v3(sp.o_pos[ib][0], sp.o_pos[ib][1], sp.o_pos[ib][2]);
        Vec3 va = v3(sp.o_vel[ia][0], sp.o_vel[ia][1], sp.o_vel[ia][2]);
        Vec3 vb = v3(sp.o_vel[ib][0], sp.o_vel[ib][1], sp.o_vel[ib][2]);
        Vec3 wa = v3(sp.o_ang[ia][0], sp.o_ang[ia][1], sp.o_ang[ia][2]);
        Vec3 wb = v3(sp.o_ang[ib][0], sp.o_ang[ib][1], sp.o_ang[ib][2]);
        float ima = sp.inv_mass[ia], imb = sp.inv_mass[ib];
        const float* iia = sp.I_inv_w[ia];
        const float* iib = sp.I_inv_w[ib];

        Vec3 sum_imp = v3(0, 0, 0), sum_ta = v3(0, 0, 0), sum_tb = v3(0, 0, 0);
        bool any_act = false;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (sp.u.c.oo_d[tid][m] <= v_margin) continue;
          any_act = true;
          Vec3 nk = v3(sp.u.c.oo_n[tid][m][0], sp.u.c.oo_n[tid][m][1], sp.u.c.oo_n[tid][m][2]);
          Vec3 ptk = v3(sp.u.c.oo_pt[tid][m][0], sp.u.c.oo_pt[tid][m][1], sp.u.c.oo_pt[tid][m][2]);
          Vec3 ra_v = ptk - pa, rb_v = ptk - pb;
          Vec3 v_rel = (va + cross3(wa, ra_v)) - (vb + cross3(wb, rb_v));
          float vn = dot3(v_rel, nk);
          Vec3 rca = cross3(ra_v, nk), rcb = cross3(rb_v, nk);
          float kn = ima + imb + dot3(rca, sym3_mul(iia, rca)) + dot3(rcb, sym3_mul(iib, rcb));
          float eff_m = 1.0f / fmaxf(kn, 1e-6f);
          float e = (vn < -1.5f) ? 0.05f : 0.0f;
          float jn = fmaxf(0.0f, -(1.0f + e) * vn * eff_m);

          Vec3 vt = v_rel - vn * nk;
          float vt_sq = dot3(vt, vt);
          float jt = 0.0f;
          Vec3 t_dir = v3(0, 0, 0);
          if (vt_sq > 1e-12f) {
            float vt_n = sqrtf(vt_sq);
            t_dir = (1.0f / vt_n) * vt;
            Vec3 rta = cross3(ra_v, t_dir), rtb = cross3(rb_v, t_dir);
            float kt = ima + imb + dot3(rta, sym3_mul(iia, rta)) + dot3(rtb, sym3_mul(iib, rtb));
            float eff_mt = 1.0f / fmaxf(kt, 1e-6f);
            jt = clampf(-vt_n * eff_mt, -0.5f * jn, 0.5f * jn);
          }
          Vec3 imp = jn * nk + jt * t_dir;
          sum_imp = sum_imp + imp;
          sum_ta = sum_ta + cross3(ra_v, imp);
          sum_tb = sum_tb + cross3(rb_v, -imp);
        }
        if (any_act) {
          atomicAdd(&sp.acc_imp[ia][0], sum_imp.x);
          atomicAdd(&sp.acc_imp[ia][1], sum_imp.y);
          atomicAdd(&sp.acc_imp[ia][2], sum_imp.z);
          atomicAdd(&sp.acc_imp[ib][0], -sum_imp.x);
          atomicAdd(&sp.acc_imp[ib][1], -sum_imp.y);
          atomicAdd(&sp.acc_imp[ib][2], -sum_imp.z);
          atomicAdd(&sp.acc_torq[ia][0], sum_ta.x);
          atomicAdd(&sp.acc_torq[ia][1], sum_ta.y);
          atomicAdd(&sp.acc_torq[ia][2], sum_ta.z);
          atomicAdd(&sp.acc_torq[ib][0], sum_tb.x);
          atomicAdd(&sp.acc_torq[ib][1], sum_tb.y);
          atomicAdd(&sp.acc_torq[ib][2], sum_tb.z);
        }
      }

      // Player-Object impulses (thread tid owns object tid)
      Vec3 imp_po = v3(0, 0, 0), torq_po = v3(0, 0, 0);
      Vec3 pv = v3(sp.p_vel[0], sp.p_vel[1], sp.p_vel[2]);
      if (tid < n_objs && po_vact) {
        Vec3 op = v3(sp.o_pos[tid][0], sp.o_pos[tid][1], sp.o_pos[tid][2]);
        Vec3 ov = v3(sp.o_vel[tid][0], sp.o_vel[tid][1], sp.o_vel[tid][2]);
        Vec3 ow = v3(sp.o_ang[tid][0], sp.o_ang[tid][1], sp.o_ang[tid][2]);
        float im = sp.inv_mass[tid];
        const float* iiw = sp.I_inv_w[tid];
        Vec3 rb_v = po_pt - op;
        Vec3 vb = ov + cross3(ow, rb_v);
        Vec3 v_rel = pv - vb;
        float vn = dot3(v_rel, po_n);
        Vec3 rcb = cross3(rb_v, po_n);
        float eff_m = 1.0f / fmaxf(inv_m_p + im + dot3(rcb, sym3_mul(iiw, rcb)), 1e-6f);
        float e = (vn < -1.5f) ? 0.05f : 0.0f;
        float jn = fmaxf(0.0f, -(1.0f + e) * vn * eff_m);
        Vec3 vt = v_rel - vn * po_n;
        float vt_sq = dot3(vt, vt);
        float jt = 0.0f;
        Vec3 t_dir = v3(0, 0, 0);
        if (vt_sq > 1e-12f) {
          float vt_n = sqrtf(vt_sq);
          t_dir = (1.0f / vt_n) * vt;
          Vec3 rtb = cross3(rb_v, t_dir);
          float eff_mt = 1.0f / fmaxf(inv_m_p + im + dot3(rtb, sym3_mul(iiw, rtb)), 1e-6f);
          jt = clampf(-vt_n * eff_mt, -0.35f * jn, 0.35f * jn);
        }
        imp_po = jn * po_n + jt * t_dir;
        torq_po = cross3(rb_v, -imp_po);
      }

      // Reduce player-object impulse across warp into thread 0
      float po_sx = warp_sum_f32(imp_po.x);
      float po_sy = warp_sum_f32(imp_po.y);
      float po_sz = warp_sum_f32(imp_po.z);
      __syncwarp();

      // Update player velocity (thread 0)
      if (tid == 0) {
        Vec3 dv_stat = v3(0, 0, 0);
#pragma unroll
        for (int k = 0; k < 11; ++k) {
          if (sp.p_stat_d[k] <= v_margin) continue;
          Vec3 nk = v3(sp.p_stat_n[k][0], sp.p_stat_n[k][1], sp.p_stat_n[k][2]);
          float vn = dot3(pv, nk);
          float e = (vn < -1.5f) ? 0.05f : 0.0f;
          float jn = fmaxf(0.0f, -(1.0f + e) * vn * kPlayerMass);
          dv_stat = dv_stat + jn * nk;
        }
        float fac = inv_m_p * sp.p_omega;
        sp.p_vel[0] = pv.x + (dv_stat.x + po_sx) * fac;
        sp.p_vel[1] = pv.y + (dv_stat.y + po_sy) * fac;
        sp.p_vel[2] = pv.z + (dv_stat.z + po_sz) * fac;
      }

      // Apply dynamic object impulses (Jacobi), then exact Sequential Gauss-Seidel + Speculative static contacts!
      if (tid < n_objs && !sp.o_immobile[tid]) {
        float im = sp.inv_mass[tid];
        float om = sp.o_omega[tid];
        const float* iiw = sp.I_inv_w[tid];
        Vec3 op = v3(sp.o_pos[tid][0], sp.o_pos[tid][1], sp.o_pos[tid][2]);
        Vec3 dyn_imp = -imp_po + v3(sp.acc_imp[tid][0], sp.acc_imp[tid][1], sp.acc_imp[tid][2]);
        Vec3 dyn_trq = torq_po + v3(sp.acc_torq[tid][0], sp.acc_torq[tid][1], sp.acc_torq[tid][2]);
        Vec3 dw_dyn = sym3_mul(iiw, dyn_trq) * om;
        Vec3 cur_v = v3(sp.o_vel[tid][0] + dyn_imp.x * im * om,
                        sp.o_vel[tid][1] + dyn_imp.y * im * om,
                        sp.o_vel[tid][2] + dyn_imp.z * im * om);
        Vec3 cur_w = v3(sp.o_ang[tid][0] + dw_dyn.x,
                        sp.o_ang[tid][1] + dw_dyn.y,
                        sp.o_ang[tid][2] + dw_dyn.z);

        int n_samp = (sp.o_shape[tid] == kShapeSphere) ? 1 : 10;
        for (int s = 0; s < n_samp; ++s) {
          float dk = sp.u.c.os_d[tid][s];
          if (dk <= stat_spec_margin) continue;
          Vec3 nk = v3(sp.u.c.os_n[tid][s][0], sp.u.c.os_n[tid][s][1], sp.u.c.os_n[tid][s][2]);
          Vec3 ptk = v3(sp.u.c.os_pt[tid][s][0], sp.u.c.os_pt[tid][s][1], sp.u.c.os_pt[tid][s][2]);
          float mu_k = kStMu[sp.u.c.os_ch[tid][s]];
          Vec3 r = ptk - op;
          Vec3 v_pt = cur_v + cross3(cur_w, r);
          float vn = dot3(v_pt, nk);
          Vec3 rc = cross3(r, nk);
          float eff_m = 1.0f / fmaxf(im + dot3(rc, sym3_mul(iiw, rc)), 1e-6f);
          float gap = fmaxf(0.0f, -dk);
          float e = (dk >= 0.0f && vn < -1.5f) ? 0.05f : 0.0f;
          float vn_req = (1.0f + e) * vn + gap / dt;
          float jn = fmaxf(0.0f, -vn_req * eff_m);
          Vec3 vt = v_pt - vn * nk;
          float vt_sq = dot3(vt, vt);
          float jt = 0.0f;
          Vec3 t_dir = v3(0, 0, 0);
          if (vt_sq > 1e-12f) {
            float vt_n = sqrtf(vt_sq);
            t_dir = (1.0f / vt_n) * vt;
            Vec3 rt = cross3(r, t_dir);
            float eff_mt = 1.0f / fmaxf(im + dot3(rt, sym3_mul(iiw, rt)), 1e-6f);
            jt = clampf(-vt_n * eff_mt, -mu_k * jn, mu_k * jn);
          }
          Vec3 imp = jn * nk + jt * t_dir;
          cur_v = cur_v + imp * im;
          cur_w = cur_w + sym3_mul(iiw, cross3(r, imp));
        }

        sp.o_vel[tid][0] = cur_v.x;
        sp.o_vel[tid][1] = cur_v.y;
        sp.o_vel[tid][2] = cur_v.z;
        sp.o_ang[tid][0] = cur_w.x;
        sp.o_ang[tid][1] = cur_w.y;
        sp.o_ang[tid][2] = cur_w.z;
      }
      __syncwarp();
    }

    // Pre-integration angular micro-sleep: zero tiny residual GS spin BEFORE
    // integrating o_quat so resting cubes/pyramids have exact 0.0 rad/step rotation,
    // while leaving linear separation velocities untouched until post-step damping!
    constexpr float slop = 0.0001f;
    if (tid < n_objs) {
      sp.o_cnt[tid] = 0.0f;
    }
    __syncwarp();
    if (tid < n_pairs) {
      bool any_pos = false;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (sp.u.c.oo_d[tid][m] > slop) any_pos = true;
      }
      if (any_pos) {
        atomicAdd(&sp.o_cnt[sp.u.c.pk_i[tid]], 1.0f);
        atomicAdd(&sp.o_cnt[sp.u.c.pk_j[tid]], 1.0f);
      }
    }
    __syncwarp();

    // Clamp velocities, apply pre-integration angular sleep, then integrate positions / orientations
    if (tid == 0) {
      Vec3 pv = clamp_norm3(v3(sp.p_vel[0], sp.p_vel[1], sp.p_vel[2]), 14.0f);
      sp.p_vel[0] = pv.x; sp.p_vel[1] = pv.y; sp.p_vel[2] = pv.z;
      sp.p_pos[0] += pv.x * dt;
      sp.p_pos[1] += pv.y * dt;
      sp.p_pos[2] += pv.z * dt;
    }
    if (tid < n_objs) {
      Vec3 ov = clamp_norm3(v3(sp.o_vel[tid][0], sp.o_vel[tid][1], sp.o_vel[tid][2]), 18.0f);
      Vec3 ow = clamp_norm3(v3(sp.o_ang[tid][0], sp.o_ang[tid][1], sp.o_ang[tid][2]), 25.0f);

      bool on_flat = false;
      if (!sp.o_immobile[tid] && tid != sp.new_held && sp.o_cnt[tid] < 2.0f) {
        int shp_s = sp.o_shape[tid];
        int ns_s = (shp_s == kShapeSphere) ? 1 : 10;
        for (int s = 0; s < ns_s; ++s) {
          if (sp.u.c.os_d[tid][s] > v_margin && sp.u.c.os_n[tid][s][2] > 0.90f) {
            on_flat = true;
            break;
          }
        }
      }
      bool pre_sleep = on_flat && (sp.o_cnt[tid] == 0.0f) &&
                       ((ov.x * ov.x + ov.y * ov.y + ov.z * ov.z) < (0.06f * 0.06f)) &&
                       ((ow.x * ow.x + ow.y * ow.y + ow.z * ow.z) < (0.25f * 0.25f));
      if (pre_sleep) {
        ov = v3(0.0f, 0.0f, 0.0f);
        ow = v3(0.0f, 0.0f, 0.0f);
      }

      sp.o_vel[tid][0] = ov.x; sp.o_vel[tid][1] = ov.y; sp.o_vel[tid][2] = ov.z;
      sp.o_ang[tid][0] = ow.x; sp.o_ang[tid][1] = ow.y; sp.o_ang[tid][2] = ow.z;
      if (!sp.o_immobile[tid]) {
        sp.o_pos[tid][0] += ov.x * dt;
        sp.o_pos[tid][1] += ov.y * dt;
        sp.o_pos[tid][2] += ov.z * dt;
        float qw = sp.o_quat[tid][0], qx = sp.o_quat[tid][1];
        float qy = sp.o_quat[tid][2], qz = sp.o_quat[tid][3];
        // dq = 0.5 * quat_mul((0, ow.x, ow.y, ow.z), q)
        float dw = 0.5f * (-ow.x * qx - ow.y * qy - ow.z * qz);
        float dx = 0.5f * ( ow.x * qw + ow.y * qz - ow.z * qy);
        float dy = 0.5f * (-ow.x * qz + ow.y * qw + ow.z * qx);
        float dz = 0.5f * ( ow.x * qy - ow.y * qx + ow.z * qw);
        qw += dt * dw; qx += dt * dx; qy += dt * dy; qz += dt * dz;
        safe_quat_normalize(qw, qx, qy, qz);
        sp.o_quat[tid][0] = qw; sp.o_quat[tid][1] = qx;
        sp.o_quat[tid][2] = qy; sp.o_quat[tid][3] = qz;
      }
    }

    // 6. Split-impulse position projection
    // 6a. Player-Object projection
    bool po_act = (tid < n_objs) && (po_d > 0.0f);
    int po_act_cnt = __popc(__ballot_sync(0xffffffffu, po_act));
    float po_cval = po_act ? (fmaxf(0.0f, po_d - slop) / fmaxf(inv_m_p + sp.inv_mass[tid], 1e-6f)) : 0.0f;
    float p_cx = warp_sum_f32(po_cval * po_n.x);
    float p_cy = warp_sum_f32(po_cval * po_n.y);
    float p_cz = warp_sum_f32(po_cval * po_n.z);
    if (tid == 0 && po_act_cnt > 0) {
      float fac = inv_m_p / (float)po_act_cnt;
      sp.p_pos[0] += p_cx * fac;
      sp.p_pos[1] += p_cy * fac;
      sp.p_pos[2] += p_cz * fac;
    }
    if (tid < n_objs) {
      if (po_act && !sp.o_immobile[tid]) {
        float fac = sp.inv_mass[tid];
        sp.o_pos[tid][0] -= po_cval * po_n.x * fac;
        sp.o_pos[tid][1] -= po_cval * po_n.y * fac;
        sp.o_pos[tid][2] -= po_cval * po_n.z * fac;
      }
      // Clear accumulators for 6b (object-object projection)
      sp.acc_imp[tid][0] = 0.0f; sp.acc_imp[tid][1] = 0.0f; sp.acc_imp[tid][2] = 0.0f;
      sp.o_cnt[tid] = 0.0f;
    }
    __syncwarp();

    // 6b. Object-Object projection
    if (tid < n_pairs) {
      int ia = sp.u.c.pk_i[tid];
      int ib = sp.u.c.pk_j[tid];
      float inv_sum = fmaxf(sp.inv_mass[ia] + sp.inv_mass[ib], 1e-6f);
      int pos_cnt = 0;
      Vec3 cvec = v3(0, 0, 0);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        float dm = sp.u.c.oo_d[tid][m];
        if (dm > slop) {
          ++pos_cnt;
          float mag = (dm - slop) / inv_sum;
          cvec.x += mag * sp.u.c.oo_n[tid][m][0];
          cvec.y += mag * sp.u.c.oo_n[tid][m][1];
          cvec.z += mag * sp.u.c.oo_n[tid][m][2];
        }
      }
      if (pos_cnt > 0) {
        float inv_c = 1.0f / (float)pos_cnt;
        cvec = inv_c * cvec;
        atomicAdd(&sp.o_cnt[ia], 1.0f);
        atomicAdd(&sp.o_cnt[ib], 1.0f);
        atomicAdd(&sp.acc_imp[ia][0], cvec.x);
        atomicAdd(&sp.acc_imp[ia][1], cvec.y);
        atomicAdd(&sp.acc_imp[ia][2], cvec.z);
        atomicAdd(&sp.acc_imp[ib][0], -cvec.x);
        atomicAdd(&sp.acc_imp[ib][1], -cvec.y);
        atomicAdd(&sp.acc_imp[ib][2], -cvec.z);
      }
    }
    __syncwarp();

    if (tid < n_objs && !sp.o_immobile[tid]) {
      float om = 1.0f / fmaxf(sqrtf(fmaxf(sp.o_cnt[tid], 1.0f)), 1.0f);
      float fac = sp.inv_mass[tid] * om;
      sp.o_pos[tid][0] += sp.acc_imp[tid][0] * fac;
      sp.o_pos[tid][1] += sp.acc_imp[tid][1] * fac;
      sp.o_pos[tid][2] += sp.acc_imp[tid][2] * fac;
    }

    // 6c. Static projection last + floor re-projection + containment clamps + sleep damping
    if (tid == 0) {
      int pcnt = 0;
      Vec3 pcorr = v3(0, 0, 0);
#pragma unroll
      for (int k = 0; k < 11; ++k) {
        float dk = sp.p_stat_d[k];
        if (dk > 0.0f) {
          ++pcnt;
          float mag = fmaxf(0.0f, dk - slop);
          pcorr.x += mag * sp.p_stat_n[k][0];
          pcorr.y += mag * sp.p_stat_n[k][1];
          pcorr.z += mag * sp.p_stat_n[k][2];
        }
      }
      if (pcnt > 0) {
        float inv_c = 1.0f / (float)pcnt;
        sp.p_pos[0] += pcorr.x * inv_c;
        sp.p_pos[1] += pcorr.y * inv_c;
        sp.p_pos[2] += pcorr.z * inv_c;
      }
      // Player containment clamp
      sp.p_pos[0] = clampf(sp.p_pos[0], r_p, wx - r_p);
      sp.p_pos[1] = clampf(sp.p_pos[1], r_p, wy - r_p);
      sp.p_pos[2] = clampf(sp.p_pos[2], r_p + hl_p, 5.5f);
    }

    if (tid < n_objs) {
      if (!sp.o_immobile[tid]) {
        int shp = sp.o_shape[tid];
        int n_samp = (shp == kShapeSphere) ? 1 : 10;
        int ocnt = 0;
        Vec3 ocorr = v3(0, 0, 0);
        for (int s = 0; s < n_samp; ++s) {
          float ds = sp.u.c.os_d[tid][s];
          if (ds > slop) {
            ++ocnt;
            float mag = ds - slop;
            ocorr.x += mag * sp.u.c.os_n[tid][s][0];
            ocorr.y += mag * sp.u.c.os_n[tid][s][1];
            ocorr.z += mag * sp.u.c.os_n[tid][s][2];
          }
        }
        if (ocnt > 0) {
          float inv_c = 1.0f / (float)ocnt;
          sp.o_pos[tid][0] += ocorr.x * inv_c;
          sp.o_pos[tid][1] += ocorr.y * inv_c;
          sp.o_pos[tid][2] += ocorr.z * inv_c;
        }
        // Re-project floor penetration using o_rot row 2
        const float* R = sp.o_rot[tid];
        float oz = sp.o_pos[tid][2];
        float min_z = 1e6f;
        for (int s = 0; s < n_samp; ++s) {
          Vec3 ls = local_sample_pt(shp, s);
          float pz = oz + (R[6] * ls.x + R[7] * ls.y + R[8] * ls.z) - my_point_rad;
          if (pz < min_z) min_z = pz;
        }
        float floor_fix = fmaxf(0.0f, -min_z - slop);
        oz += floor_fix;

        // Hard arena containment clamp
        sp.o_pos[tid][0] = clampf(sp.o_pos[tid][0], 0.15f, wx - 0.15f);
        sp.o_pos[tid][1] = clampf(sp.o_pos[tid][1], 0.15f, wy - 0.15f);
        if (oz > 5.5f) {
          oz = 5.5f;
          if (sp.o_vel[tid][2] > 0.0f) sp.o_vel[tid][2] = 0.0f;
        }
        sp.o_pos[tid][2] = oz;
      }

      // Post-step rolling/spin damping & micro-sleep on flat static surfaces (n.z > 0.90)
      bool on_flat = false;
      if (!sp.o_immobile[tid] && tid != sp.new_held && sp.o_cnt[tid] < 2.0f) {
        int shp_s = sp.o_shape[tid];
        int ns_s = (shp_s == kShapeSphere) ? 1 : 10;
        for (int s = 0; s < ns_s; ++s) {
          if (sp.u.c.os_d[tid][s] > v_margin && sp.u.c.os_n[tid][s][2] > 0.90f) {
            on_flat = true;
            break;
          }
        }
      }
      float vxy_s = on_flat ? 0.985f : 0.998f;
      float vz_s = on_flat ? 0.95f : 0.998f;
      float w_s = on_flat ? 0.85f : 0.990f;
      float vx = sp.o_vel[tid][0] * vxy_s;
      float vy = sp.o_vel[tid][1] * vxy_s;
      float vz = sp.o_vel[tid][2] * vz_s;
      float wx_v = sp.o_ang[tid][0] * w_s;
      float wy_v = sp.o_ang[tid][1] * w_s;
      float wz_v = sp.o_ang[tid][2] * w_s;
      bool can_sleep = on_flat &&
                       ((vx * vx + vy * vy + vz * vz) < (0.06f * 0.06f)) &&
                       ((wx_v * wx_v + wy_v * wy_v + wz_v * wz_v) < (0.25f * 0.25f));
      sp.o_vel[tid][0] = (can_sleep || fabsf(vx) < 1e-3f) ? 0.0f : vx;
      sp.o_vel[tid][1] = (can_sleep || fabsf(vy) < 1e-3f) ? 0.0f : vy;
      sp.o_vel[tid][2] = (can_sleep || fabsf(vz) < 1e-3f) ? 0.0f : vz;
      sp.o_ang[tid][0] = (can_sleep || fabsf(wx_v) < 5e-3f) ? 0.0f : wx_v;
      sp.o_ang[tid][1] = (can_sleep || fabsf(wy_v) < 5e-3f) ? 0.0f : wy_v;
      sp.o_ang[tid][2] = (can_sleep || fabsf(wz_v) < 5e-3f) ? 0.0f : wz_v;
    }
    __syncwarp();
  }

  // ===========================================================================
  // Write final PhysicsState + Telemetry + Fused (N+1, N+1) GJK Surface Matrix
  // ===========================================================================
  float* op_out = out_o_pos + (size_t)env_idx * n_objs * 3;
  float* oq_out = out_o_quat + (size_t)env_idx * n_objs * 4;
  float* ov_out = out_o_vel + (size_t)env_idx * n_objs * 3;
  float* oa_out = out_o_ang + (size_t)env_idx * n_objs * 3;

  if (tid < n_objs) {
    bool act = (sp.o_active[tid] != 0);
    bool imm = (sp.o_immobile[tid] != 0);
    if (act) {
      float qw = sp.o_quat[tid][0], qx = sp.o_quat[tid][1];
      float qy = sp.o_quat[tid][2], qz = sp.o_quat[tid][3];
      safe_quat_normalize(qw, qx, qy, qz);
      sp.o_quat[tid][0] = qw; sp.o_quat[tid][1] = qx;
      sp.o_quat[tid][2] = qy; sp.o_quat[tid][3] = qz;
      op_out[tid * 3 + 0] = sp.o_pos[tid][0];
      op_out[tid * 3 + 1] = sp.o_pos[tid][1];
      op_out[tid * 3 + 2] = sp.o_pos[tid][2];
      oq_out[tid * 4 + 0] = qw; oq_out[tid * 4 + 1] = qx;
      oq_out[tid * 4 + 2] = qy; oq_out[tid * 4 + 3] = qz;
    } else {
      op_out[tid * 3 + 0] = 0.0f;
      op_out[tid * 3 + 1] = 0.0f;
      op_out[tid * 3 + 2] = kParkingPosZ;
      oq_out[tid * 4 + 0] = 1.0f; oq_out[tid * 4 + 1] = 0.0f;
      oq_out[tid * 4 + 2] = 0.0f; oq_out[tid * 4 + 3] = 0.0f;
    }
    if (imm) {
      ov_out[tid * 3 + 0] = 0.0f; ov_out[tid * 3 + 1] = 0.0f; ov_out[tid * 3 + 2] = 0.0f;
      oa_out[tid * 3 + 0] = 0.0f; oa_out[tid * 3 + 1] = 0.0f; oa_out[tid * 3 + 2] = 0.0f;
    } else {
      ov_out[tid * 3 + 0] = sp.o_vel[tid][0];
      ov_out[tid * 3 + 1] = sp.o_vel[tid][1];
      ov_out[tid * 3 + 2] = sp.o_vel[tid][2];
      oa_out[tid * 3 + 0] = sp.o_ang[tid][0];
      oa_out[tid * 3 + 1] = sp.o_ang[tid][1];
      oa_out[tid * 3 + 2] = sp.o_ang[tid][2];
    }
  }
  if (tid == 0) {
    float* pp_out = out_p_pos + (size_t)env_idx * 3;
    float* pv_out = out_p_vel + (size_t)env_idx * 3;
    pp_out[0] = sp.p_pos[0]; pp_out[1] = sp.p_pos[1]; pp_out[2] = sp.p_pos[2];
    pv_out[0] = sp.p_vel[0]; pv_out[1] = sp.p_vel[1]; pv_out[2] = sp.p_vel[2];
    out_grounded[env_idx] = (sp.is_grounded != 0);
    int nh = sp.new_held;
    out_held[env_idx] = nh;
    if (nh >= 0 && nh < n_objs) {
      float dx = (sp.o_active[nh] ? sp.o_pos[nh][0] : 0.0f) - sp.p_pos[0];
      float dy = (sp.o_active[nh] ? sp.o_pos[nh][1] : 0.0f) - sp.p_pos[1];
      float dz = (sp.o_active[nh] ? sp.o_pos[nh][2] : kParkingPosZ) - (sp.p_pos[2] + eye_height_offset);
      out_h_dist[env_idx] = clampf(sqrtf(dx * dx + dy * dy + dz * dz) / max_reach, 0.0f, 1.0f);
      float fn = sqrtf(sp.last_f[0] * sp.last_f[0] + sp.last_f[1] * sp.last_f[1] + sp.last_f[2] * sp.last_f[2]);
      out_h_force[env_idx] = clampf(fn / max_grip_force, 0.0f, 1.0f);
    } else {
      out_h_dist[env_idx] = 0.0f;
      out_h_force[env_idx] = 0.0f;
    }
  }
  __syncwarp();

  // Fused GJK surface distance matrix (reusing sp.u.gjk!)
  int n_tot = n_objs + 1;
  if (tid < n_tot) {
    if (tid < n_objs) {
      if (sp.o_active[tid]) {
        float R[9];
        safe_quat_to_mat(sp.o_quat[tid][0], sp.o_quat[tid][1],
                         sp.o_quat[tid][2], sp.o_quat[tid][3], R);
        build_entity_verts(sp.o_shape[tid],
                           v3(sp.o_pos[tid][0], sp.o_pos[tid][1], sp.o_pos[tid][2]),
                           R, sp.u.gjk.verts[tid], sp.u.gjk.rad[tid], sp.u.gjk.n_uniq[tid]);
      } else {
        sp.u.gjk.rad[tid] = 0.0f;
        sp.u.gjk.n_uniq[tid] = 1;
      }
    } else {
      build_player_verts(v3(sp.p_pos[0], sp.p_pos[1], sp.p_pos[2]),
                         r_p, player_height,
                         sp.u.gjk.verts[tid], sp.u.gjk.rad[tid], sp.u.gjk.n_uniq[tid]);
    }
  }
  if (tid == 0) {
    int na = 0;
    for (int i = 0; i < n_objs; ++i) {
      if (sp.o_active[i]) sp.u.gjk.act_idx[na++] = (uint8_t)i;
    }
    sp.u.gjk.act_idx[na++] = (uint8_t)n_objs;  // player always active
    sp.u.gjk.n_act = na;
  }

  size_t mat_elems = (size_t)n_tot * (size_t)n_tot;
  float* s_env = out_surf_dist + (size_t)env_idx * mat_elems;
  for (int idx = tid; idx < (int)mat_elems; idx += 32) {
    s_env[idx] = kSentinelDist;
  }
  __syncwarp();

  int n_act = sp.u.gjk.n_act;
  int n_act_pairs = n_act * (n_act - 1) / 2;
  for (int p = tid; p < n_act_pairs; p += 32) {
    int a, b;
    decode_upper_pair(p, a, b);
    int i = sp.u.gjk.act_idx[a];
    int j = sp.u.gjk.act_idx[b];
    float d_poly = gjk_polytope_distance(
        sp.u.gjk.verts[i], sp.u.gjk.n_uniq[i],
        sp.u.gjk.verts[j], sp.u.gjk.n_uniq[j]);
    float d_surf = fmaxf(d_poly - (sp.u.gjk.rad[i] + sp.u.gjk.rad[j]), 0.0f);
    if ((sp.touched_mask[i] & (1u << j)) != 0u) {
      d_surf = 0.0f;
    }
    s_env[i * n_tot + j] = d_surf;
    s_env[j * n_tot + i] = d_surf;
  }
}

ffi::Error StepPhysicsFfiImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> in_p_pos,
    ffi::Buffer<ffi::F32> in_p_vel,
    ffi::Buffer<ffi::F32> in_o_pos,
    ffi::Buffer<ffi::F32> in_o_quat,
    ffi::Buffer<ffi::F32> in_o_vel,
    ffi::Buffer<ffi::F32> in_o_ang,
    ffi::Buffer<ffi::PRED> in_grounded,
    ffi::Buffer<ffi::F32> in_bx_pos,
    ffi::Buffer<ffi::F32> in_bx_size,
    ffi::Buffer<ffi::PRED> in_bx_act,
    ffi::Buffer<ffi::F32> in_rp_pos,
    ffi::Buffer<ffi::F32> in_rp_yaw,
    ffi::Buffer<ffi::F32> in_rp_size,
    ffi::Buffer<ffi::PRED> in_rp_act,
    ffi::Buffer<ffi::PRED> in_o_act,
    ffi::Buffer<ffi::PRED> in_o_frz,
    ffi::Buffer<ffi::F32> in_yaw,
    ffi::Buffer<ffi::F32> in_pitch,
    ffi::Buffer<ffi::S32> in_action,
    ffi::Buffer<ffi::S32> in_held,
    ffi::ResultBuffer<ffi::F32> out_p_pos,
    ffi::ResultBuffer<ffi::F32> out_p_vel,
    ffi::ResultBuffer<ffi::F32> out_o_pos,
    ffi::ResultBuffer<ffi::F32> out_o_quat,
    ffi::ResultBuffer<ffi::F32> out_o_vel,
    ffi::ResultBuffer<ffi::F32> out_o_ang,
    ffi::ResultBuffer<ffi::PRED> out_grounded,
    ffi::ResultBuffer<ffi::S32> out_held,
    ffi::ResultBuffer<ffi::F32> out_h_dist,
    ffi::ResultBuffer<ffi::F32> out_h_force,
    ffi::ResultBuffer<ffi::F32> out_surf_dist,
    int32_t n_objs,
    int32_t n_cubes,
    int32_t n_spheres,
    int32_t n_pyramids,
    int32_t n_boxes,
    int32_t n_ramps,
    int32_t total_ticks,
    int32_t pgs_iters,
    float dt,
    float wx,
    float wy,
    float wall_height,
    float player_radius,
    float player_height,
    float max_reach,
    float max_grip_force,
    float eye_height_offset) {
  if (n_objs <= 0 || n_objs > kMaxObjsPhys ||
      n_boxes < 0 || n_boxes > kMaxBoxes ||
      n_ramps < 0 || n_ramps > kMaxRamps) {
    return ffi::Error::InvalidArgument(
        "Physics scene counts exceed CUDA SMEM limits (64 boxes, 32 ramps, 24 objs).");
  }
  int total_batch = (int)out_held->element_count();
  if (total_batch <= 0) return ffi::Error::Success();

  dim3 grid((unsigned int)total_batch);
  dim3 block(32);  // 1 warp per environment

  xland_step_physics_kernel<<<grid, block, 0, stream>>>(
      in_p_pos.typed_data(),
      in_p_vel.typed_data(),
      in_o_pos.typed_data(),
      in_o_quat.typed_data(),
      in_o_vel.typed_data(),
      in_o_ang.typed_data(),
      in_grounded.typed_data(),
      in_bx_pos.typed_data(),
      in_bx_size.typed_data(),
      in_bx_act.typed_data(),
      in_rp_pos.typed_data(),
      in_rp_yaw.typed_data(),
      in_rp_size.typed_data(),
      in_rp_act.typed_data(),
      in_o_act.typed_data(),
      in_o_frz.typed_data(),
      in_yaw.typed_data(),
      in_pitch.typed_data(),
      in_action.typed_data(),
      in_held.typed_data(),
      out_p_pos->typed_data(),
      out_p_vel->typed_data(),
      out_o_pos->typed_data(),
      out_o_quat->typed_data(),
      out_o_vel->typed_data(),
      out_o_ang->typed_data(),
      out_grounded->typed_data(),
      out_held->typed_data(),
      out_h_dist->typed_data(),
      out_h_force->typed_data(),
      out_surf_dist->typed_data(),
      total_batch,
      n_objs,
      n_cubes,
      n_spheres,
      n_pyramids,
      n_boxes,
      n_ramps,
      total_ticks,
      pgs_iters,
      dt,
      wx,
      wy,
      wall_height,
      player_radius,
      player_height,
      max_reach,
      max_grip_force,
      eye_height_offset);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    xland_compute_entity_distances_cuda,
    ComputeEntityDistancesFfiImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // player_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // obj_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // obj_quat
        .Arg<ffi::Buffer<ffi::PRED>>()  // obj_active
        .Ret<ffi::Buffer<ffi::F32>>()   // surf_out
        .Ret<ffi::Buffer<ffi::F32>>()   // cent_out
        .Attr<int32_t>("n_objs")
        .Attr<int32_t>("n_cubes")
        .Attr<int32_t>("n_spheres")
        .Attr<int32_t>("n_pyramids")
        .Attr<float>("player_radius")
        .Attr<float>("player_height"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    xland_step_physics_cuda,
    StepPhysicsFfiImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // in_p_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // in_p_vel
        .Arg<ffi::Buffer<ffi::F32>>()   // in_o_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // in_o_quat
        .Arg<ffi::Buffer<ffi::F32>>()   // in_o_vel
        .Arg<ffi::Buffer<ffi::F32>>()   // in_o_ang
        .Arg<ffi::Buffer<ffi::PRED>>()  // in_grounded
        .Arg<ffi::Buffer<ffi::F32>>()   // in_bx_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // in_bx_size
        .Arg<ffi::Buffer<ffi::PRED>>()  // in_bx_act
        .Arg<ffi::Buffer<ffi::F32>>()   // in_rp_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // in_rp_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // in_rp_size
        .Arg<ffi::Buffer<ffi::PRED>>()  // in_rp_act
        .Arg<ffi::Buffer<ffi::PRED>>()  // in_o_act
        .Arg<ffi::Buffer<ffi::PRED>>()  // in_o_frz
        .Arg<ffi::Buffer<ffi::F32>>()   // in_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // in_pitch
        .Arg<ffi::Buffer<ffi::S32>>()   // in_action
        .Arg<ffi::Buffer<ffi::S32>>()   // in_held
        .Ret<ffi::Buffer<ffi::F32>>()   // out_p_pos
        .Ret<ffi::Buffer<ffi::F32>>()   // out_p_vel
        .Ret<ffi::Buffer<ffi::F32>>()   // out_o_pos
        .Ret<ffi::Buffer<ffi::F32>>()   // out_o_quat
        .Ret<ffi::Buffer<ffi::F32>>()   // out_o_vel
        .Ret<ffi::Buffer<ffi::F32>>()   // out_o_ang
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_grounded
        .Ret<ffi::Buffer<ffi::S32>>()   // out_held
        .Ret<ffi::Buffer<ffi::F32>>()   // out_h_dist
        .Ret<ffi::Buffer<ffi::F32>>()   // out_h_force
        .Ret<ffi::Buffer<ffi::F32>>()   // out_surf_dist
        .Attr<int32_t>("n_objs")
        .Attr<int32_t>("n_cubes")
        .Attr<int32_t>("n_spheres")
        .Attr<int32_t>("n_pyramids")
        .Attr<int32_t>("n_boxes")
        .Attr<int32_t>("n_ramps")
        .Attr<int32_t>("total_ticks")
        .Attr<int32_t>("pgs_iters")
        .Attr<float>("dt")
        .Attr<float>("wx")
        .Attr<float>("wy")
        .Attr<float>("wall_height")
        .Attr<float>("player_radius")
        .Attr<float>("player_height")
        .Attr<float>("max_reach")
        .Attr<float>("max_grip_force")
        .Attr<float>("eye_height_offset"));
