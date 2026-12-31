// Fused SMEM-cached CUDA analytical raytracer for XLand 2.0 via XLA FFI.
//
// Each thread block cooperatively compacts and precomputes one environment's
// active boxes, ramps, and dynamic objects into shared memory (~15 KB), then
// traces pixel rays purely in registers with zero HBM intermediates.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kMaxBoxes = 64;
constexpr int kMaxRamps = 32;
constexpr int kMaxObjs = 32;

constexpr float kTMiss = 1e9f;
constexpr float kEpsDir = 1e-8f;
constexpr float kEpsNorm = 1e-12f;
constexpr float kMinValidZ = -20.0f;
constexpr float kPrimaryTMin = 0.05f;
constexpr float kShadowTMin = 1e-3f;
constexpr float kShadowNormalBias = 2e-3f;

constexpr float kSphereRadius = 0.30f;
constexpr float kPyrHalfBase = 0.30f;
constexpr float kPyrHalfHeight = 0.30f;

constexpr int kShapeWall = 1;
constexpr int kShapeCube = 2;
constexpr int kShapeSphere = 3;
constexpr int kShapePyramid = 4;

struct __align__(16) SharedScene {
  // Camera & per-env scalars
  float eye[3];
  float forward[3];
  float right[3];
  float cam_up[3];
  int held_idx;
  int do_shadows;

  // Deterministic compaction index maps (filled by thread 0)
  int n_boxes;
  int n_ramps;
  int n_objs;
  int box_src[kMaxBoxes];
  int ramp_src[kMaxRamps];
  int obj_src[kMaxObjs];

  // Compacted active terrain boxes
  float bx_pos[kMaxBoxes][3];
  float bx_size[kMaxBoxes][3];
  float bx_lo[kMaxBoxes][3];
  float bx_hi[kMaxBoxes][3];
  float bx_alb[kMaxBoxes][3];
  uint8_t bx_is_floor[kMaxBoxes];

  // Compacted active ramps (5-plane convex wedges)
  float rp_n[kMaxRamps][5][3];
  float rp_d[kMaxRamps][5];
  float rp_s[kMaxRamps][5];
  float rp_pos[kMaxRamps][2];
  float rp_cs[kMaxRamps][2];   // cos(yaw), sin(yaw)
  float rp_hxy[kMaxRamps][2];  // max(hx, 1e-4), max(hy, 1e-4)
  float rp_clow[kMaxRamps][3];
  float rp_chigh[kMaxRamps][3];

  // Compacted active dynamic objects
  uint8_t ob_shape[kMaxObjs];
  int ob_orig_idx[kMaxObjs];
  float ob_pos[kMaxObjs][3];
  float ob_oc[kMaxObjs][3];
  float ob_rot[kMaxObjs][9];  // row-major local->world R
  float ob_half[kMaxObjs][3];
  float ob_lo[kMaxObjs][3];
  float ob_hi[kMaxObjs][3];
  float ob_pn[kMaxObjs][5][3];
  float ob_pd[kMaxObjs][5];
  float ob_ps[kMaxObjs][5];
  float ob_alb[kMaxObjs][3];
};

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float safe_inv(float d, float& d_sign) {
  d_sign = (d >= 0.0f) ? 1.0f : -1.0f;
  float d_safe = (fabsf(d) < kEpsDir) ? (d_sign * kEpsDir) : d;
  return 1.0f / d_safe;
}

__device__ __forceinline__ void floor_palette(int lvl, float& r, float& g, float& b) {
  if (lvl <= 0) {
    r = 0.67f; g = 0.75f; b = 0.84f;
  } else if (lvl == 1) {
    r = 0.86f; g = 0.84f; b = 0.78f;
  } else if (lvl == 2) {
    r = 0.88f; g = 0.78f; b = 0.59f;
  } else {
    r = 0.82f; g = 0.66f; b = 0.43f;
  }
}

__device__ __forceinline__ void object_palette(int col, float& r, float& g, float& b) {
  if (col == 1) {
    r = 0.17f; g = 0.17f; b = 0.19f;  // BLACK
  } else if (col == 2) {
    r = 0.53f; g = 0.24f; b = 0.86f;  // PURPLE
  } else if (col == 3) {
    r = 0.96f; g = 0.83f; b = 0.18f;  // YELLOW
  } else {
    r = 0.55f; g = 0.55f; b = 0.58f;  // NONE / HIDDEN
  }
}

__device__ __forceinline__ void quat_to_mat(
    float qw, float qx, float qy, float qz, float R[9]) {
  float sq = qw * qw + qx * qx + qy * qy + qz * qz;
  if (sq > kEpsNorm) {
    float inv = rsqrtf(sq);
    qw *= inv; qx *= inv; qy *= inv; qz *= inv;
  } else {
    qw = 1.0f; qx = 0.0f; qy = 0.0f; qz = 0.0f;
  }
  float xx = qx * qx, yy = qy * qy, zz = qz * qz;
  float xy = qx * qy, xz = qx * qz, yz = qy * qz;
  float wx = qw * qx, wy = qw * qy, wz = qw * qz;
  R[0] = 1.0f - 2.0f * (yy + zz); R[1] = 2.0f * (xy - wz);        R[2] = 2.0f * (xz + wy);
  R[3] = 2.0f * (xy + wz);        R[4] = 1.0f - 2.0f * (xx + zz); R[5] = 2.0f * (yz - wx);
  R[6] = 2.0f * (xz - wy);        R[7] = 2.0f * (yz + wx);        R[8] = 1.0f - 2.0f * (xx + yy);
}

// Distance-only slab test returning t (kTMiss on miss) and encoding signed normal axis
// into out_code: +/-1 -> +/-X, +/-2 -> +/-Y, +/-3 -> +/-Z (in slab local space).
__device__ __forceinline__ float slab_intersect_code(
    const float lo[3], const float hi[3],
    float inv_dx, float inv_dy, float inv_dz,
    float sx, float sy, float sz,
    float t_min, float t_max, int& out_code) {
  float t1x = lo[0] * inv_dx, t2x = hi[0] * inv_dx;
  float t1y = lo[1] * inv_dy, t2y = hi[1] * inv_dy;
  float t1z = lo[2] * inv_dz, t2z = hi[2] * inv_dz;

  float mn_x = fminf(t1x, t2x), mx_x = fmaxf(t1x, t2x);
  float mn_y = fminf(t1y, t2y), mx_y = fmaxf(t1y, t2y);
  float mn_z = fminf(t1z, t2z), mx_z = fmaxf(t1z, t2z);

  float t_enter = mn_x;
  int enter_ax = 0;
  if (mn_y > t_enter) { t_enter = mn_y; enter_ax = 1; }
  if (mn_z > t_enter) { t_enter = mn_z; enter_ax = 2; }

  float t_exit = mx_x;
  int exit_ax = 0;
  if (mx_y < t_exit) { t_exit = mx_y; exit_ax = 1; }
  if (mx_z < t_exit) { t_exit = mx_z; exit_ax = 2; }

  bool from_outside = t_enter > t_min;
  float t_hit = from_outside ? t_enter : t_exit;
  if (t_exit >= t_enter && t_hit > t_min && t_hit < t_max) {
    int ax = from_outside ? enter_ax : exit_ax;
    float sgn = (ax == 0) ? sx : ((ax == 1) ? sy : sz);
    float n_sgn = from_outside ? -sgn : sgn;
    out_code = (n_sgn >= 0.0f) ? (ax + 1) : -(ax + 1);
    return t_hit;
  }
  return kTMiss;
}

__device__ __forceinline__ bool slab_hit_only(
    float ox, float oy, float oz,
    const float h[3],
    float inv_dx, float inv_dy, float inv_dz,
    float t_min, float t_max) {
  float t1x = (-h[0] - ox) * inv_dx, t2x = (h[0] - ox) * inv_dx;
  float t1y = (-h[1] - oy) * inv_dy, t2y = (h[1] - oy) * inv_dy;
  float t1z = (-h[2] - oz) * inv_dz, t2z = (h[2] - oz) * inv_dz;
  float t_enter = fmaxf(fminf(t1x, t2x), fmaxf(fminf(t1y, t2y), fminf(t1z, t2z)));
  float t_exit = fminf(fmaxf(t1x, t2x), fminf(fmaxf(t1y, t2y), fmaxf(t1z, t2z)));
  float t_hit = (t_enter > t_min) ? t_enter : t_exit;
  return (t_exit >= t_enter) && (t_hit > t_min) && (t_hit < t_max);
}

__device__ __forceinline__ float convex5_intersect_plane(
    const float n[5][3], const float s[5],
    float rdx, float rdy, float rdz,
    float t_min, float t_max, int& out_plane) {
  float t_enter = -kTMiss;
  float t_exit = kTMiss;
  int enter_p = 0;
  int exit_p = 0;
#pragma unroll
  for (int p = 0; p < 5; ++p) {
    float v = n[p][0] * rdx + n[p][1] * rdy + n[p][2] * rdz;
    if (fabsf(v) < kEpsDir) {
      if (s[p] > 0.0f) return kTMiss;
    } else {
      float tp = -s[p] / v;
      if (v < -kEpsDir) {
        if (tp > t_enter) { t_enter = tp; enter_p = p; }
      } else {
        if (tp < t_exit) { t_exit = tp; exit_p = p; }
      }
    }
  }
  bool from_outside = t_enter > t_min;
  float t_hit = from_outside ? t_enter : t_exit;
  if (t_exit >= t_enter && t_hit > t_min && t_hit < t_max) {
    out_plane = from_outside ? enter_p : exit_p;
    return t_hit;
  }
  return kTMiss;
}

__device__ __forceinline__ bool convex5_hit_only(
    const float n[5][3], const float d[5],
    float ox, float oy, float oz,
    float rdx, float rdy, float rdz,
    float t_min, float t_max) {
  float t_enter = -kTMiss;
  float t_exit = kTMiss;
#pragma unroll
  for (int p = 0; p < 5; ++p) {
    float s = n[p][0] * ox + n[p][1] * oy + n[p][2] * oz - d[p];
    float v = n[p][0] * rdx + n[p][1] * rdy + n[p][2] * rdz;
    if (fabsf(v) < kEpsDir) {
      if (s > 0.0f) return false;
    } else {
      float tp = -s / v;
      if (v < -kEpsDir) {
        if (tp > t_enter) t_enter = tp;
      } else {
        if (tp < t_exit) t_exit = tp;
      }
    }
  }
  float t_hit = (t_enter > t_min) ? t_enter : t_exit;
  return (t_exit >= t_enter) && (t_hit > t_min) && (t_hit < t_max);
}

__device__ __forceinline__ float sphere_intersect(
    const float oc[3], float rdx, float rdy, float rdz,
    float radius, float t_min, float t_max) {
  float b = oc[0] * rdx + oc[1] * rdy + oc[2] * rdz;
  float vx = oc[0] - b * rdx;
  float vy = oc[1] - b * rdy;
  float vz = oc[2] - b * rdz;
  float disc = radius * radius - (vx * vx + vy * vy + vz * vz);
  if (disc < 0.0f) return kTMiss;
  float sq = (disc > kEpsNorm) ? sqrtf(disc) : 0.0f;
  float t0 = -b - sq;
  float t1 = -b + sq;
  float t_hit = (t0 > t_min) ? t0 : t1;
  return (t_hit > t_min && t_hit < t_max) ? t_hit : kTMiss;
}

__device__ __forceinline__ bool sphere_hit_only(
    float ocx, float ocy, float ocz,
    float rdx, float rdy, float rdz,
    float radius, float t_min, float t_max) {
  float b = ocx * rdx + ocy * rdy + ocz * rdz;
  float vx = ocx - b * rdx;
  float vy = ocy - b * rdy;
  float vz = ocz - b * rdz;
  float disc = radius * radius - (vx * vx + vy * vy + vz * vz);
  if (disc < 0.0f) return false;
  float sq = (disc > kEpsNorm) ? sqrtf(disc) : 0.0f;
  float t0 = -b - sq;
  float t1 = -b + sq;
  float t_hit = (t0 > t_min) ? t0 : t1;
  return (t_hit > t_min) && (t_hit < t_max);
}

__device__ __forceinline__ bool trace_shadow_smem(
    const SharedScene& sc,
    float ox, float oy, float oz,
    float sdx, float sdy, float sdz,
    float inv_sdx, float inv_sdy, float inv_sdz,
    float max_ray_dist) {
  // 1. Boxes
  for (int i = 0; i < sc.n_boxes; ++i) {
    if (slab_hit_only(
            ox - sc.bx_pos[i][0], oy - sc.bx_pos[i][1], oz - sc.bx_pos[i][2],
            sc.bx_size[i], inv_sdx, inv_sdy, inv_sdz, kShadowTMin, max_ray_dist)) {
      return true;
    }
  }
  // 2. Ramps
  for (int i = 0; i < sc.n_ramps; ++i) {
    if (convex5_hit_only(
            sc.rp_n[i], sc.rp_d[i], ox, oy, oz, sdx, sdy, sdz,
            kShadowTMin, max_ray_dist)) {
      return true;
    }
  }
  // 3. Objects
  for (int i = 0; i < sc.n_objs; ++i) {
    uint8_t shp = sc.ob_shape[i];
    if (shp == kShapeSphere) {
      float oc[3] = {ox - sc.ob_pos[i][0], oy - sc.ob_pos[i][1], oz - sc.ob_pos[i][2]};
      if (sphere_intersect(oc, sdx, sdy, sdz, kSphereRadius, kShadowTMin, max_ray_dist) < max_ray_dist) {
        return true;
      }
    } else if (shp == kShapePyramid) {
      if (convex5_hit_only(
              sc.ob_pn[i], sc.ob_pd[i], ox, oy, oz, sdx, sdy, sdz,
              kShadowTMin, max_ray_dist)) {
        return true;
      }
    } else {
      // Cube or Wall OBB
      float dx = ox - sc.ob_pos[i][0];
      float dy = oy - sc.ob_pos[i][1];
      float dz = oz - sc.ob_pos[i][2];
      const float* R = sc.ob_rot[i];
      float olx = R[0] * dx + R[3] * dy + R[6] * dz;
      float oly = R[1] * dx + R[4] * dy + R[7] * dz;
      float olz = R[2] * dx + R[5] * dy + R[8] * dz;
      float dlx = R[0] * sdx + R[3] * sdy + R[6] * sdz;
      float dly = R[1] * sdx + R[4] * sdy + R[7] * sdz;
      float dlz = R[2] * sdx + R[5] * sdy + R[8] * sdz;
      float dummy;
      float idlx = safe_inv(dlx, dummy);
      float idly = safe_inv(dly, dummy);
      float idlz = safe_inv(dlz, dummy);
      if (slab_hit_only(olx, oly, olz, sc.ob_half[i], idlx, idly, idlz,
                        kShadowTMin, max_ray_dist)) {
        return true;
      }
    }
  }
  return false;
}

__global__ void xland_render_rgb_kernel(
    const float* __restrict__ box_pos,
    const float* __restrict__ box_size,
    const float* __restrict__ box_color,
    const bool* __restrict__ box_active,
    const float* __restrict__ ramp_pos,
    const float* __restrict__ ramp_yaw,
    const float* __restrict__ ramp_size,
    const float* __restrict__ ramp_color,
    const bool* __restrict__ ramp_active,
    const float* __restrict__ obj_pos,
    const float* __restrict__ obj_quat,
    const int32_t* __restrict__ obj_shape,
    const int32_t* __restrict__ obj_color,
    const bool* __restrict__ obj_active,
    const float* __restrict__ player_pos,
    const float* __restrict__ player_yaw,
    const float* __restrict__ player_pitch,
    const int32_t* __restrict__ held_obj_idx,
    const bool* __restrict__ shadows_flag,
    uint8_t* __restrict__ rgb_out,
    int total_batch,
    int tiles_per_env,
    int height,
    int width,
    int n_boxes_in,
    int n_ramps_in,
    int n_objs_in,
    float eye_height_offset,
    float tan_half_x,
    float tan_half_y,
    float persp_pixel_scale,
    float max_ray_distance,
    float tile_size,
    float height_step,
    float sun_x, float sun_y, float sun_z,
    float fill_x, float fill_y, float fill_z,
    int static_shadows) {
  int env_idx = blockIdx.x / tiles_per_env;
  int tile_idx = blockIdx.x % tiles_per_env;
  if (env_idx >= total_batch) return;

  __shared__ SharedScene sc;
  int tid = threadIdx.x;

  // Base pointers for this environment
  const float* b_pos = box_pos + (size_t)env_idx * n_boxes_in * 3;
  const float* b_size = box_size + (size_t)env_idx * n_boxes_in * 3;
  const float* b_col = box_color + (size_t)env_idx * n_boxes_in * 3;
  const bool* b_act = box_active + (size_t)env_idx * n_boxes_in;

  const float* r_pos = ramp_pos + (size_t)env_idx * n_ramps_in * 3;
  const float* r_yaw = ramp_yaw + (size_t)env_idx * n_ramps_in;
  const float* r_size = ramp_size + (size_t)env_idx * n_ramps_in * 3;
  const float* r_col = ramp_color + (size_t)env_idx * n_ramps_in * 3;
  const bool* r_act = ramp_active + (size_t)env_idx * n_ramps_in;

  const float* o_pos = obj_pos + (size_t)env_idx * n_objs_in * 3;
  const float* o_quat = obj_quat + (size_t)env_idx * n_objs_in * 4;
  const int32_t* o_shp = obj_shape + (size_t)env_idx * n_objs_in;
  const int32_t* o_col = obj_color + (size_t)env_idx * n_objs_in;
  const bool* o_act = obj_active + (size_t)env_idx * n_objs_in;

  // Phase 1: Thread 0 computes camera basis + deterministic active compaction index lists
  if (tid == 0) {
    float px = player_pos[env_idx * 3 + 0];
    float py = player_pos[env_idx * 3 + 1];
    float pz = player_pos[env_idx * 3 + 2];
    sc.eye[0] = px;
    sc.eye[1] = py;
    sc.eye[2] = pz + eye_height_offset;

    float yaw = player_yaw[env_idx];
    float pitch = player_pitch[env_idx];
    float cy = cosf(yaw), sy = sinf(yaw);
    float cp = cosf(pitch), sp = sinf(pitch);

    float fx = cp * cy, fy = cp * sy, fz = sp;
    float rx = sy, ry = -cy, rz = 0.0f;
    // cam_up = cross(right, forward)
    float ux = ry * fz - rz * fy;
    float uy = rz * fx - rx * fz;
    float uz = rx * fy - ry * fx;

    sc.forward[0] = fx; sc.forward[1] = fy; sc.forward[2] = fz;
    sc.right[0] = rx;   sc.right[1] = ry;   sc.right[2] = rz;
    sc.cam_up[0] = ux;  sc.cam_up[1] = uy;  sc.cam_up[2] = uz;
    sc.held_idx = held_obj_idx[env_idx];
    sc.do_shadows = (static_shadows != 0 && shadows_flag[env_idx]) ? 1 : 0;

    bool cull_behind = (sc.do_shadows == 0);

    int nb = 0;
    for (int i = 0; i < n_boxes_in; ++i) {
      if (!b_act[i]) continue;
      float bz = b_pos[i * 3 + 2];
      float sx = b_size[i * 3 + 0], sy_ = b_size[i * 3 + 1], sz = b_size[i * 3 + 2];
      if (bz <= kMinValidZ || sx <= 0.0f || sy_ <= 0.0f || sz <= 0.0f) continue;
      if (cull_behind) {
        float dx = b_pos[i * 3 + 0] - sc.eye[0];
        float dy = b_pos[i * 3 + 1] - sc.eye[1];
        float dz = bz - sc.eye[2];
        float rad = sqrtf(sx * sx + sy_ * sy_ + sz * sz);
        if (dx * fx + dy * fy + dz * fz + rad < kPrimaryTMin) continue;
      }
      sc.box_src[nb++] = i;
    }
    sc.n_boxes = nb;

    int nr = 0;
    for (int i = 0; i < n_ramps_in; ++i) {
      if (!r_act[i]) continue;
      float rz_ = r_pos[i * 3 + 2];
      float sx = r_size[i * 3 + 0], sy_ = r_size[i * 3 + 1], sz = r_size[i * 3 + 2];
      if (rz_ <= kMinValidZ || sx <= 0.0f || sy_ <= 0.0f || sz <= 0.0f) continue;
      if (cull_behind) {
        float dx = r_pos[i * 3 + 0] - sc.eye[0];
        float dy = r_pos[i * 3 + 1] - sc.eye[1];
        float dz = rz_ - sc.eye[2];
        float rad = sqrtf(sx * sx + sy_ * sy_ + sz * sz);
        if (dx * fx + dy * fy + dz * fz + rad < kPrimaryTMin) continue;
      }
      sc.ramp_src[nr++] = i;
    }
    sc.n_ramps = nr;

    int no = 0;
    for (int i = 0; i < n_objs_in; ++i) {
      if (!o_act[i]) continue;
      int shp = o_shp[i];
      if (shp < kShapeWall || shp > kShapePyramid) continue;
      float oz = o_pos[i * 3 + 2];
      if (oz <= kMinValidZ) continue;
      if (cull_behind) {
        float dx = o_pos[i * 3 + 0] - sc.eye[0];
        float dy = o_pos[i * 3 + 1] - sc.eye[1];
        float dz = oz - sc.eye[2];
        float rad = (shp == kShapeWall) ? 1.05f : 0.55f;
        if (dx * fx + dy * fy + dz * fz + rad < kPrimaryTMin) continue;
      }
      sc.obj_src[no++] = i;
    }
    sc.n_objs = no;
  }
  __syncthreads();

  // Phase 2: Cooperative parallel geometry precomputation into SMEM
  if (tid < sc.n_boxes) {
    int src = sc.box_src[tid];
    float px = b_pos[src * 3 + 0], py = b_pos[src * 3 + 1], pz = b_pos[src * 3 + 2];
    float sx = b_size[src * 3 + 0], sy = b_size[src * 3 + 1], sz = b_size[src * 3 + 2];
    sc.bx_pos[tid][0] = px; sc.bx_pos[tid][1] = py; sc.bx_pos[tid][2] = pz;
    sc.bx_size[tid][0] = sx; sc.bx_size[tid][1] = sy; sc.bx_size[tid][2] = sz;
    float olx = sc.eye[0] - px, oly = sc.eye[1] - py, olz = sc.eye[2] - pz;
    sc.bx_lo[tid][0] = -sx - olx; sc.bx_hi[tid][0] = sx - olx;
    sc.bx_lo[tid][1] = -sy - oly; sc.bx_hi[tid][1] = sy - oly;
    sc.bx_lo[tid][2] = -sz - olz; sc.bx_hi[tid][2] = sz - olz;

    float top_z = pz + sz;
    bool is_floor = top_z < 3.3f;
    sc.bx_is_floor[tid] = is_floor ? 1 : 0;
    float cr = b_col[src * 3 + 0], cg = b_col[src * 3 + 1], cb = b_col[src * 3 + 2];
    if (fabsf(cr) + fabsf(cg) + fabsf(cb) > 1e-4f) {
      sc.bx_alb[tid][0] = clampf(cr, 0.0f, 1.0f);
      sc.bx_alb[tid][1] = clampf(cg, 0.0f, 1.0f);
      sc.bx_alb[tid][2] = clampf(cb, 0.0f, 1.0f);
    } else if (is_floor) {
      int lvl = (int)lrintf(top_z / height_step);
      lvl = max(0, min(3, lvl));
      floor_palette(lvl, sc.bx_alb[tid][0], sc.bx_alb[tid][1], sc.bx_alb[tid][2]);
    } else {
      sc.bx_alb[tid][0] = 0.18f; sc.bx_alb[tid][1] = 0.19f; sc.bx_alb[tid][2] = 0.22f;
    }
  }

  if (tid < sc.n_ramps) {
    int src = sc.ramp_src[tid];
    float px = r_pos[src * 3 + 0], py = r_pos[src * 3 + 1], pz = r_pos[src * 3 + 2];
    float hx = r_size[src * 3 + 0], hy = r_size[src * 3 + 1], hz = r_size[src * 3 + 2];
    float yaw = r_yaw[src];
    float c = cosf(yaw), s = sinf(yaw);

    sc.rp_pos[tid][0] = px; sc.rp_pos[tid][1] = py;
    sc.rp_cs[tid][0] = c;   sc.rp_cs[tid][1] = s;
    sc.rp_hxy[tid][0] = fmaxf(hx, 1e-4f);
    sc.rp_hxy[tid][1] = fmaxf(hy, 1e-4f);

    float len_sq = hx * hx + hz * hz;
    float sx = 0.0f, sz = 1.0f;
    if (len_sq > kEpsNorm) {
      float inv_l = rsqrtf(len_sq);
      sx = -hz * inv_l;
      sz = hx * inv_l;
    }

    float n_loc[5][3] = {
        {0.0f, 0.0f, -1.0f},
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, -1.0f, 0.0f},
        {sx, 0.0f, sz},
    };
    float d_loc[5] = {hz, hx, hy, hy, 0.0f};
#pragma unroll
    for (int p = 0; p < 5; ++p) {
      float nx = c * n_loc[p][0] - s * n_loc[p][1];
      float ny = s * n_loc[p][0] + c * n_loc[p][1];
      float nz = n_loc[p][2];
      float dw = d_loc[p] + nx * px + ny * py + nz * pz;
      sc.rp_n[tid][p][0] = nx; sc.rp_n[tid][p][1] = ny; sc.rp_n[tid][p][2] = nz;
      sc.rp_d[tid][p] = dw;
      sc.rp_s[tid][p] = nx * sc.eye[0] + ny * sc.eye[1] + nz * sc.eye[2] - dw;
    }

    float cr = r_col[src * 3 + 0], cg = r_col[src * 3 + 1], cb = r_col[src * 3 + 2];
    if (fabsf(cr) + fabsf(cg) + fabsf(cb) > 1e-4f) {
      float r0 = clampf(cr, 0.0f, 1.0f), g0 = clampf(cg, 0.0f, 1.0f), b0 = clampf(cb, 0.0f, 1.0f);
      sc.rp_clow[tid][0] = r0; sc.rp_clow[tid][1] = g0; sc.rp_clow[tid][2] = b0;
      sc.rp_chigh[tid][0] = r0; sc.rp_chigh[tid][1] = g0; sc.rp_chigh[tid][2] = b0;
    } else {
      int lvl = (int)lrintf((pz + hz) / height_step);
      lvl = max(0, min(3, lvl));
      int low_lvl = max(lvl - 1, 0);
      floor_palette(low_lvl, sc.rp_clow[tid][0], sc.rp_clow[tid][1], sc.rp_clow[tid][2]);
      floor_palette(lvl, sc.rp_chigh[tid][0], sc.rp_chigh[tid][1], sc.rp_chigh[tid][2]);
    }
  }

  if (tid < sc.n_objs) {
    int src = sc.obj_src[tid];
    int shp = o_shp[src];
    sc.ob_shape[tid] = (uint8_t)shp;
    sc.ob_orig_idx[tid] = src;

    float px = o_pos[src * 3 + 0], py = o_pos[src * 3 + 1], pz = o_pos[src * 3 + 2];
    sc.ob_pos[tid][0] = px; sc.ob_pos[tid][1] = py; sc.ob_pos[tid][2] = pz;
    float ocx = sc.eye[0] - px, ocy = sc.eye[1] - py, ocz = sc.eye[2] - pz;
    sc.ob_oc[tid][0] = ocx; sc.ob_oc[tid][1] = ocy; sc.ob_oc[tid][2] = ocz;

    object_palette(o_col[src], sc.ob_alb[tid][0], sc.ob_alb[tid][1], sc.ob_alb[tid][2]);

    float R[9];
    quat_to_mat(o_quat[src * 4 + 0], o_quat[src * 4 + 1],
                o_quat[src * 4 + 2], o_quat[src * 4 + 3], R);
#pragma unroll
    for (int k = 0; k < 9; ++k) sc.ob_rot[tid][k] = R[k];

    if (shp == kShapeCube || shp == kShapeWall) {
      float hx = (shp == kShapeWall) ? 0.15f : 0.30f;
      float hy = (shp == kShapeWall) ? 0.65f : 0.30f;
      float hz = (shp == kShapeWall) ? 0.75f : 0.30f;
      sc.ob_half[tid][0] = hx; sc.ob_half[tid][1] = hy; sc.ob_half[tid][2] = hz;
      float olx = R[0] * ocx + R[3] * ocy + R[6] * ocz;
      float oly = R[1] * ocx + R[4] * ocy + R[7] * ocz;
      float olz = R[2] * ocx + R[5] * ocy + R[8] * ocz;
      sc.ob_lo[tid][0] = -hx - olx; sc.ob_hi[tid][0] = hx - olx;
      sc.ob_lo[tid][1] = -hy - oly; sc.ob_hi[tid][1] = hy - oly;
      sc.ob_lo[tid][2] = -hz - olz; sc.ob_hi[tid][2] = hz - olz;
    } else if (shp == kShapePyramid) {
      float b = kPyrHalfBase, h = kPyrHalfHeight;
      float inv_l = rsqrtf(4.0f * h * h + b * b);
      float nx_l = 2.0f * h * inv_l;
      float nz_l = b * inv_l;
      float d_side = b * h * inv_l;
      float nl[5][3] = {
          {0.0f, 0.0f, -1.0f},
          {nx_l, 0.0f, nz_l},
          {-nx_l, 0.0f, nz_l},
          {0.0f, nx_l, nz_l},
          {0.0f, -nx_l, nz_l},
      };
      float dl[5] = {h, d_side, d_side, d_side, d_side};
#pragma unroll
      for (int p = 0; p < 5; ++p) {
        float nx = R[0] * nl[p][0] + R[1] * nl[p][1] + R[2] * nl[p][2];
        float ny = R[3] * nl[p][0] + R[4] * nl[p][1] + R[5] * nl[p][2];
        float nz = R[6] * nl[p][0] + R[7] * nl[p][1] + R[8] * nl[p][2];
        float dw = dl[p] + nx * px + ny * py + nz * pz;
        sc.ob_pn[tid][p][0] = nx; sc.ob_pn[tid][p][1] = ny; sc.ob_pn[tid][p][2] = nz;
        sc.ob_pd[tid][p] = dw;
        sc.ob_ps[tid][p] = nx * sc.eye[0] + ny * sc.eye[1] + nz * sc.eye[2] - dw;
      }
    }
  }
  __syncthreads();

  // Precompute reciprocal sun dir for shadows
  float dummy_s;
  float inv_sdx = safe_inv(sun_x, dummy_s);
  float inv_sdy = safe_inv(sun_y, dummy_s);
  float inv_sdz = safe_inv(sun_z, dummy_s);

  int num_pixels = height * width;
  uint8_t* out_env = rgb_out + (size_t)env_idx * num_pixels * 3;
  float inv_w = 1.0f / (float)width;
  float inv_h = 1.0f / (float)height;

  // Phase 3: Grid-stride pixel raytracing loop purely in registers + SMEM
  int stride = blockDim.x * tiles_per_env;
  int start_pix = tile_idx * blockDim.x + tid;

  for (int pix = start_pix; pix < num_pixels; pix += stride) {
    int row = pix / width;
    int col = pix - row * width;

    float u = (((col + 0.5f) * inv_w) * 2.0f - 1.0f) * tan_half_x;
    float v = (1.0f - ((row + 0.5f) * inv_h) * 2.0f) * tan_half_y;

    float rdx = sc.forward[0] + u * sc.right[0] + v * sc.cam_up[0];
    float rdy = sc.forward[1] + u * sc.right[1] + v * sc.cam_up[1];
    float rdz = sc.forward[2] + u * sc.right[2] + v * sc.cam_up[2];
    float inv_rlen = rsqrtf(fmaxf(rdx * rdx + rdy * rdy + rdz * rdz, kEpsNorm));
    rdx *= inv_rlen; rdy *= inv_rlen; rdz *= inv_rlen;

    float sx, sy, sz;
    float inv_dx = safe_inv(rdx, sx);
    float inv_dy = safe_inv(rdy, sy);
    float inv_dz = safe_inv(rdz, sz);

    float t_best = kTMiss;
    int hit_cat = -1;  // 0=box, 1=ramp, 2=obj
    int hit_idx = 0;
    int hit_code = 0;  // axis code for box/obb, plane idx for ramp/pyr

    // 1. Terrain boxes
    int nb = sc.n_boxes;
    for (int i = 0; i < nb; ++i) {
      int code = 0;
      float t = slab_intersect_code(
          sc.bx_lo[i], sc.bx_hi[i], inv_dx, inv_dy, inv_dz, sx, sy, sz,
          kPrimaryTMin, fminf(t_best, max_ray_distance), code);
      if (t < t_best) {
        t_best = t; hit_cat = 0; hit_idx = i; hit_code = code;
      }
    }

    // 2. Ramps
    int nr = sc.n_ramps;
    for (int i = 0; i < nr; ++i) {
      int pl = 0;
      float t = convex5_intersect_plane(
          sc.rp_n[i], sc.rp_s[i], rdx, rdy, rdz,
          kPrimaryTMin, fminf(t_best, max_ray_distance), pl);
      if (t < t_best) {
        t_best = t; hit_cat = 1; hit_idx = i; hit_code = pl;
      }
    }

    // 3. Dynamic objects (ONLY test each object's true shape!)
    int no = sc.n_objs;
    for (int i = 0; i < no; ++i) {
      uint8_t shp = sc.ob_shape[i];
      float t_lim = fminf(t_best, max_ray_distance);
      if (shp == kShapeSphere) {
        float t = sphere_intersect(sc.ob_oc[i], rdx, rdy, rdz, kSphereRadius, kPrimaryTMin, t_lim);
        if (t < t_best) {
          t_best = t; hit_cat = 2; hit_idx = i; hit_code = 0;
        }
      } else if (shp == kShapePyramid) {
        int pl = 0;
        float t = convex5_intersect_plane(
            sc.ob_pn[i], sc.ob_ps[i], rdx, rdy, rdz, kPrimaryTMin, t_lim, pl);
        if (t < t_best) {
          t_best = t; hit_cat = 2; hit_idx = i; hit_code = pl;
        }
      } else {
        // Cube or Wall OBB
        const float* R = sc.ob_rot[i];
        float dlx = R[0] * rdx + R[3] * rdy + R[6] * rdz;
        float dly = R[1] * rdx + R[4] * rdy + R[7] * rdz;
        float dlz = R[2] * rdx + R[5] * rdy + R[8] * rdz;
        float lsx, lsy, lsz;
        float idlx = safe_inv(dlx, lsx);
        float idly = safe_inv(dly, lsy);
        float idlz = safe_inv(dlz, lsz);
        int code = 0;
        float t = slab_intersect_code(
            sc.ob_lo[i], sc.ob_hi[i], idlx, idly, idlz, lsx, lsy, lsz,
            kPrimaryTMin, t_lim, code);
        if (t < t_best) {
          t_best = t; hit_cat = 2; hit_idx = i; hit_code = code;
        }
      }
    }

    float out_r, out_g, out_b;
    if (hit_cat < 0 || t_best >= max_ray_distance) {
      // Sky gradient on miss
      float t_sky = powf(clampf(rdz, 0.0f, 1.0f), 0.70f);
      out_r = 0.76f * (1.0f - t_sky) + 0.38f * t_sky;
      out_g = 0.88f * (1.0f - t_sky) + 0.64f * t_sky;
      out_b = 0.98f * (1.0f - t_sky) + 0.92f * t_sky;
    } else {
      float hx = sc.eye[0] + t_best * rdx;
      float hy = sc.eye[1] + t_best * rdy;
      float hz = sc.eye[2] + t_best * rdz;

      float nx = 0.0f, ny = 0.0f, nz = 1.0f;
      float alb_r = 0.5f, alb_g = 0.5f, alb_b = 0.5f;
      bool grid_eligible = false;

      if (hit_cat == 0) {
        int ax = abs(hit_code) - 1;
        float sgn = (hit_code > 0) ? 1.0f : -1.0f;
        nx = (ax == 0) ? sgn : 0.0f;
        ny = (ax == 1) ? sgn : 0.0f;
        nz = (ax == 2) ? sgn : 0.0f;
        alb_r = sc.bx_alb[hit_idx][0];
        alb_g = sc.bx_alb[hit_idx][1];
        alb_b = sc.bx_alb[hit_idx][2];
        grid_eligible = (sc.bx_is_floor[hit_idx] != 0) && (nz > 0.7f);
      } else if (hit_cat == 1) {
        nx = sc.rp_n[hit_idx][hit_code][0];
        ny = sc.rp_n[hit_idx][hit_code][1];
        nz = sc.rp_n[hit_idx][hit_code][2];
        float ddx = hx - sc.rp_pos[hit_idx][0];
        float ddy = hy - sc.rp_pos[hit_idx][1];
        float rx_loc = sc.rp_cs[hit_idx][0] * ddx + sc.rp_cs[hit_idx][1] * ddy;
        float u_ramp = clampf(0.5f * (rx_loc / sc.rp_hxy[hit_idx][0] + 1.0f), 0.0f, 1.0f);
        alb_r = sc.rp_clow[hit_idx][0] * (1.0f - u_ramp) + sc.rp_chigh[hit_idx][0] * u_ramp;
        alb_g = sc.rp_clow[hit_idx][1] * (1.0f - u_ramp) + sc.rp_chigh[hit_idx][1] * u_ramp;
        alb_b = sc.rp_clow[hit_idx][2] * (1.0f - u_ramp) + sc.rp_chigh[hit_idx][2] * u_ramp;
        grid_eligible = (nz > 0.35f);
      } else {
        uint8_t shp = sc.ob_shape[hit_idx];
        alb_r = sc.ob_alb[hit_idx][0];
        alb_g = sc.ob_alb[hit_idx][1];
        alb_b = sc.ob_alb[hit_idx][2];
        if (shp == kShapeSphere) {
          float dx = hx - sc.ob_pos[hit_idx][0];
          float dy = hy - sc.ob_pos[hit_idx][1];
          float dz = hz - sc.ob_pos[hit_idx][2];
          float dsq = dx * dx + dy * dy + dz * dz;
          if (dsq > kEpsNorm) {
            float inv = rsqrtf(dsq);
            nx = dx * inv; ny = dy * inv; nz = dz * inv;
          }
        } else if (shp == kShapePyramid) {
          nx = sc.ob_pn[hit_idx][hit_code][0];
          ny = sc.ob_pn[hit_idx][hit_code][1];
          nz = sc.ob_pn[hit_idx][hit_code][2];
        } else {
          int ax = abs(hit_code) - 1;
          float sgn = (hit_code > 0) ? 1.0f : -1.0f;
          const float* R = sc.ob_rot[hit_idx];
          nx = R[ax] * sgn;
          ny = R[3 + ax] * sgn;
          nz = R[6 + ax] * sgn;
        }
      }

      // Procedural 1.5m tile grid lines on walkable floors & ramp slopes
      if (grid_eligible) {
        float mx = hx - floorf(hx / tile_size) * tile_size;
        float my = hy - floorf(hy / tile_size) * tile_size;
        float d_grid = fminf(fminf(mx, tile_size - mx), fminf(my, tile_size - my));
        float cos_v = fmaxf(fabsf(-(nx * rdx + ny * rdy + nz * rdz)), 0.15f);
        float pix_w = (t_best * persp_pixel_scale) / cos_v;
        float aa = fmaxf(0.010f, 0.85f * pix_w);
        float line_m = 1.0f - clampf((d_grid - 0.016f) / aa, 0.0f, 1.0f);
        float fade = clampf(0.045f / fmaxf(pix_w, 1e-4f), 0.15f, 1.0f);
        float mult = 1.0f - 0.22f * fade * line_m;
        alb_r *= mult; alb_g *= mult; alb_b *= mult;
      }

      float ndotl = fmaxf(nx * sun_x + ny * sun_y + nz * sun_z, 0.0f);
      float ndotf = fmaxf(nx * fill_x + ny * fill_y + nz * fill_z, 0.0f);

      float vis = 1.0f;
      if (sc.do_shadows != 0 && ndotl > 0.0f) {
        if (trace_shadow_smem(
                sc,
                hx + nx * kShadowNormalBias,
                hy + ny * kShadowNormalBias,
                hz + nz * kShadowNormalBias,
                sun_x, sun_y, sun_z, inv_sdx, inv_sdy, inv_sdz,
                max_ray_distance)) {
          vis = 0.0f;
        }
      }

      // Linear-light illumination + 1/2.2 sRGB encoding
      float lin_r = powf(clampf(alb_r, 0.0f, 1.0f), 2.2f);
      float lin_g = powf(clampf(alb_g, 0.0f, 1.0f), 2.2f);
      float lin_b = powf(clampf(alb_b, 0.0f, 1.0f), 2.2f);

      float hemi = 0.5f * nz + 0.5f;
      float amb_r = 0.20f * (1.0f - hemi) + 0.30f * hemi;
      float amb_g = 0.19f * (1.0f - hemi) + 0.34f * hemi;
      float amb_b = 0.17f * (1.0f - hemi) + 0.40f * hemi;

      float sun_w = 0.72f * ndotl * vis;
      float fill_w = 0.14f * ndotf;

      float lr = clampf(lin_r * (amb_r + 1.00f * sun_w + 0.75f * fill_w), 0.0f, 1.0f);
      float lg = clampf(lin_g * (amb_g + 0.98f * sun_w + 0.85f * fill_w), 0.0f, 1.0f);
      float lb = clampf(lin_b * (amb_b + 0.94f * sun_w + 1.00f * fill_w), 0.0f, 1.0f);

      constexpr float kInvGamma = 1.0f / 2.2f;
      out_r = powf(lr, kInvGamma);
      out_g = powf(lg, kInvGamma);
      out_b = powf(lb, kInvGamma);

      // Held-object cyan Fresnel rim cue
      if (hit_cat == 2 && sc.held_idx >= 0 && sc.ob_orig_idx[hit_idx] == sc.held_idx) {
        float ndotv = clampf(-(nx * rdx + ny * rdy + nz * rdz), 0.0f, 1.0f);
        float rim_w = 0.38f * powf(1.0f - ndotv, 2.2f);
        out_r = out_r * (1.0f - rim_w) + 0.40f * rim_w;
        out_g = out_g * (1.0f - rim_w) + 0.88f * rim_w;
        out_b = out_b * (1.0f - rim_w) + 1.00f * rim_w;
      }
    }

    size_t base = (size_t)pix * 3;
    out_env[base + 0] = (uint8_t)lrintf(clampf(out_r * 255.0f, 0.0f, 255.0f));
    out_env[base + 1] = (uint8_t)lrintf(clampf(out_g * 255.0f, 0.0f, 255.0f));
    out_env[base + 2] = (uint8_t)lrintf(clampf(out_b * 255.0f, 0.0f, 255.0f));
  }
}

ffi::Error RenderRgbFfiImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> box_pos,
    ffi::Buffer<ffi::F32> box_size,
    ffi::Buffer<ffi::F32> box_color,
    ffi::Buffer<ffi::PRED> box_active,
    ffi::Buffer<ffi::F32> ramp_pos,
    ffi::Buffer<ffi::F32> ramp_yaw,
    ffi::Buffer<ffi::F32> ramp_size,
    ffi::Buffer<ffi::F32> ramp_color,
    ffi::Buffer<ffi::PRED> ramp_active,
    ffi::Buffer<ffi::F32> obj_pos,
    ffi::Buffer<ffi::F32> obj_quat,
    ffi::Buffer<ffi::S32> obj_shape,
    ffi::Buffer<ffi::S32> obj_color,
    ffi::Buffer<ffi::PRED> obj_active,
    ffi::Buffer<ffi::F32> player_pos,
    ffi::Buffer<ffi::F32> player_yaw,
    ffi::Buffer<ffi::F32> player_pitch,
    ffi::Buffer<ffi::S32> held_obj_idx,
    ffi::Buffer<ffi::PRED> shadows_flag,
    ffi::ResultBuffer<ffi::U8> rgb_out,
    int32_t height,
    int32_t width,
    int32_t n_boxes,
    int32_t n_ramps,
    int32_t n_objs,
    float eye_height_offset,
    float fov_y_deg,
    float max_ray_distance,
    float tile_size,
    float height_step,
    float sun_x,
    float sun_y,
    float sun_z,
    int32_t static_shadows) {
  if (n_boxes > kMaxBoxes || n_ramps > kMaxRamps || n_objs > kMaxObjs) {
    return ffi::Error::InvalidArgument(
        "Scene primitive counts exceed CUDA SMEM limits (64 boxes, 32 ramps, 32 objs).");
  }
  int64_t pixels_per_env = (int64_t)height * (int64_t)width;
  if (pixels_per_env <= 0) {
    return ffi::Error::InvalidArgument("height and width must be positive.");
  }
  int64_t total_elems = rgb_out->element_count();
  int total_batch = (int)(total_elems / (pixels_per_env * 3));
  if (total_batch <= 0) {
    return ffi::Error::Success();
  }

  float tan_half_y = tanf(fov_y_deg * (3.14159265358979323846f / 360.0f));
  float tan_half_x = tan_half_y * ((float)width / (float)height);
  float persp_pixel_scale = (2.0f * tan_half_y) / (float)height;

  // Normalized fill light direction (-0.7, 0.3, 0.6)
  constexpr float kFillNorm = 0.9695359714832658f;  // sqrt(0.49 + 0.09 + 0.36)
  float fill_x = -0.7f / kFillNorm;
  float fill_y = 0.3f / kFillNorm;
  float fill_z = 0.6f / kFillNorm;

  constexpr int kThreads = 256;
  int max_tiles_for_pixels = (int)((pixels_per_env + kThreads - 1) / kThreads);
  // Keep all 108 A100 SMs busy at small batch sizes (B=1..128) AND high-res human play
  int target_blocks = 432;  // 4 blocks/SM on A100
  int tiles_per_env = 1;
  if (total_batch < target_blocks) {
    tiles_per_env = (target_blocks + total_batch - 1) / total_batch;
    if (tiles_per_env > max_tiles_for_pixels) tiles_per_env = max_tiles_for_pixels;
    if (tiles_per_env < 1) tiles_per_env = 1;
  }
  // For high-resolution frames (e.g. 640x480), ensure enough tiles even at small B
  if (pixels_per_env >= 65536 && tiles_per_env < max_tiles_for_pixels) {
    int hi_tiles = min(max_tiles_for_pixels, 256);
    if (hi_tiles > tiles_per_env) tiles_per_env = hi_tiles;
  }

  dim3 grid((unsigned int)(total_batch * tiles_per_env));
  dim3 block(kThreads);

  xland_render_rgb_kernel<<<grid, block, 0, stream>>>(
      box_pos.typed_data(),
      box_size.typed_data(),
      box_color.typed_data(),
      box_active.typed_data(),
      ramp_pos.typed_data(),
      ramp_yaw.typed_data(),
      ramp_size.typed_data(),
      ramp_color.typed_data(),
      ramp_active.typed_data(),
      obj_pos.typed_data(),
      obj_quat.typed_data(),
      obj_shape.typed_data(),
      obj_color.typed_data(),
      obj_active.typed_data(),
      player_pos.typed_data(),
      player_yaw.typed_data(),
      player_pitch.typed_data(),
      held_obj_idx.typed_data(),
      shadows_flag.typed_data(),
      rgb_out->typed_data(),
      total_batch,
      tiles_per_env,
      height,
      width,
      n_boxes,
      n_ramps,
      n_objs,
      eye_height_offset,
      tan_half_x,
      tan_half_y,
      persp_pixel_scale,
      max_ray_distance,
      tile_size,
      height_step,
      sun_x, sun_y, sun_z,
      fill_x, fill_y, fill_z,
      static_shadows);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

// =============================================================================
// Fused SMEM-Cached compute_see_matrix Kernel
// =============================================================================
struct __align__(16) SharedSeeScene {
  // Per-env player & camera basis
  float player_pos[3];
  float eye[3];
  float forward[3];
  float right[3];
  float cam_up[3];

  // Compacted active counts & index maps
  int n_boxes;
  int n_ramps;
  int n_objs;
  int box_src[kMaxBoxes];
  int ramp_src[kMaxRamps];
  int obj_src[kMaxObjs];

  // Compacted active terrain boxes
  float bx_pos[kMaxBoxes][3];
  float bx_size[kMaxBoxes][3];

  // Compacted active ramps (5-plane convex wedges)
  float rp_n[kMaxRamps][5][3];
  float rp_d[kMaxRamps][5];

  // Compacted active dynamic objects
  uint8_t ob_shape[kMaxObjs];
  int ob_orig_idx[kMaxObjs];
  float ob_pos[kMaxObjs][3];
  float ob_rot[kMaxObjs][9];    // row-major local->world R
  float ob_half[kMaxObjs][3];   // half-extents for cube/wall
  float ob_pn[kMaxObjs][5][3];  // world pyramid plane normals
  float ob_pd[kMaxObjs][5];     // world pyramid plane offsets
};

__device__ __forceinline__ bool is_segment_clear_smem(
    const SharedSeeScene& sc,
    float ox, float oy, float oz,
    float tx, float ty, float tz,
    int ig_a, int ig_b) {
  float dx = tx - ox;
  float dy = ty - oy;
  float dz = tz - oz;
  float dist_sq = dx * dx + dy * dy + dz * dz;
  if (dist_sq <= 1e-10f) return true;

  float dist = sqrtf(fmaxf(dist_sq, kEpsNorm));
  float inv_dist = 1.0f / dist;
  float rdx = dx * inv_dist;
  float rdy = dy * inv_dist;
  float rdz = dz * inv_dist;

  constexpr float kLosEps = 1e-4f;
  float t_min = kLosEps;
  float t_max = fmaxf(dist - kLosEps, kLosEps);
  if (t_max <= t_min) return true;

  float dummy;
  float inv_dx = safe_inv(rdx, dummy);
  float inv_dy = safe_inv(rdy, dummy);
  float inv_dz = safe_inv(rdz, dummy);

  // 1. Active terrain boxes
  int nb = sc.n_boxes;
  for (int k = 0; k < nb; ++k) {
    if (slab_hit_only(
            ox - sc.bx_pos[k][0], oy - sc.bx_pos[k][1], oz - sc.bx_pos[k][2],
            sc.bx_size[k], inv_dx, inv_dy, inv_dz, t_min, t_max)) {
      return false;
    }
  }

  // 2. Active ramps
  int nr = sc.n_ramps;
  for (int k = 0; k < nr; ++k) {
    if (convex5_hit_only(
            sc.rp_n[k], sc.rp_d[k], ox, oy, oz, rdx, rdy, rdz, t_min, t_max)) {
      return false;
    }
  }

  // 3. Active dynamic objects (excluding ig_a and ig_b; player capsule NEVER occludes)
  int no = sc.n_objs;
  for (int k = 0; k < no; ++k) {
    int orig_idx = sc.ob_orig_idx[k];
    if (orig_idx == ig_a || orig_idx == ig_b) continue;
    uint8_t shp = sc.ob_shape[k];
    if (shp == kShapeSphere) {
      if (sphere_hit_only(
              ox - sc.ob_pos[k][0], oy - sc.ob_pos[k][1], oz - sc.ob_pos[k][2],
              rdx, rdy, rdz, kSphereRadius, t_min, t_max)) {
        return false;
      }
    } else if (shp == kShapePyramid) {
      if (convex5_hit_only(
              sc.ob_pn[k], sc.ob_pd[k], ox, oy, oz, rdx, rdy, rdz, t_min, t_max)) {
        return false;
      }
    } else {
      float rx = ox - sc.ob_pos[k][0];
      float ry = oy - sc.ob_pos[k][1];
      float rz = oz - sc.ob_pos[k][2];
      const float* R = sc.ob_rot[k];
      float olx = R[0] * rx + R[3] * ry + R[6] * rz;
      float oly = R[1] * rx + R[4] * ry + R[7] * rz;
      float olz = R[2] * rx + R[5] * ry + R[8] * rz;
      float dlx = R[0] * rdx + R[3] * rdy + R[6] * rdz;
      float dly = R[1] * rdx + R[4] * rdy + R[7] * rdz;
      float dlz = R[2] * rdx + R[5] * rdy + R[8] * rdz;
      float idlx = safe_inv(dlx, dummy);
      float idly = safe_inv(dly, dummy);
      float idlz = safe_inv(dlz, dummy);
      if (slab_hit_only(olx, oly, olz, sc.ob_half[k], idlx, idly, idlz, t_min, t_max)) {
        return false;
      }
    }
  }
  return true;
}

__device__ __forceinline__ void object_sample_point_local(
    uint8_t shp, int s, float& lx, float& ly, float& lz) {
  lx = 0.0f; ly = 0.0f; lz = 0.0f;
  if (s == 0) return;
  if (shp == kShapePyramid) {
    constexpr float kPz = 0.8f * kPyrHalfHeight;
    constexpr float kPxy = 0.70f * kPyrHalfBase;
    if (s == 1) { lz = kPz; }
    else if (s == 2) { lz = -kPz; }
    else if (s == 3) { lx = kPxy;  ly = kPxy;  lz = -kPz; }
    else if (s == 4) { lx = kPxy;  ly = -kPxy; lz = -kPz; }
    else if (s == 5) { lx = -kPxy; ly = kPxy;  lz = -kPz; }
    else             { lx = -kPxy; ly = -kPxy; lz = -kPz; }
  } else {
    float hx = (shp == kShapeWall) ? (0.8f * 0.15f) : (0.8f * 0.30f);
    float hy = (shp == kShapeWall) ? (0.8f * 0.65f) : (0.8f * 0.30f);
    float hz = (shp == kShapeWall) ? (0.8f * 0.75f) : (0.8f * 0.30f);
    if (s == 1)      { lx = hx; }
    else if (s == 2) { lx = -hx; }
    else if (s == 3) { ly = hy; }
    else if (s == 4) { ly = -hy; }
    else if (s == 5) { lz = hz; }
    else             { lz = -hz; }
  }
}

__global__ void xland_compute_see_matrix_kernel(
    const float* __restrict__ box_pos,
    const float* __restrict__ box_size,
    const bool* __restrict__ box_active,
    const float* __restrict__ ramp_pos,
    const float* __restrict__ ramp_yaw,
    const float* __restrict__ ramp_size,
    const bool* __restrict__ ramp_active,
    const float* __restrict__ obj_pos,
    const float* __restrict__ obj_quat,
    const int32_t* __restrict__ obj_shape,
    const bool* __restrict__ obj_active,
    const float* __restrict__ player_pos,
    const float* __restrict__ player_yaw,
    const float* __restrict__ player_pitch,
    bool* __restrict__ see_mat_out,
    int total_batch,
    int n_boxes_in,
    int n_ramps_in,
    int n_objs_in,
    float eye_height_offset,
    float tan_half_x,
    float tan_half_y,
    float max_ray_distance) {
  int env_idx = blockIdx.x;
  if (env_idx >= total_batch) return;

  __shared__ SharedSeeScene sc;
  int tid = threadIdx.x;
  int n_ent = n_objs_in + 1;
  int mat_elems = n_ent * n_ent;

  const float* b_pos = box_pos + (size_t)env_idx * n_boxes_in * 3;
  const float* b_size = box_size + (size_t)env_idx * n_boxes_in * 3;
  const bool* b_act = box_active + (size_t)env_idx * n_boxes_in;

  const float* r_pos = ramp_pos + (size_t)env_idx * n_ramps_in * 3;
  const float* r_yaw = ramp_yaw + (size_t)env_idx * n_ramps_in;
  const float* r_size = ramp_size + (size_t)env_idx * n_ramps_in * 3;
  const bool* r_act = ramp_active + (size_t)env_idx * n_ramps_in;

  const float* o_pos = obj_pos + (size_t)env_idx * n_objs_in * 3;
  const float* o_quat = obj_quat + (size_t)env_idx * n_objs_in * 4;
  const int32_t* o_shp = obj_shape + (size_t)env_idx * n_objs_in;
  const bool* o_act = obj_active + (size_t)env_idx * n_objs_in;

  bool* out_env = see_mat_out + (size_t)env_idx * mat_elems;

  // Initialize output matrix (false everywhere except object diagonal i == j < n_objs_in)
  for (int idx = tid; idx < mat_elems; idx += blockDim.x) {
    int r = idx / n_ent;
    int c = idx - r * n_ent;
    out_env[idx] = (r == c && r < n_objs_in);
  }

  // Phase 1: Thread 0 computes camera basis + deterministic active compaction index lists
  if (tid == 0) {
    float px = player_pos[env_idx * 3 + 0];
    float py = player_pos[env_idx * 3 + 1];
    float pz = player_pos[env_idx * 3 + 2];
    sc.player_pos[0] = px;
    sc.player_pos[1] = py;
    sc.player_pos[2] = pz;
    sc.eye[0] = px;
    sc.eye[1] = py;
    sc.eye[2] = pz + eye_height_offset;

    float yaw = player_yaw[env_idx];
    float pitch = player_pitch[env_idx];
    float cy = cosf(yaw), sy = sinf(yaw);
    float cp = cosf(pitch), sp = sinf(pitch);

    sc.forward[0] = cp * cy;
    sc.forward[1] = cp * sy;
    sc.forward[2] = sp;
    sc.right[0] = sy;
    sc.right[1] = -cy;
    sc.right[2] = 0.0f;
    sc.cam_up[0] = -sp * cy;
    sc.cam_up[1] = -sp * sy;
    sc.cam_up[2] = cp;

    int nb = 0;
    for (int i = 0; i < n_boxes_in; ++i) {
      if (!b_act[i]) continue;
      float bz = b_pos[i * 3 + 2];
      float sx = b_size[i * 3 + 0], sy_ = b_size[i * 3 + 1], sz = b_size[i * 3 + 2];
      if (bz <= kMinValidZ || sx <= 0.0f || sy_ <= 0.0f || sz <= 0.0f) continue;
      sc.box_src[nb++] = i;
    }
    sc.n_boxes = nb;

    int nr = 0;
    for (int i = 0; i < n_ramps_in; ++i) {
      if (!r_act[i]) continue;
      float rz_ = r_pos[i * 3 + 2];
      float sx = r_size[i * 3 + 0], sy_ = r_size[i * 3 + 1], sz = r_size[i * 3 + 2];
      if (rz_ <= kMinValidZ || sx <= 0.0f || sy_ <= 0.0f || sz <= 0.0f) continue;
      sc.ramp_src[nr++] = i;
    }
    sc.n_ramps = nr;

    int no = 0;
    for (int i = 0; i < n_objs_in; ++i) {
      if (!o_act[i]) continue;
      int shp = o_shp[i];
      if (shp < kShapeWall || shp > kShapePyramid) continue;
      float oz = o_pos[i * 3 + 2];
      if (oz <= kMinValidZ) continue;
      sc.obj_src[no++] = i;
    }
    sc.n_objs = no;
  }
  __syncthreads();

  // Phase 2: Cooperative parallel geometry precomputation into SMEM
  // Warps 0-1 (tid 0..63): boxes; Warp 2 (tid 64..95): ramps; Warp 3 (tid 96..127): objects
  if (tid < kMaxBoxes) {
    if (tid < sc.n_boxes) {
      int src = sc.box_src[tid];
      sc.bx_pos[tid][0] = b_pos[src * 3 + 0];
      sc.bx_pos[tid][1] = b_pos[src * 3 + 1];
      sc.bx_pos[tid][2] = b_pos[src * 3 + 2];
      sc.bx_size[tid][0] = b_size[src * 3 + 0];
      sc.bx_size[tid][1] = b_size[src * 3 + 1];
      sc.bx_size[tid][2] = b_size[src * 3 + 2];
    }
  } else if (tid < kMaxBoxes + kMaxRamps) {
    int r = tid - kMaxBoxes;
    if (r < sc.n_ramps) {
      int src = sc.ramp_src[r];
      float px = r_pos[src * 3 + 0], py = r_pos[src * 3 + 1], pz = r_pos[src * 3 + 2];
      float hx = r_size[src * 3 + 0], hy = r_size[src * 3 + 1], hz = r_size[src * 3 + 2];
      float yaw = r_yaw[src];
      float c = cosf(yaw), s = sinf(yaw);

      float len_sq = hx * hx + hz * hz;
      float sx = 0.0f, sz = 1.0f;
      if (len_sq > kEpsNorm) {
        float inv_l = rsqrtf(len_sq);
        sx = -hz * inv_l;
        sz = hx * inv_l;
      }

      float n_loc[5][3] = {
          {0.0f, 0.0f, -1.0f},
          {1.0f, 0.0f, 0.0f},
          {0.0f, 1.0f, 0.0f},
          {0.0f, -1.0f, 0.0f},
          {sx, 0.0f, sz},
      };
      float d_loc[5] = {hz, hx, hy, hy, 0.0f};
#pragma unroll
      for (int p = 0; p < 5; ++p) {
        float nx = c * n_loc[p][0] - s * n_loc[p][1];
        float ny = s * n_loc[p][0] + c * n_loc[p][1];
        float nz = n_loc[p][2];
        float dw = d_loc[p] + nx * px + ny * py + nz * pz;
        sc.rp_n[r][p][0] = nx; sc.rp_n[r][p][1] = ny; sc.rp_n[r][p][2] = nz;
        sc.rp_d[r][p] = dw;
      }
    }
  } else {
    int o = tid - (kMaxBoxes + kMaxRamps);
    if (o < sc.n_objs) {
      int src = sc.obj_src[o];
      int shp = o_shp[src];
      sc.ob_shape[o] = (uint8_t)shp;
      sc.ob_orig_idx[o] = src;

      float px = o_pos[src * 3 + 0], py = o_pos[src * 3 + 1], pz = o_pos[src * 3 + 2];
      sc.ob_pos[o][0] = px; sc.ob_pos[o][1] = py; sc.ob_pos[o][2] = pz;

      float R[9];
      quat_to_mat(o_quat[src * 4 + 0], o_quat[src * 4 + 1],
                  o_quat[src * 4 + 2], o_quat[src * 4 + 3], R);
#pragma unroll
      for (int k = 0; k < 9; ++k) sc.ob_rot[o][k] = R[k];

      if (shp == kShapeCube || shp == kShapeWall) {
        sc.ob_half[o][0] = (shp == kShapeWall) ? 0.15f : 0.30f;
        sc.ob_half[o][1] = (shp == kShapeWall) ? 0.65f : 0.30f;
        sc.ob_half[o][2] = (shp == kShapeWall) ? 0.75f : 0.30f;
      } else if (shp == kShapePyramid) {
        float b = kPyrHalfBase, h = kPyrHalfHeight;
        float inv_l = rsqrtf(4.0f * h * h + b * b);
        float nx_l = 2.0f * h * inv_l;
        float nz_l = b * inv_l;
        float d_side = b * h * inv_l;
        float nl[5][3] = {
            {0.0f, 0.0f, -1.0f},
            {nx_l, 0.0f, nz_l},
            {-nx_l, 0.0f, nz_l},
            {0.0f, nx_l, nz_l},
            {0.0f, -nx_l, nz_l},
        };
        float dl[5] = {h, d_side, d_side, d_side, d_side};
#pragma unroll
        for (int p = 0; p < 5; ++p) {
          float nx = R[0] * nl[p][0] + R[1] * nl[p][1] + R[2] * nl[p][2];
          float ny = R[3] * nl[p][0] + R[4] * nl[p][1] + R[5] * nl[p][2];
          float nz = R[6] * nl[p][0] + R[7] * nl[p][1] + R[8] * nl[p][2];
          float dw = dl[p] + nx * px + ny * py + nz * pz;
          sc.ob_pn[o][p][0] = nx; sc.ob_pn[o][p][1] = ny; sc.ob_pn[o][p][2] = nz;
          sc.ob_pd[o][p] = dw;
        }
      }
    }
  }
  __syncthreads();

  // Phase 3: Parallel evaluation of ONLY active player-to-object and object-to-entity pairs
  int na = sc.n_objs;
  int total_work = na + na * (na + 1);
  for (int w = tid; w < total_work; w += blockDim.x) {
    if (w < na) {
      // Player row: see_mat[n_objs_in, orig_j]
      int orig_j = sc.ob_orig_idx[w];
      uint8_t shp = sc.ob_shape[w];
      float ox = sc.ob_pos[w][0], oy = sc.ob_pos[w][1], oz = sc.ob_pos[w][2];
      const float* R = sc.ob_rot[w];
      bool visible = false;
      for (int s = 0; s < 7; ++s) {
        float lx, ly, lz;
        object_sample_point_local(shp, s, lx, ly, lz);
        float tx = ox + R[0] * lx + R[1] * ly + R[2] * lz;
        float ty = oy + R[3] * lx + R[4] * ly + R[5] * lz;
        float tz = oz + R[6] * lx + R[7] * ly + R[8] * lz;

        float vx = tx - sc.eye[0];
        float vy = ty - sc.eye[1];
        float vz = tz - sc.eye[2];
        float z_cam = vx * sc.forward[0] + vy * sc.forward[1] + vz * sc.forward[2];
        if (z_cam <= 1e-4f) continue;
        float x_cam = vx * sc.right[0] + vy * sc.right[1] + vz * sc.right[2];
        if (fabsf(x_cam) > z_cam * tan_half_x) continue;
        float y_cam = vx * sc.cam_up[0] + vy * sc.cam_up[1] + vz * sc.cam_up[2];
        if (fabsf(y_cam) > z_cam * tan_half_y) continue;
        float dist = sqrtf(vx * vx + vy * vy + vz * vz);
        if (dist > max_ray_distance) continue;

        if (is_segment_clear_smem(
                sc, sc.eye[0], sc.eye[1], sc.eye[2], tx, ty, tz, n_objs_in, orig_j)) {
          visible = true;
          break;
        }
      }
      out_env[n_objs_in * n_ent + orig_j] = visible;
    } else {
      // Object row: see_mat[orig_a, orig_b]
      int pair_idx = w - na;
      int a = pair_idx / (na + 1);
      int b = pair_idx - a * (na + 1);
      if (a == b) continue;  // diagonal already initialized to true
      int orig_a = sc.ob_orig_idx[a];
      int orig_b;
      float tx, ty, tz;
      if (b == na) {
        orig_b = n_objs_in;
        tx = sc.player_pos[0];
        ty = sc.player_pos[1];
        tz = sc.player_pos[2];
      } else {
        orig_b = sc.ob_orig_idx[b];
        tx = sc.ob_pos[b][0];
        ty = sc.ob_pos[b][1];
        tz = sc.ob_pos[b][2];
      }
      bool clear = is_segment_clear_smem(
          sc, sc.ob_pos[a][0], sc.ob_pos[a][1], sc.ob_pos[a][2],
          tx, ty, tz, orig_a, orig_b);
      out_env[orig_a * n_ent + orig_b] = clear;
    }
  }
}

ffi::Error ComputeSeeMatrixFfiImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> box_pos,
    ffi::Buffer<ffi::F32> box_size,
    ffi::Buffer<ffi::PRED> box_active,
    ffi::Buffer<ffi::F32> ramp_pos,
    ffi::Buffer<ffi::F32> ramp_yaw,
    ffi::Buffer<ffi::F32> ramp_size,
    ffi::Buffer<ffi::PRED> ramp_active,
    ffi::Buffer<ffi::F32> obj_pos,
    ffi::Buffer<ffi::F32> obj_quat,
    ffi::Buffer<ffi::S32> obj_shape,
    ffi::Buffer<ffi::PRED> obj_active,
    ffi::Buffer<ffi::F32> player_pos,
    ffi::Buffer<ffi::F32> player_yaw,
    ffi::Buffer<ffi::F32> player_pitch,
    ffi::ResultBuffer<ffi::PRED> see_mat_out,
    int32_t n_boxes,
    int32_t n_ramps,
    int32_t n_objs,
    float eye_height_offset,
    float fov_y_deg,
    int32_t obs_width,
    int32_t obs_height,
    float max_ray_distance) {
  if (n_boxes > kMaxBoxes || n_ramps > kMaxRamps || n_objs > kMaxObjs) {
    return ffi::Error::InvalidArgument(
        "Scene primitive counts exceed CUDA SMEM limits (64 boxes, 32 ramps, 32 objs).");
  }
  if (obs_width <= 0 || obs_height <= 0 || n_objs < 0) {
    return ffi::Error::InvalidArgument("obs_width, obs_height must be positive and n_objs >= 0.");
  }
  int64_t n_ent = (int64_t)n_objs + 1;
  int64_t elems_per_env = n_ent * n_ent;
  int64_t total_elems = see_mat_out->element_count();
  int total_batch = (int)(total_elems / elems_per_env);
  if (total_batch <= 0) {
    return ffi::Error::Success();
  }

  float tan_half_y = tanf(fov_y_deg * (3.14159265358979323846f / 360.0f));
  float tan_half_x = ((float)obs_width / (float)obs_height) * tan_half_y;

  constexpr int kSeeThreads = 128;  // kMaxBoxes(64) + kMaxRamps(32) + kMaxObjs(32)
  dim3 grid((unsigned int)total_batch);
  dim3 block(kSeeThreads);

  xland_compute_see_matrix_kernel<<<grid, block, 0, stream>>>(
      box_pos.typed_data(),
      box_size.typed_data(),
      box_active.typed_data(),
      ramp_pos.typed_data(),
      ramp_yaw.typed_data(),
      ramp_size.typed_data(),
      ramp_active.typed_data(),
      obj_pos.typed_data(),
      obj_quat.typed_data(),
      obj_shape.typed_data(),
      obj_active.typed_data(),
      player_pos.typed_data(),
      player_yaw.typed_data(),
      player_pitch.typed_data(),
      see_mat_out->typed_data(),
      total_batch,
      n_boxes,
      n_ramps,
      n_objs,
      eye_height_offset,
      tan_half_x,
      tan_half_y,
      max_ray_distance);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    xland_render_rgb_cuda,
    RenderRgbFfiImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // box_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // box_size
        .Arg<ffi::Buffer<ffi::F32>>()   // box_color
        .Arg<ffi::Buffer<ffi::PRED>>()  // box_active
        .Arg<ffi::Buffer<ffi::F32>>()   // ramp_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // ramp_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // ramp_size
        .Arg<ffi::Buffer<ffi::F32>>()   // ramp_color
        .Arg<ffi::Buffer<ffi::PRED>>()  // ramp_active
        .Arg<ffi::Buffer<ffi::F32>>()   // obj_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // obj_quat
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_shape
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_color
        .Arg<ffi::Buffer<ffi::PRED>>()  // obj_active
        .Arg<ffi::Buffer<ffi::F32>>()   // player_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // player_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // player_pitch
        .Arg<ffi::Buffer<ffi::S32>>()   // held_obj_idx
        .Arg<ffi::Buffer<ffi::PRED>>()  // shadows_flag
        .Ret<ffi::Buffer<ffi::U8>>()    // rgb_out
        .Attr<int32_t>("height")
        .Attr<int32_t>("width")
        .Attr<int32_t>("n_boxes")
        .Attr<int32_t>("n_ramps")
        .Attr<int32_t>("n_objs")
        .Attr<float>("eye_height_offset")
        .Attr<float>("fov_y_deg")
        .Attr<float>("max_ray_distance")
        .Attr<float>("tile_size")
        .Attr<float>("height_step")
        .Attr<float>("sun_x")
        .Attr<float>("sun_y")
        .Attr<float>("sun_z")
        .Attr<int32_t>("static_shadows"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    xland_compute_see_matrix_cuda,
    ComputeSeeMatrixFfiImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // box_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // box_size
        .Arg<ffi::Buffer<ffi::PRED>>()  // box_active
        .Arg<ffi::Buffer<ffi::F32>>()   // ramp_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // ramp_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // ramp_size
        .Arg<ffi::Buffer<ffi::PRED>>()  // ramp_active
        .Arg<ffi::Buffer<ffi::F32>>()   // obj_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // obj_quat
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_shape
        .Arg<ffi::Buffer<ffi::PRED>>()  // obj_active
        .Arg<ffi::Buffer<ffi::F32>>()   // player_pos
        .Arg<ffi::Buffer<ffi::F32>>()   // player_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // player_pitch
        .Ret<ffi::Buffer<ffi::PRED>>()  // see_mat
        .Attr<int32_t>("n_boxes")
        .Attr<int32_t>("n_ramps")
        .Attr<int32_t>("n_objs")
        .Attr<float>("eye_height_offset")
        .Attr<float>("fov_y_deg")
        .Attr<int32_t>("obs_width")
        .Attr<int32_t>("obs_height")
        .Attr<float>("max_ray_distance"));
