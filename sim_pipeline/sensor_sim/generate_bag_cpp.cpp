// Hardware-Grade Livox Mid-360 + ICM-40609-D MEMS IMU + 2048-CPR Dual-Wheel Encoder ROS1 Bag Synthesizer
// Uses OpenMP-accelerated BVH triangle ray-tracing over Blender-exported semantic meshes, featuring:
//   [LiDAR - Livox Mid-360]
//     - Official Livox-SDK/livox_laser_simulation mid360.csv hardware scan angle table (800k rays, 4-ch ribbon)
//     - Exact per-point microsecond intra-frame motion distortion (SLERP/LERP pose per ray)
//     - Official Datasheet angular jitter (0.09 deg/axis, ~0.13 deg 2D <= 0.15 deg spec)
//     - Distance- & reflectivity-dependent range noise (~2.05 cm @ 10 m)
//     - Organic multi-cluster pine foliage with needle-gap pass-through (multi-hop BVH) & volumetric scatter
//     - Physical finite-beam-divergence thin-wire (28 mm ACSR) returns & mixed-edge flying-pixel veil noise
//     - Authentic Livox Mid-360 reflectivity scale (0-100 Lambertian diffuse, 101-210 specular/glint)
//     - Authentic Livox Mid-360 packet tag byte (0x00 clean, 0x04/0x08 spatial veil, 0x28/0x2C severe stray)
//     - True 3D robot chassis + hanging-battery self-occlusion in body frame {I}
//   [IMU - ICM-40609-D Internal 6-Axis MEMS IMU @ 200 Hz]
//     - Authentic 6-axis REP-145 ROS message (orientation_covariance[0] = -1, no GT orientation leak!)
//     - Factory residual scale-factor & cross-axis misalignment matrix
//     - Warm-up thermal exponential bias drift + stochastic bias random walk
//     - Speed-coupled RPM multi-harmonic + AR(1) broadband structural vibration on BOTH accel & gyro
//     - Damped metallic clamp impact ringing at front/rear wheel Stockbridge damper contacts
//     - 16-bit ADC quantization (+-16g accel, +-2000 deg/s gyro) & monotonic sub-ms packet jitter
//   [Wheel Encoders - 2048 CPR Dual-Wheel Quadrature @ 50 Hz]
//     - Exact trapezoidal arc-length integration over 20 ms window (zero Euler bias)
//     - True wheelbase-staggered (x +/- 0.18 m) front & rear damper climbing / slip events
//     - Asymmetric front (+3.7%) & rear (+3.3%) effective tire radius, eccentricity & ACSR strand ripple
//     - Zero-drift integer quadrature tick accumulator (2048 CPR on R=48 mm pulley -> 0.147 mm/tick)
//     - Monotonic CAN bus readout jitter

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <omp.h>

#include <ros/ros.h>
#include <rosbag/bag.h>
#include <sensor_msgs/Imu.h>
#include <nav_msgs/Odometry.h>
#include <livox_ros_driver2/CustomMsg.h>
#include <livox_ros_driver2/CustomPoint.h>
#include <cat_liwo/WheelEnc.h>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg2Rad = kPi / 180.0;

struct Vec3f {
  float x, y, z;
  Vec3f() : x(0), y(0), z(0) {}
  Vec3f(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
  Vec3f operator+(const Vec3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3f operator-(const Vec3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
  float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

inline float dot(const Vec3f& a, const Vec3f& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3f cross(const Vec3f& a, const Vec3f& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline Vec3f vmin(const Vec3f& a, const Vec3f& b) {
  return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

inline Vec3f vmax(const Vec3f& a, const Vec3f& b) {
  return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

struct AABB {
  Vec3f lo{1e30f, 1e30f, 1e30f};
  Vec3f hi{-1e30f, -1e30f, -1e30f};
  void grow(const Vec3f& p) { lo = vmin(lo, p); hi = vmax(hi, p); }
  void grow(const AABB& b) { lo = vmin(lo, b.lo); hi = vmax(hi, b.hi); }
};

struct Tri {
  Vec3f v0, e1, e2, n;
  Vec3f centroid;
  AABB box;
  // Semantic classes:
  //   0 = structure (steel tower, glass insulators, damper, highway, houses)
  //   1 = wire_main (28 mm ACSR traversed conductor)
  //   2 = wire_par  (parallel phase conductors & overhead ground wires)
  //   3 = terrain_solid (ground heightfield + solid tree trunks + boulders)
  //   4 = robot_self (chassis + arms + batteries)
  //   5 = foliage_porous (organic multi-cluster pine boughs + shrubs)
  uint8_t cls;
};

struct BVHNode {
  AABB box;
  int left = -1;
  int right = -1;
  int start = 0;
  int count = 0;
};

struct HitInfo {
  float t = 1e30f;
  uint8_t cls = 255;
  float cos_inc = 1.0f;
};

class BVH {
 public:
  std::vector<Tri> tris;
  std::vector<BVHNode> nodes;

  void build() {
    if (tris.empty()) return;
    nodes.reserve(tris.size() * 2);
    build_rec(0, static_cast<int>(tris.size()));
  }

  bool intersect(const Vec3f& orig, const Vec3f& dir, float t_max, HitInfo& hit) const {
    if (nodes.empty()) return false;
    Vec3f inv_dir(
        std::fabs(dir.x) > 1e-12f ? 1.0f / dir.x : 1e12f,
        std::fabs(dir.y) > 1e-12f ? 1.0f / dir.y : 1e12f,
        std::fabs(dir.z) > 1e-12f ? 1.0f / dir.z : 1e12f);

    hit.t = t_max;
    hit.cls = 255;
    bool found = false;

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
      const BVHNode& node = nodes[stack[--sp]];
      if (!ray_aabb(orig, inv_dir, node.box, hit.t)) continue;

      if (node.count > 0) {
        for (int i = node.start; i < node.start + node.count; ++i) {
          const Tri& tr = tris[i];
          Vec3f h = cross(dir, tr.e2);
          float a = dot(tr.e1, h);
          if (std::fabs(a) < 1e-9f) continue;
          float f = 1.0f / a;
          Vec3f s = orig - tr.v0;
          float u = f * dot(s, h);
          if (u < 0.0f || u > 1.0f) continue;
          Vec3f q = cross(s, tr.e1);
          float v = f * dot(dir, q);
          if (v < 0.0f || u + v > 1.0f) continue;
          float t = f * dot(tr.e2, q);
          if (t > 1e-4f && t < hit.t) {
            hit.t = t;
            hit.cls = tr.cls;
            hit.cos_inc = std::fabs(dot(dir, tr.n));
            found = true;
          }
        }
      } else {
        float tL = ray_aabb_t(orig, inv_dir, nodes[node.left].box, hit.t);
        float tR = ray_aabb_t(orig, inv_dir, nodes[node.right].box, hit.t);
        if (tL < hit.t && tR < hit.t) {
          if (tL < tR) {
            stack[sp++] = node.right;
            stack[sp++] = node.left;
          } else {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
          }
        } else if (tL < hit.t) {
          stack[sp++] = node.left;
        } else if (tR < hit.t) {
          stack[sp++] = node.right;
        }
      }
    }
    return found;
  }

 private:
  static inline bool ray_aabb(const Vec3f& o, const Vec3f& inv, const AABB& b, float tmax) {
    float tx1 = (b.lo.x - o.x) * inv.x, tx2 = (b.hi.x - o.x) * inv.x;
    float tmin = std::min(tx1, tx2), t_hi = std::max(tx1, tx2);
    float ty1 = (b.lo.y - o.y) * inv.y, ty2 = (b.hi.y - o.y) * inv.y;
    tmin = std::max(tmin, std::min(ty1, ty2));
    t_hi = std::min(t_hi, std::max(ty1, ty2));
    float tz1 = (b.lo.z - o.z) * inv.z, tz2 = (b.hi.z - o.z) * inv.z;
    tmin = std::max(tmin, std::min(tz1, tz2));
    t_hi = std::min(t_hi, std::max(tz1, tz2));
    return t_hi >= std::max(0.0f, tmin) && tmin < tmax;
  }

  static inline float ray_aabb_t(const Vec3f& o, const Vec3f& inv, const AABB& b, float tmax) {
    float tx1 = (b.lo.x - o.x) * inv.x, tx2 = (b.hi.x - o.x) * inv.x;
    float tmin = std::min(tx1, tx2), t_hi = std::max(tx1, tx2);
    float ty1 = (b.lo.y - o.y) * inv.y, ty2 = (b.hi.y - o.y) * inv.y;
    tmin = std::max(tmin, std::min(ty1, ty2));
    t_hi = std::min(t_hi, std::max(ty1, ty2));
    float tz1 = (b.lo.z - o.z) * inv.z, tz2 = (b.hi.z - o.z) * inv.z;
    tmin = std::max(tmin, std::min(tz1, tz2));
    t_hi = std::min(t_hi, std::max(tz1, tz2));
    return (t_hi >= std::max(0.0f, tmin) && tmin < tmax) ? std::max(0.0f, tmin) : 1e30f;
  }

  int build_rec(int start, int end) {
    int idx = static_cast<int>(nodes.size());
    nodes.emplace_back();
    AABB box, cbox;
    for (int i = start; i < end; ++i) {
      box.grow(tris[i].box);
      cbox.grow(tris[i].centroid);
    }
    nodes[idx].box = box;
    int count = end - start;
    if (count <= 6) {
      nodes[idx].start = start;
      nodes[idx].count = count;
      return idx;
    }
    Vec3f ext = cbox.hi - cbox.lo;
    int axis = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : (ext.y >= ext.z ? 1 : 2);
    int mid = (start + end) / 2;
    std::nth_element(
        tris.begin() + start, tris.begin() + mid, tris.begin() + end,
        [axis](const Tri& a, const Tri& b) { return a.centroid[axis] < b.centroid[axis]; });
    int left = build_rec(start, mid);
    int right = build_rec(mid, end);
    nodes[idx].left = left;
    nodes[idx].right = right;
    return idx;
  }
};

void load_binary_ply(const std::string& path, uint8_t cls, std::vector<Tri>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open PLY: " + path);
  std::string line;
  size_t n_verts = 0, n_faces = 0;
  while (std::getline(f, line)) {
    if (line.rfind("element vertex ", 0) == 0) n_verts = std::stoul(line.substr(15));
    else if (line.rfind("element face ", 0) == 0) n_faces = std::stoul(line.substr(13));
    else if (line == "end_header" || line == "end_header\r") break;
  }
  std::vector<Vec3f> verts(n_verts);
  f.read(reinterpret_cast<char*>(verts.data()), static_cast<std::streamsize>(n_verts * sizeof(Vec3f)));

  #pragma pack(push, 1)
  struct PlyFace { uint8_t cnt; int32_t i0, i1, i2; };
  #pragma pack(pop)
  std::vector<PlyFace> faces(n_faces);
  f.read(reinterpret_cast<char*>(faces.data()), static_cast<std::streamsize>(n_faces * sizeof(PlyFace)));

  out.reserve(out.size() + n_faces);
  for (const auto& fc : faces) {
    if (fc.i0 < 0 || fc.i1 < 0 || fc.i2 < 0) continue;
    const Vec3f& v0 = verts[fc.i0];
    const Vec3f& v1 = verts[fc.i1];
    const Vec3f& v2 = verts[fc.i2];
    Tri t;
    t.v0 = v0;
    t.e1 = v1 - v0;
    t.e2 = v2 - v0;
    Vec3f n = cross(t.e1, t.e2);
    float nl = std::sqrt(dot(n, n));
    if (nl < 1e-10f) continue;
    t.n = n * (1.0f / nl);
    t.centroid = (v0 + v1 + v2) * (1.0f / 3.0f);
    t.box.grow(v0);
    t.box.grow(v1);
    t.box.grow(v2);
    t.cls = cls;
    out.push_back(t);
  }
}

struct Mid360Ray {
  float az_rad;
  float el_rad;
};

// Fast parser for official Livox-SDK mid360.csv ("Time/s,Azimuth/deg,Zenith/deg")
std::vector<Mid360Ray> load_mid360_csv(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open official mid360.csv: " + path);
  std::vector<Mid360Ray> table;
  table.reserve(800005);
  std::string line;
  std::getline(f, line);  // skip CSV header
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const char* p = line.c_str();
    char* end1 = nullptr;
    (void)std::strtod(p, &end1);  // column 0: index
    if (!end1 || *end1 != ',') continue;
    char* end2 = nullptr;
    double az_deg = std::strtod(end1 + 1, &end2);
    if (!end2 || *end2 != ',') continue;
    double zen_deg = std::strtod(end2 + 1, nullptr);
    double el_deg = 90.0 - zen_deg;
    table.push_back({static_cast<float>(az_deg * kDeg2Rad), static_cast<float>(el_deg * kDeg2Rad)});
  }
  if (table.size() < 20000) {
    throw std::runtime_error("mid360.csv too small: " + std::to_string(table.size()));
  }
  return table;
}

struct GTSample {
  double t, x, s;
  Eigen::Vector3d p_imu;
  Eigen::Quaterniond q_gi;
  Eigen::Vector3d acc_true;
  Eigen::Vector3d omega_true;
  double v_fwd_true;
};

std::vector<GTSample> load_gt_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open GT bin: " + path);
  int64_t N = 0;
  f.read(reinterpret_cast<char*>(&N), sizeof(int64_t));
  std::vector<double> raw(static_cast<size_t>(N) * 17);
  f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(double)));
  std::vector<GTSample> res(static_cast<size_t>(N));
  for (int64_t i = 0; i < N; ++i) {
    const double* r = &raw[static_cast<size_t>(i) * 17];
    GTSample& g = res[static_cast<size_t>(i)];
    g.t = r[0];
    g.x = r[1];
    g.s = r[2];
    g.p_imu = Eigen::Vector3d(r[3], r[4], r[5]);
    g.q_gi = Eigen::Quaterniond(r[9], r[6], r[7], r[8]).normalized();  // w, x, y, z
    g.acc_true = Eigen::Vector3d(r[10], r[11], r[12]);
    g.omega_true = Eigen::Vector3d(r[13], r[14], r[15]);
    g.v_fwd_true = r[16];
  }
  return res;
}

inline void interp_pose(const std::vector<GTSample>& gt, double t, Eigen::Vector3d& p, Eigen::Matrix3d& R) {
  if (t <= gt.front().t) {
    p = gt.front().p_imu;
    R = gt.front().q_gi.toRotationMatrix();
    return;
  }
  if (t >= gt.back().t) {
    p = gt.back().p_imu;
    R = gt.back().q_gi.toRotationMatrix();
    return;
  }
  double dt = gt[1].t - gt[0].t;
  size_t idx = static_cast<size_t>((t - gt[0].t) / dt);
  if (idx >= gt.size() - 1) idx = gt.size() - 2;
  double u = std::clamp((t - gt[idx].t) / (gt[idx + 1].t - gt[idx].t), 0.0, 1.0);
  p = (1.0 - u) * gt[idx].p_imu + u * gt[idx + 1].p_imu;
  R = gt[idx].q_gi.slerp(u, gt[idx + 1].q_gi).toRotationMatrix();
}

// Analytical finite-beam footprint check against the 28 mm main catenary conductor
struct WireSeg {
  Vec3f a, b, ab;
  float len2;
};

bool check_wire_beam_hit(
    const Vec3f& orig, const Vec3f& dir, const std::vector<WireSeg>& segs,
    float max_t, float wire_r, float& out_t, Vec3f& out_pt_world, float& out_edge_ratio) {
  float best_t = max_t;
  bool hit = false;
  Vec3f best_p;
  float best_edge = 0.0f;
  for (const auto& sg : segs) {
    Vec3f w0 = orig - sg.a;
    float b_dot = dot(dir, sg.ab);
    float d_dot = dot(dir, w0);
    float e_dot = dot(sg.ab, w0);
    float denom = sg.len2 - b_dot * b_dot;
    float t_ray, u_seg;
    if (denom < 1e-8f) {
      u_seg = 0.0f;
      t_ray = -d_dot;
    } else {
      u_seg = std::clamp((e_dot - b_dot * d_dot) / denom, 0.0f, 1.0f);
      t_ray = u_seg * b_dot - d_dot;
    }
    if (t_ray < 0.40f || t_ray >= best_t) continue;
    Vec3f p_ray = orig + dir * t_ray;
    Vec3f p_wire = sg.a + sg.ab * u_seg;
    Vec3f diff = p_ray - p_wire;
    float dist2 = dot(diff, diff);
    // Physical Mid-360 beam spot half-width (~0.28 deg divergence) + 14 mm conductor radius
    float r_eff = wire_r + 0.008f + 0.00245f * t_ray;
    if (dist2 <= r_eff * r_eff) {
      best_t = t_ray;
      float d = std::sqrt(dist2);
      Vec3f radial = (d > 1e-5f) ? (diff * (wire_r / d)) : Vec3f(0, 0, wire_r);
      best_p = p_wire + radial;
      best_edge = d / std::max(1e-4f, r_eff);
      hit = true;
    }
  }
  if (hit) {
    out_t = best_t;
    out_pt_world = best_p;
    out_edge_ratio = best_edge;
  }
  return hit;
}

inline double quantize_adc(double val, double lsb) {
  return (lsb > 1e-9) ? (std::round(val / lsb) * lsb) : val;
}

}  // namespace

int main(int argc, char** argv) {
  std::string root;
  if (argc >= 2) {
    root = argv[1];
  } else {
    namespace fs = std::filesystem;
    fs::path exe_p = fs::canonical("/proc/self/exe");
    root = exe_p.parent_path().parent_path().parent_path().string();
  }
  std::unordered_map<std::string, double> P;
  {
    std::ifstream pf(root + "/sim_data/sim_params_for_cpp.txt");
    if (!pf) {
      std::cerr << "Missing sim_params_for_cpp.txt\n";
      return 1;
    }
    std::string k;
    double v;
    while (pf >> k >> v) P[k] = v;
  }

  auto gt = load_gt_bin(root + "/sim_data/gt_traj_for_cpp.bin");
  std::cout << "[Sim] Loaded " << gt.size() << " GT samples (duration " << gt.back().t << " s)\n";

  // 0. Load official Livox-SDK Mid-360 scan angle table
  double t0_csv = omp_get_wtime();
  auto mid360_table = load_mid360_csv(root + "/sim_pipeline/config/mid360.csv");
  std::cout << "[Sim] Loaded official Livox mid360.csv: " << mid360_table.size()
            << " rays in " << (omp_get_wtime() - t0_csv) << " s\n";

  // 1. Load semantic world & robot PLY meshes into BVHs
  BVH world_bvh, robot_bvh;
  load_binary_ply(root + "/sim_assets/mesh_structures.ply",      0, world_bvh.tris);
  load_binary_ply(root + "/sim_assets/mesh_wire_main.ply",       1, world_bvh.tris);
  load_binary_ply(root + "/sim_assets/mesh_wires_parallel.ply",  2, world_bvh.tris);
  load_binary_ply(root + "/sim_assets/mesh_terrain.ply",         3, world_bvh.tris);
  load_binary_ply(root + "/sim_assets/mesh_foliage.ply",         5, world_bvh.tris);
  load_binary_ply(root + "/sim_assets/mesh_robot_body.ply",      4, robot_bvh.tris);

  double t0_build = omp_get_wtime();
  world_bvh.build();
  robot_bvh.build();
  std::cout << "[Sim] Built BVHs: world=" << world_bvh.tris.size()
            << " tris, robot_self=" << robot_bvh.tris.size()
            << " tris in " << (omp_get_wtime() - t0_build) << " s\n";

  // Build dense analytical main-catenary polyline for physical beam-divergence thin-wire returns
  const double cat_a = P["catenary_a"];
  const double cat_x0 = P["catenary_x0"];
  const double cat_y0 = P["catenary_y0"];
  const double cat_z0 = P["catenary_z0"];
  const float wire_r = static_cast<float>(P["wire_radius"]);
  const double sx_min = P["span_x_min"];
  const double sx_max = P["span_x_max"];

  std::vector<WireSeg> all_wire_segs;
  const int n_wseg = 300;
  for (int i = 0; i < n_wseg; ++i) {
    double x0 = sx_min + (sx_max - sx_min) * i / n_wseg;
    double x1 = sx_min + (sx_max - sx_min) * (i + 1) / n_wseg;
    double z0 = cat_z0 + cat_a * (std::cosh((x0 - cat_x0) / cat_a) - 1.0);
    double z1 = cat_z0 + cat_a * (std::cosh((x1 - cat_x0) / cat_a) - 1.0);
    WireSeg sg;
    sg.a = Vec3f(static_cast<float>(x0), static_cast<float>(cat_y0), static_cast<float>(z0));
    sg.b = Vec3f(static_cast<float>(x1), static_cast<float>(cat_y0), static_cast<float>(z1));
    sg.ab = sg.b - sg.a;
    sg.len2 = dot(sg.ab, sg.ab);
    all_wire_segs.push_back(sg);
  }

  // Extrinsic R_IL = Ry(pitch_deg) * Rx(roll_deg) and T_IL
  const Eigen::Vector3d T_IL(P["ext_tx"], P["ext_ty"], P["ext_tz"]);
  const double roll_rad = P["ext_roll_deg"] * kDeg2Rad;
  const double pitch_rad = P["ext_pitch_deg"] * kDeg2Rad;
  const Eigen::Matrix3d R_IL =
      (Eigen::AngleAxisd(pitch_rad, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(roll_rad, Eigen::Vector3d::UnitX())).toRotationMatrix();

  const double lidar_rate = P["lidar_rate_hz"];
  const double scan_dt = 1.0 / lidar_rate;
  const int pts_per_scan = static_cast<int>(P["points_per_scan"]);
  const float min_range = static_cast<float>(P["min_range"]);
  const float max_r_str = static_cast<float>(P["max_range_structure"]);
  const float max_r_fol = static_cast<float>(P["max_range_foliage"]);
  const float max_r_wire = static_cast<float>(P["max_range_wire"]);
  const float noise_base = static_cast<float>(P["range_noise_std"]);
  const float noise_dist_c = static_cast<float>(P["range_noise_dist_coeff"]);
  const float ang_noise_rad = static_cast<float>(P["angle_noise_deg"] * kDeg2Rad);
  const float fol_pass_p = static_cast<float>(P["foliage_pass_through_prob"]);
  const float fol_pen_mean = static_cast<float>(P["foliage_penetration_mean_m"]);
  const float veil_p = static_cast<float>(P["veil_edge_prob"]);
  const float stray_p = static_cast<float>(P["stray_noise_prob"]);
  const uint32_t seed = static_cast<uint32_t>(P["seed"]);

  const int n_scans = static_cast<int>(std::floor((gt.back().t - 0.12) / scan_dt));
  const double base_epoch = 1700000000.0;
  const size_t csv_n = mid360_table.size();

  // 2. Synthesize all Mid-360 scans in parallel across CPU cores!
  struct ScanOut {
    double t_start;
    std::vector<livox_ros_driver2::CustomPoint> pts;
    int cnt_struct = 0;
    int cnt_wire = 0;
    int cnt_foliage = 0;
    int cnt_veil = 0;
    int cnt_occluded = 0;
  };
  std::vector<ScanOut> scans(static_cast<size_t>(n_scans));

  double t0_sim = omp_get_wtime();
  #pragma omp parallel for schedule(dynamic, 4)
  for (int sc = 0; sc < n_scans; ++sc) {
    std::mt19937 rng(seed + 10007u * static_cast<uint32_t>(sc));
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    double t_scan = sc * scan_dt;
    ScanOut out;
    out.t_start = t_scan;
    out.pts.reserve(static_cast<size_t>(pts_per_scan));

    // Pre-filter wire segments within [-22, +26] m of scan-center robot X
    Eigen::Vector3d p_mid;
    Eigen::Matrix3d R_mid;
    interp_pose(gt, t_scan + 0.5 * scan_dt, p_mid, R_mid);
    std::vector<WireSeg> local_segs;
    local_segs.reserve(60);
    for (const auto& sg : all_wire_segs) {
      if (sg.b.x >= p_mid.x() - 22.0 && sg.a.x <= p_mid.x() + 26.0) {
        local_segs.push_back(sg);
      }
    }

    const size_t base_ray_idx = static_cast<size_t>(sc) * static_cast<size_t>(pts_per_scan);

    for (int i = 0; i < pts_per_scan; ++i) {
      double dt_pt = (static_cast<double>(i) / pts_per_scan) * scan_dt;
      double t_abs = t_scan + dt_pt;
      uint8_t line = static_cast<uint8_t>(i & 3);  // exact 4-beam ribbon cadence of mid360.csv!

      // Official hardware Mid-360 ray direction from Livox-SDK mid360.csv
      const Mid360Ray& mr = mid360_table[(base_ray_idx + static_cast<size_t>(i)) % csv_n];
      double az = static_cast<double>(mr.az_rad);
      double el = static_cast<double>(mr.el_rad);
      double cel = std::cos(el);
      Eigen::Vector3d d_L(cel * std::cos(az), cel * std::sin(az), std::sin(el));

      // 1) Self-occlusion check in local IMU frame {I}
      Eigen::Vector3d d_I = R_IL * d_L;
      HitInfo self_hit;
      if (robot_bvh.intersect(
              Vec3f(static_cast<float>(T_IL.x()), static_cast<float>(T_IL.y()), static_cast<float>(T_IL.z())),
              Vec3f(static_cast<float>(d_I.x()), static_cast<float>(d_I.y()), static_cast<float>(d_I.z())),
              1.3f, self_hit)) {
        out.cnt_occluded++;
        continue;
      }

      // 2) Instantaneous world pose (exact intra-frame motion distortion!)
      Eigen::Vector3d p_I;
      Eigen::Matrix3d R_GI;
      interp_pose(gt, t_abs, p_I, R_GI);
      Eigen::Vector3d orig_W = p_I + R_GI * T_IL;
      Eigen::Vector3d dir_W = R_GI * d_I;
      Vec3f oW(static_cast<float>(orig_W.x()), static_cast<float>(orig_W.y()), static_cast<float>(orig_W.z()));
      Vec3f dW(static_cast<float>(dir_W.x()), static_cast<float>(dir_W.y()), static_cast<float>(dir_W.z()));

      // 2b) Multi-hop BVH trace: allow porous pine foliage needle-gap pass-through!
      HitInfo h;
      bool hit_mesh = false;
      float t_accum = 0.0f;
      Vec3f cur_oW = oW;
      for (int hop = 0; hop < 3; ++hop) {
        HitInfo h_hop;
        float rem_t = max_r_str - t_accum;
        if (rem_t <= 0.1f) break;
        if (!world_bvh.intersect(cur_oW, dW, rem_t, h_hop)) break;
        float t_total = t_accum + h_hop.t;
        // If hit porous pine foliage (cls=5), laser may pass through gaps between needles!
        if (h_hop.cls == 5 && hop < 2 && u01(rng) < fol_pass_p) {
          float advance = h_hop.t + 0.35f;
          t_accum += advance;
          cur_oW = cur_oW + dW * advance;
          continue;
        }
        h = h_hop;
        h.t = t_total;
        hit_mesh = true;
        break;
      }

      // 3) Physical beam-divergence hit on 28 mm main conductor (if closer than mesh hit)
      float t_wire = max_r_wire;
      Vec3f p_wire_W;
      float wire_edge_ratio = 0.0f;
      bool hit_beam_wire = check_wire_beam_hit(
          oW, dW, local_segs, std::min(hit_mesh ? h.t : max_r_str, max_r_wire),
          wire_r, t_wire, p_wire_W, wire_edge_ratio);

      float final_t = 0.0f;
      uint8_t final_cls = 255;
      uint8_t refl = 40;
      uint8_t tag = 0x00;  // standard Mid-360 valid single-return tag
      Eigen::Vector3d p_hit_W;
      bool is_veil = false;

      if (hit_beam_wire) {
        // Metallic thin-wire realistic distance-dependent dropout
        float p_det = 0.88f * std::exp(-std::pow(t_wire / 16.5f, 2.3f));
        if (u01(rng) > p_det) continue;

        // Grazing edge of 28 mm conductor can create real Mid-360 mixed-pixel trailing veil!
        if (wire_edge_ratio > 0.68f && u01(rng) < veil_p * 1.4f) {
          float stretch = 0.18f + 1.35f * u01(rng) * u01(rng);
          final_t = t_wire + stretch;
          if (final_t < min_range || final_t > max_r_wire + 2.0f) continue;
          final_cls = 1;
          refl = static_cast<uint8_t>(std::clamp(static_cast<int>(7.0f + 14.0f * u01(rng)), 4, 24));
          // Authentic Livox Mid-360 spatial confidence bits: 0x04 moderate veil, 0x28 severe filtered
          tag = (u01(rng) < 0.60f) ? 0x04 : 0x28;
          p_hit_W = orig_W + dir_W * static_cast<double>(final_t);
          is_veil = true;
        } else {
          float sigma_r = noise_base + noise_dist_c * t_wire + 0.004f;
          float noisy_t = t_wire + sigma_r * n01(rng);
          if (noisy_t < min_range) continue;
          final_t = noisy_t;
          final_cls = 1;
          Eigen::Vector3d pw(p_wire_W.x, p_wire_W.y, p_wire_W.z);
          p_hit_W = pw + dir_W * static_cast<double>(noisy_t - t_wire);
          // Weathered ACSR aluminum wire diffuse reflectivity (25..78) with occasional glint
          float base_r = (58.0f * std::exp(-t_wire / 26.0f) + 18.0f) * (1.0f - 0.35f * wire_edge_ratio);
          if (wire_edge_ratio < 0.25f && u01(rng) < 0.08f) base_r += 45.0f;
          refl = static_cast<uint8_t>(std::clamp(static_cast<int>(base_r + 6.0f * n01(rng)), 10, 125));
          tag = 0x00;
        }
      } else if (hit_mesh) {
        float t = h.t;
        if (t < min_range) continue;

        if (h.cls == 0) {
          // Steel tower, glass insulators, dampers, concrete, road, buildings
          float p_det = (t < 44.0f) ? 0.98f : 0.98f * std::exp(-std::pow((t - 44.0f) / 22.0f, 2.0f));
          if (u01(rng) > p_det) continue;

          // Mixed-edge flying pixel on shallow grazing angle of tower steel struts
          if (h.cos_inc < 0.22f && u01(rng) < veil_p) {
            float stretch = (u01(rng) < 0.75f ? 1.0f : -0.4f) * (0.15f + 1.5f * u01(rng) * u01(rng));
            final_t = t + stretch;
            if (final_t < min_range || final_t > max_r_str) continue;
            final_cls = 0;
            refl = static_cast<uint8_t>(std::clamp(static_cast<int>(8.0f + 18.0f * u01(rng)), 4, 28));
            tag = (u01(rng) < 0.55f) ? 0x04 : 0x28;
            is_veil = true;
          } else {
            // Livox convention: 0..100 Lambertian diffuse, 101..210 specular glint on galvanized steel/glass
            float base_r = 42.0f + 56.0f * h.cos_inc;
            if (h.cos_inc > 0.87f) base_r += 58.0f * ((h.cos_inc - 0.87f) / 0.13f);
            refl = static_cast<uint8_t>(std::clamp(static_cast<int>(base_r + 8.0f * n01(rng)), 18, 205));
            float sigma_r = noise_base + noise_dist_c * t + (refl < 25 ? 0.006f : 0.0f);
            final_t = t + sigma_r * n01(rng);
            final_cls = 0;
            tag = (h.cos_inc < 0.14f) ? 0x01 : 0x00;
          }
        } else if (h.cls == 1 || h.cls == 2) {
          if (t > max_r_wire) continue;
          float p_det = (h.cls == 2) ? (0.36f * std::exp(-std::pow(t / 10.5f, 2.2f)))
                                     : (0.85f * std::exp(-std::pow(t / 15.5f, 2.2f)));
          if (u01(rng) > p_det) continue;
          float sigma_r = noise_base + noise_dist_c * t + 0.005f;
          final_t = t + sigma_r * n01(rng);
          final_cls = h.cls;
          refl = static_cast<uint8_t>(std::clamp(static_cast<int>(48.0f * std::exp(-t / 24.0f) + 14.0f + 5.0f * n01(rng)), 10, 90));
          tag = 0x00;
        } else if (h.cls == 3) {
          // Solid ground terrain, soil, grass, tree trunks, boulders (non-penetrable, diffuse 12..55)
          if (t > max_r_fol + 4.0f) continue;
          float p_det = 0.88f * std::exp(-std::pow(t / 40.0f, 2.6f));
          if (u01(rng) > p_det) continue;
          float base_r = 16.0f + 34.0f * h.cos_inc;
          refl = static_cast<uint8_t>(std::clamp(static_cast<int>(base_r + 6.0f * n01(rng)), 8, 62));
          float sigma_r = noise_base + noise_dist_c * t + 0.008f;
          final_t = t + sigma_r * n01(rng);
          final_cls = 3;
          tag = 0x00;
        } else {
          // Porous organic pine canopy & shrubs (cls == 5):
          // Real Mid-360 penetrates into conifer needles with exponential volumetric scatter!
          if (t > max_r_fol) continue;
          float p_det = 0.76f * std::exp(-std::pow(t / 37.0f, 2.5f));
          if (u01(rng) > p_det) continue;
          float u_exp = std::max(1e-4f, 1.0f - u01(rng));
          float depth_pen = std::min(1.25f, -fol_pen_mean * std::log(u_exp));
          float sigma_r = noise_base + noise_dist_c * t + 0.014f;
          final_t = t + depth_pen + sigma_r * n01(rng);
          final_cls = 3;  // counted under terrain/foliage telemetry
          float base_r = 10.0f + 22.0f * h.cos_inc * std::exp(-depth_pen / 0.8f);
          refl = static_cast<uint8_t>(std::clamp(static_cast<int>(base_r + 5.0f * n01(rng)), 5, 42));
          tag = (depth_pen > 0.75f) ? 0x01 : 0x00;
        }

        if (final_t < min_range) continue;
        p_hit_W = orig_W + dir_W * static_cast<double>(final_t);
        // Volumetric 3D needle scatter jitter for porous pine canopies
        if (h.cls == 5) {
          p_hit_W.x() += 0.045 * n01(rng);
          p_hit_W.y() += 0.045 * n01(rng);
          p_hit_W.z() += 0.045 * n01(rng);
        }
      } else {
        // Rare outdoor atmospheric / cross-talk stray point (filtered by SLAM via tag=0x2C)
        if (u01(rng) < stray_p) {
          float stray_r = 1.2f + 16.0f * u01(rng);
          p_hit_W = orig_W + dir_W * static_cast<double>(stray_r);
          final_cls = 250;
          refl = static_cast<uint8_t>(std::clamp(static_cast<int>(2.0f + 7.0f * u01(rng)), 1, 10));
          tag = 0x2C;
          is_veil = true;
        } else {
          continue;
        }
      }

      // Transform back to instantaneous LiDAR frame {L(t_abs)}
      Eigen::Vector3d p_L = R_IL.transpose() * (R_GI.transpose() * (p_hit_W - p_I) - T_IL);

      // Apply authentic Mid-360 optical prism angular precision jitter (<= 0.15 deg spec)
      double r_L = p_L.norm();
      if (r_L > min_range && ang_noise_rad > 0.0f) {
        double az_m = std::atan2(p_L.y(), p_L.x()) + static_cast<double>(ang_noise_rad * n01(rng));
        double el_m = std::asin(std::clamp(p_L.z() / r_L, -1.0, 1.0)) + static_cast<double>(ang_noise_rad * n01(rng));
        double c_em = std::cos(el_m);
        p_L = Eigen::Vector3d(r_L * c_em * std::cos(az_m), r_L * c_em * std::sin(az_m), r_L * std::sin(el_m));
      }

      livox_ros_driver2::CustomPoint pt;
      pt.offset_time = static_cast<uint32_t>(std::llround(dt_pt * 1e9));
      pt.x = static_cast<float>(p_L.x());
      pt.y = static_cast<float>(p_L.y());
      pt.z = static_cast<float>(p_L.z());
      pt.reflectivity = refl;
      pt.tag = tag;
      pt.line = line;
      out.pts.push_back(pt);

      if (is_veil) out.cnt_veil++;
      if (final_cls == 0) out.cnt_struct++;
      else if (final_cls == 1 || final_cls == 2) out.cnt_wire++;
      else if (final_cls == 3) out.cnt_foliage++;
    }
    scans[static_cast<size_t>(sc)] = std::move(out);
  }
  std::cout << "[Sim] Raytraced " << n_scans << " Mid-360 scans ("
            << (static_cast<int64_t>(n_scans) * pts_per_scan / 1000000.0)
            << "M rays) in " << (omp_get_wtime() - t0_sim) << " s\n";

  // 3. Write ROS1 .bag (/livox/lidar, /livox/imu, /encoder/data, /gt/odom) + telemetry dump
  const std::string bag_path = root + "/sim_data/realistic_span150m_mid360.bag";
  rosbag::Bag bag;
  bag.open(bag_path, rosbag::bagmode::Write);

  std::ofstream f_imu_csv(root + "/sim_data/telemetry_imu.csv");
  f_imu_csv << "t,ax,ay,az,gx,gy,gz\n";
  std::ofstream f_whl_csv(root + "/sim_data/telemetry_wheel.csv");
  f_whl_csv << "t,x,v_true,v_front,v_rear\n";
  std::ofstream f_lid_csv(root + "/sim_data/telemetry_lidar_stats.csv");
  f_lid_csv << "scan_idx,t,x,total_pts,struct_pts,wire_pts,foliage_pts,occluded_rays,veil_pts\n";

  // -------------------------------------------------------------------------
  // 3a) 200 Hz Hardware-Grade 6-Axis ICM-40609-D MEMS IMU (/livox/imu) & GT Odom
  // -------------------------------------------------------------------------
  std::mt19937 rng_imu(seed + 777u);
  const double acc_std = P["acc_noise_std"];
  const double gyr_std = P["gyr_noise_std"];
  std::normal_distribution<double> n_acc(0.0, acc_std);
  std::normal_distribution<double> n_gyr(0.0, gyr_std);
  std::normal_distribution<double> n_01(0.0, 1.0);
  std::uniform_real_distribution<double> u_m11(-1.0, 1.0);

  Eigen::Vector3d b_acc(P["acc_bias_x"], P["acc_bias_y"], P["acc_bias_z"]);
  Eigen::Vector3d b_gyr(P["gyr_bias_x"], P["gyr_bias_y"], P["gyr_bias_z"]);
  const Eigen::Vector3d th_acc(P["thermal_acc_x"], P["thermal_acc_y"], P["thermal_acc_z"]);
  const Eigen::Vector3d th_gyr(P["thermal_gyr_x"], P["thermal_gyr_y"], P["thermal_gyr_z"]);
  const double th_tau = P["thermal_tau_sec"];

  // Factory residual scale-factor + small cross-axis misalignment matrices (ICM-40609-D spec)
  const double eps_ca = P["cross_axis_deg"] * kDeg2Rad;
  Eigen::Matrix3d M_acc;
  M_acc << 1.0 + P["acc_scale_x"],  0.8 * eps_ca,          -0.6 * eps_ca,
          -0.7 * eps_ca,            1.0 + P["acc_scale_y"],  0.9 * eps_ca,
           0.5 * eps_ca,           -0.8 * eps_ca,           1.0 + P["acc_scale_z"];
  Eigen::Matrix3d M_gyr;
  M_gyr << 1.0 + P["gyr_scale_x"], -0.6 * eps_ca,           0.7 * eps_ca,
           0.8 * eps_ca,            1.0 + P["gyr_scale_y"], -0.5 * eps_ca,
          -0.9 * eps_ca,            0.6 * eps_ca,           1.0 + P["gyr_scale_z"];

  const double dt_imu = gt[1].t - gt[0].t;
  const double rw_acc = P["acc_bias_rw"] * std::sqrt(dt_imu);
  const double rw_gyr = P["gyr_bias_rw"] * std::sqrt(dt_imu);
  const double vib_a = P["vib_acc_amp"];
  const double vib_g = P["vib_gyr_amp"];
  const double acc_lsb = P["acc_adc_lsb"];
  const double gyr_lsb = P["gyr_adc_lsb"];
  const double shock_a = P["damper_shock_acc"];
  const double shock_g = P["damper_shock_gyr"];
  const double imu_jit_s = P["imu_stamp_jitter_ms"] * 1e-3;
  const double wb_half = 0.5 * P["wheel_base"];

  // Pre-compute exact wheel contact times with Stockbridge dampers (front & rear hit 0.36 m apart!)
  std::vector<double> damper_contact_times;
  const double damper_xs[2] = {10.5, 139.5};
  for (double dx : damper_xs) {
    for (double x_target : {dx - wb_half, dx + wb_half}) {
      for (size_t k = 1; k < gt.size(); ++k) {
        if (gt[k - 1].x < x_target && gt[k].x >= x_target) {
          damper_contact_times.push_back(gt[k].t);
          break;
        }
      }
    }
  }

  Eigen::Vector3d ar_acc = Eigen::Vector3d::Zero();
  Eigen::Vector3d ar_gyr = Eigen::Vector3d::Zero();
  double vib_phase = 0.0;
  double last_imu_stamp = base_epoch - 0.005;

  for (size_t i = 0; i < gt.size(); ++i) {
    const auto& g = gt[i];
    b_acc += Eigen::Vector3d(n_01(rng_imu), n_01(rng_imu), n_01(rng_imu)) * rw_acc;
    b_gyr += Eigen::Vector3d(n_01(rng_imu), n_01(rng_imu), n_01(rng_imu)) * rw_gyr;

    // Smooth exponential thermal warm-up bias drift
    double th_fac = 1.0 - std::exp(-g.t / th_tau);
    Eigen::Vector3d b_acc_tot = b_acc + th_acc * th_fac;
    Eigen::Vector3d b_gyr_tot = b_gyr + th_gyr * th_fac;

    // Speed-coupled RPM vibration phase + multi-harmonic + AR(1) broadband structural chatter
    double speed = std::fabs(g.v_fwd_true);
    double move_scale = std::min(1.0, speed / 0.45);
    double rpm_freq = 18.0 + 7.5 * speed;  // tracks drive pulley RPM (~28..30 Hz at cruise)
    vib_phase += 2.0 * kPi * rpm_freq * dt_imu;

    ar_acc = 0.55 * ar_acc + 0.45 * Eigen::Vector3d(n_01(rng_imu), n_01(rng_imu), n_01(rng_imu));
    ar_gyr = 0.50 * ar_gyr + 0.50 * Eigen::Vector3d(n_01(rng_imu), n_01(rng_imu), n_01(rng_imu));

    // Tiny idle avionics / ESC cooling fan hum even at standstill + speed-scaled mechanical spectrum
    double idle_hum = 0.012 * std::sin(2.0 * kPi * 62.0 * g.t);
    Eigen::Vector3d vib_acc_v(
        (0.35 * std::sin(vib_phase) + 0.18 * std::sin(2.0 * vib_phase + 0.5)) * vib_a * move_scale
            + 0.25 * vib_a * move_scale * ar_acc.x() + 0.5 * idle_hum,
        (0.45 * std::sin(vib_phase + 1.1) + 0.20 * std::sin(2.0 * vib_phase + 1.7)) * vib_a * move_scale
            + 0.28 * vib_a * move_scale * ar_acc.y() + 0.5 * idle_hum,
        (0.85 * std::sin(vib_phase + 2.3) + 0.35 * std::sin(2.0 * vib_phase + 0.2)) * vib_a * move_scale
            + 0.35 * vib_a * move_scale * ar_acc.z() + idle_hum);

    Eigen::Vector3d vib_gyr_v(
        (0.65 * std::sin(vib_phase + 0.4) + 0.40 * ar_gyr.x()) * vib_g * move_scale,
        (0.80 * std::sin(vib_phase + 1.6) + 0.45 * ar_gyr.y()) * vib_g * move_scale,
        (0.40 * std::sin(vib_phase + 2.5) + 0.30 * ar_gyr.z()) * vib_g * move_scale);

    // Metallic Stockbridge damper clamp contact ringing (damped 42 Hz structural shock)
    Eigen::Vector3d shock_acc_v = Eigen::Vector3d::Zero();
    Eigen::Vector3d shock_gyr_v = Eigen::Vector3d::Zero();
    for (double t_hit : damper_contact_times) {
      double dt_h = g.t - t_hit;
      if (dt_h >= 0.0 && dt_h < 0.35) {
        double env = std::exp(-dt_h / 0.055) * std::sin(2.0 * kPi * 42.0 * dt_h);
        shock_acc_v.x() += -0.45 * shock_a * env;
        shock_acc_v.y() +=  0.22 * shock_a * env;
        shock_acc_v.z() +=  1.00 * shock_a * env;
        shock_gyr_v.x() +=  0.30 * shock_g * env;
        shock_gyr_v.y() +=  1.00 * shock_g * env;
      }
    }

    Eigen::Vector3d acc_raw = M_acc * g.acc_true + b_acc_tot + vib_acc_v + shock_acc_v
                            + Eigen::Vector3d(n_acc(rng_imu), n_acc(rng_imu), n_acc(rng_imu));
    Eigen::Vector3d gyr_raw = M_gyr * g.omega_true + b_gyr_tot + vib_gyr_v + shock_gyr_v
                            + Eigen::Vector3d(n_gyr(rng_imu), n_gyr(rng_imu), n_gyr(rng_imu));

    // 16-bit ADC quantization (ICM-40609-D)
    Eigen::Vector3d acc_meas(
        quantize_adc(acc_raw.x(), acc_lsb),
        quantize_adc(acc_raw.y(), acc_lsb),
        quantize_adc(acc_raw.z(), acc_lsb));
    Eigen::Vector3d gyr_meas(
        quantize_adc(gyr_raw.x(), gyr_lsb),
        quantize_adc(gyr_raw.y(), gyr_lsb),
        quantize_adc(gyr_raw.z(), gyr_lsb));

    double t_imu_meas = std::max(last_imu_stamp + 1e-4, base_epoch + g.t + imu_jit_s * u_m11(rng_imu));
    last_imu_stamp = t_imu_meas;
    ros::Time stamp_imu(t_imu_meas);
    ros::Time stamp_exact(base_epoch + g.t);

    sensor_msgs::Imu imu_msg;
    imu_msg.header.seq = static_cast<uint32_t>(i);
    imu_msg.header.stamp = stamp_imu;
    imu_msg.header.frame_id = "imu_link";
    // Authentic 6-axis Mid-360 IMU: orientation NOT provided (REP-145 convention: cov[0] = -1)
    imu_msg.orientation.x = 0.0;
    imu_msg.orientation.y = 0.0;
    imu_msg.orientation.z = 0.0;
    imu_msg.orientation.w = 1.0;
    imu_msg.orientation_covariance[0] = -1.0;
    imu_msg.angular_velocity.x = gyr_meas.x();
    imu_msg.angular_velocity.y = gyr_meas.y();
    imu_msg.angular_velocity.z = gyr_meas.z();
    imu_msg.angular_velocity_covariance[0] = gyr_std * gyr_std;
    imu_msg.angular_velocity_covariance[4] = gyr_std * gyr_std;
    imu_msg.angular_velocity_covariance[8] = gyr_std * gyr_std;
    imu_msg.linear_acceleration.x = acc_meas.x();
    imu_msg.linear_acceleration.y = acc_meas.y();
    imu_msg.linear_acceleration.z = acc_meas.z();
    imu_msg.linear_acceleration_covariance[0] = acc_std * acc_std;
    imu_msg.linear_acceleration_covariance[4] = acc_std * acc_std;
    imu_msg.linear_acceleration_covariance[8] = acc_std * acc_std;
    bag.write("/livox/imu", stamp_imu, imu_msg);

    if (i % 4 == 0) {
      f_imu_csv << g.t << "," << acc_meas.x() << "," << acc_meas.y() << "," << acc_meas.z()
                << "," << gyr_meas.x() << "," << gyr_meas.y() << "," << gyr_meas.z() << "\n";
      nav_msgs::Odometry odom;
      odom.header.stamp = stamp_exact;
      odom.header.frame_id = "camera_init";
      odom.child_frame_id = "body";
      odom.pose.pose.position.x = g.p_imu.x();
      odom.pose.pose.position.y = g.p_imu.y();
      odom.pose.pose.position.z = g.p_imu.z();
      odom.pose.pose.orientation.x = g.q_gi.x();
      odom.pose.pose.orientation.y = g.q_gi.y();
      odom.pose.pose.orientation.z = g.q_gi.z();
      odom.pose.pose.orientation.w = g.q_gi.w();
      bag.write("/gt/odom", stamp_exact, odom);
    }
  }

  // -------------------------------------------------------------------------
  // 3b) 50 Hz 2048-CPR Dual-Wheel Quadrature Encoders (/encoder/data)
  // -------------------------------------------------------------------------
  std::mt19937 rng_whl(seed + 999u);
  const double w_scale_f = P["wheel_scale_front"];
  const double w_scale_r = P["wheel_scale_rear"];
  const double w_nmin = P["wheel_noise_min"];
  const double w_nrel = P["wheel_noise_rel"];
  const double w_ecc = P["wheel_eccentricity_amp"];
  const double w_str = P["wheel_strand_ripple_amp"];
  const double r_pulley = P["pulley_radius"];
  const double cpr = P["wheel_cpr"];
  const double m_per_tick = (2.0 * kPi * r_pulley) / cpr;
  const double whl_jit_s = P["wheel_stamp_jitter_ms"] * 1e-3;
  const double dt_whl = 0.02;  // 50 Hz (every 4 IMU steps)

  struct SlipEvt { double x_c, hw, sf, sr; };
  const std::vector<SlipEvt> slips = {
      {10.5,  0.42, -0.36, -0.28},  // Tower-A damper: front hits at x_f=10.5, rear hits 0.36 m later!
      {76.0,  1.20, -0.18, -0.15},  // mid-span slick grease patch
      {139.5, 0.42, -0.26, -0.34},  // Tower-B damper: front hits 0.36 m before rear!
  };

  double ticks_f_cont = 0.0;
  double ticks_r_cont = 0.0;
  int64_t ticks_f_int = 0;
  int64_t ticks_r_int = 0;
  double last_whl_stamp = base_epoch;

  for (size_t i = 4; i < gt.size(); i += 4) {
    const auto& g = gt[i];
    // Exact trapezoidal integration of true contact forward speed over the 4 IMU intervals (20 ms)
    double ds_true = (0.5 * gt[i - 4].v_fwd_true + gt[i - 3].v_fwd_true +
                      gt[i - 2].v_fwd_true + gt[i - 1].v_fwd_true + 0.5 * g.v_fwd_true) * dt_imu;
    double v_true = ds_true / dt_whl;

    // Wheelbase-staggered positions along conductor!
    double x_front = g.x + wb_half;
    double x_rear  = g.x - wb_half;
    double sf = 0.0, sr = 0.0;
    for (const auto& sl : slips) {
      double df = (x_front - sl.x_c) / sl.hw;
      double dr = (x_rear  - sl.x_c) / sl.hw;
      sf += sl.sf * std::exp(-df * df);
      sr += sl.sr * std::exp(-dr * dr);
    }

    // Tire once-per-revolution eccentricity + ACSR helical strand ripple (pitch ~ 0.18 m)
    double ecc_f = 1.0 + w_ecc * std::sin(g.s / r_pulley + 0.3) + w_str * std::sin(2.0 * kPi * x_front / 0.18);
    double ecc_r = 1.0 + w_ecc * std::sin(g.s / r_pulley + 2.1) + w_str * std::sin(2.0 * kPi * x_rear  / 0.18);

    double ds_f_meas = 0.0;
    double ds_r_meas = 0.0;
    if (std::fabs(v_true) > 1e-4) {
      double sig_v = std::sqrt(w_nmin * w_nmin + (w_nrel * std::fabs(v_true)) * (w_nrel * std::fabs(v_true)));
      double ds_f_ideal = ds_true * w_scale_f * ecc_f * (1.0 + sf) + sig_v * n_01(rng_whl) * dt_whl;
      double ds_r_ideal = ds_true * w_scale_r * ecc_r * (1.0 + sr) + sig_v * n_01(rng_whl) * dt_whl;
      // Exact zero-drift hardware quadrature tick counter quantization
      ticks_f_cont += ds_f_ideal / m_per_tick;
      ticks_r_cont += ds_r_ideal / m_per_tick;
      int64_t new_f = static_cast<int64_t>(std::llround(ticks_f_cont));
      int64_t new_r = static_cast<int64_t>(std::llround(ticks_r_cont));
      ds_f_meas = static_cast<double>(new_f - ticks_f_int) * m_per_tick;
      ds_r_meas = static_cast<double>(new_r - ticks_r_int) * m_per_tick;
      ticks_f_int = new_f;
      ticks_r_int = new_r;
    }

    double t_whl_meas = std::max(last_whl_stamp + 1e-3, base_epoch + g.t + whl_jit_s * u_m11(rng_whl));
    last_whl_stamp = t_whl_meas;
    ros::Time stamp_whl(t_whl_meas);

    cat_liwo::WheelEnc wmsg;
    wmsg.header.seq = static_cast<uint32_t>(i / 4);
    wmsg.header.stamp = stamp_whl;
    wmsg.header.frame_id = "body";
    wmsg.delta_s_front = ds_f_meas;
    wmsg.delta_s_rear = ds_r_meas;
    bag.write("/encoder/data", stamp_whl, wmsg);

    f_whl_csv << g.t << "," << g.x << "," << v_true << ","
              << (ds_f_meas / dt_whl) << "," << (ds_r_meas / dt_whl) << "\n";
  }

  // -------------------------------------------------------------------------
  // 3c) Write 10 Hz Livox Mid-360 CustomMsg (/livox/lidar) + binary scan dump
  // -------------------------------------------------------------------------
  std::ofstream f_scans_bin(root + "/sim_data/lidar_scans_preview.bin", std::ios::binary);
  int32_t n_scans_i32 = n_scans;
  f_scans_bin.write(reinterpret_cast<const char*>(&n_scans_i32), sizeof(int32_t));

  int64_t total_written_pts = 0;
  int64_t total_veil_pts = 0;
  for (int sc = 0; sc < n_scans; ++sc) {
    const auto& so = scans[static_cast<size_t>(sc)];
    ros::Time stamp(base_epoch + so.t_start);
    livox_ros_driver2::CustomMsg lmsg;
    lmsg.header.seq = static_cast<uint32_t>(sc);
    lmsg.header.stamp = stamp;
    lmsg.header.frame_id = "livox_frame";
    lmsg.timebase = stamp.toNSec();
    lmsg.point_num = static_cast<uint32_t>(so.pts.size());
    lmsg.lidar_id = 1;
    lmsg.points = so.pts;
    bag.write("/livox/lidar", stamp, lmsg);
    total_written_pts += static_cast<int64_t>(so.pts.size());
    total_veil_pts += static_cast<int64_t>(so.cnt_veil);

    Eigen::Vector3d pm;
    Eigen::Matrix3d Rm;
    interp_pose(gt, so.t_start, pm, Rm);
    f_lid_csv << sc << "," << so.t_start << "," << pm.x() << ","
              << so.pts.size() << "," << so.cnt_struct << ","
              << so.cnt_wire << "," << so.cnt_foliage << ","
              << so.cnt_occluded << "," << so.cnt_veil << "\n";

    // Write compact body-frame points (float x,y,z,refl) for fast Demo Video 1 point-cloud rendering
    double ts_d = so.t_start;
    int32_t np = static_cast<int32_t>(so.pts.size());
    f_scans_bin.write(reinterpret_cast<const char*>(&ts_d), sizeof(double));
    f_scans_bin.write(reinterpret_cast<const char*>(&np), sizeof(int32_t));
    std::vector<float> buf(static_cast<size_t>(np) * 4);
    for (int k = 0; k < np; ++k) {
      Eigen::Vector3d pI = R_IL * Eigen::Vector3d(so.pts[k].x, so.pts[k].y, so.pts[k].z) + T_IL;
      buf[4 * k + 0] = static_cast<float>(pI.x());
      buf[4 * k + 1] = static_cast<float>(pI.y());
      buf[4 * k + 2] = static_cast<float>(pI.z());
      buf[4 * k + 3] = static_cast<float>(so.pts[k].reflectivity);
    }
    f_scans_bin.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
  }

  bag.close();
  std::cout << "[Sim] Wrote bag " << bag_path << " (" << n_scans << " scans, "
            << total_written_pts << " total LiDAR points, avg "
            << (total_written_pts / std::max(1, n_scans)) << " pts/scan, veil/stray="
            << total_veil_pts << ")\n";
  return 0;
}
