"""History-log patch for the fixed-ring build of MC-GPU v1.3 (explicit source / panel poses through MCGPU_GEOM_FILE).

    python -m ct_laboratory.physics.xray.scatter.monte_carlo.mcgpu_patch <mcgpu_source_dir> [--build]

Adds, without changing the transport or the image tally:
  * MCGPU_HIST_FILE / MCGPU_HIST_MAX: every DETECTED SCATTERED photon is written as one record of HREC_W float32
        0 source   1 panel   2 ix   3 iy   4 detected energy [eV]   5 number of scatter events   6 emitted energy [eV]
        7 Rayleigh bit mask of the stored vertices   8-10 hit position [cm]   11 scatter state (1 Compton, 2 Rayleigh, 3 multiple)
        12 + 4 b ... : vertex b = (x, y, z [cm], energy after the interaction [eV]),  b < HREC_MAXV
    file = int32 (magic 0x48524543, HREC_W, HREC_MAXV), uint32 (written, detected), float64 histories, then the records.
    The log is what the score-function gradient of Geva et al. (ECCV 2018) needs: the path of every photon that reached the detector.
  * far-wall z collimator: collimator radius < -1.5 cm means "limit z where the ray meets the FAR wall of the cylinder of radius |r|"
    (a beam that lights exactly the detector rows of a ring); > 0 keeps the near-wall slit; -1 disables.

MC-GPU: A. Badal and A. Badano, "Accelerating Monte Carlo simulations of photon transport in a voxelized geometry using a massively
parallel graphics processing unit", Med. Phys. 36, 4878-4880 (2009); public-domain FDA code, https://github.com/DIDSR/MCGPU.
"""
import sys, subprocess
from pathlib import Path

HREC_MAXV = 8; HREC_W = 12 + 4 * HREC_MAXV; MAGIC = 0x48524543

K_GLOBALS = f"""
// hrec: history log of detected scattered photons
#define HREC_MAXV {HREC_MAXV}
#define HREC_W {HREC_W}
struct hist_rec {{ int s; int nv; int ray; float e0; float v[4*HREC_MAXV]; }};
#ifdef USING_CUDA
__device__ float* g_hrec_buf = 0;
__device__ unsigned int g_hrec_cap = 0;
__device__ unsigned int g_hrec_count = 0;
#endif
#define HREC_VERTEX(is_rayleigh) {{ if (hr.nv < HREC_MAXV) {{ hr.v[4*hr.nv] = position.x; hr.v[4*hr.nv+1] = position.y; hr.v[4*hr.nv+2] = position.z; hr.v[4*hr.nv+3] = energy; if (is_rayleigh) hr.ray |= (1 << hr.nv); }} hr.nv++; }}
"""
K_RECORD = """
#ifdef USING_CUDA
  if (hr != 0 && hr->nv > 0 && g_hrec_buf != 0)
  {
    unsigned int id = atomicAdd(&g_hrec_count, 1u);
    if (id < g_hrec_cap)
    {
      float* r = g_hrec_buf + (size_t)id * HREC_W;
      r[0] = (float)hr->s; r[1] = (float)panel_best; r[2] = (float)ix; r[3] = (float)iy; r[4] = *energy; r[5] = (float)hr->nv; r[6] = hr->e0; r[7] = (float)hr->ray;
      r[8] = position->x + t_best * direction->x; r[9] = position->y + t_best * direction->y; r[10] = position->z + t_best * direction->z; r[11] = (float)(*scatter_state);
      const int nst = (hr->nv < HREC_MAXV ? hr->nv : HREC_MAXV) * 4;
      for (int q = 0; q < nst; q++) r[12+q] = hr->v[q];
    }
  }
#endif
"""
H_ALLOC = """
  // hrec: allocate the history log on the device
  static float* hrec_dev = NULL; static unsigned int hrec_cap = 0;
  {
    const char* hname = getenv("MCGPU_HIST_FILE");
    if (hname != NULL && hname[0] != 0)
    {
      const char* hmax = getenv("MCGPU_HIST_MAX");
      hrec_cap = (hmax != NULL && hmax[0] != 0) ? (unsigned int)strtoul(hmax, NULL, 10) : 4000000u;
      checkCudaErrors(cudaMalloc((void**)&hrec_dev, (size_t)hrec_cap * HREC_W * sizeof(float)));
      checkCudaErrors(cudaMemcpyToSymbol(g_hrec_buf, &hrec_dev, sizeof(float*)));
      checkCudaErrors(cudaMemcpyToSymbol(g_hrec_cap, &hrec_cap, sizeof(unsigned int)));
      printf("       hrec: history log enabled, capacity %u records (%.1f MB)\\n", hrec_cap, hrec_cap * (double)HREC_W * 4.0 / 1048576.0);
    }
  }
"""
H_DUMP = """
    // hrec: write the history log
    if (hrec_dev != NULL)
    {
      unsigned int n_det = 0; checkCudaErrors(cudaMemcpyFromSymbol(&n_det, g_hrec_count, sizeof(unsigned int)));
      unsigned int n_wr = (n_det < hrec_cap) ? n_det : hrec_cap;
      float* hb = (float*) malloc((size_t)(n_wr > 0 ? n_wr : 1) * HREC_W * sizeof(float));
      if (n_wr > 0) checkCudaErrors(cudaMemcpy(hb, hrec_dev, (size_t)n_wr * HREC_W * sizeof(float), cudaMemcpyDeviceToHost));
      FILE* hptr = fopen(getenv("MCGPU_HIST_FILE"), "wb");
      if (hptr != NULL)
      {
        int hd[3] = {0x48524543, HREC_W, HREC_MAXV}; unsigned int hn[2] = {n_wr, n_det}; double nh = (double)total_histories;
        fwrite(hd, sizeof(int), 3, hptr); fwrite(hn, sizeof(unsigned int), 2, hptr); fwrite(&nh, sizeof(double), 1, hptr);
        fwrite(hb, sizeof(float), (size_t)n_wr * HREC_W, hptr); fclose(hptr);
      }
      printf("       hrec: %u scattered photons detected, %u written\\n", n_wr < n_det ? n_det : n_wr, n_wr);
      free(hb);
    }
"""


def sub(text, old, new, count=1):
    assert text.count(old) == count, f"anchor found {text.count(old)} times (expected {count}): {old[:80]!r}"
    return text.replace(old, new)


def patch(src):
    src = Path(src); k = src / "MC-GPU_kernel_v1.3.cu"; m = src / "MC-GPU_v1.3.cu"; h = src / "MC-GPU_v1.3.h"
    t = k.read_text()
    if "HREC_W" in t: print("already patched"); return
    for f in (k, m, h): (f.parent / (f.name + ".prehrec")).write_text(f.read_text())
    # ---- kernel
    t = sub(t, "#define MCGPU_DBG_LOG_MAX 200", "#define MCGPU_DBG_LOG_MAX 200\n" + K_GLOBALS)
    t = sub(t, "  signed char scatter_state;    // Flag for scatter images", "  struct hist_rec hr;\n  signed char scatter_state;    // Flag for scatter images")
    t = sub(t, "    source(&position, &direction, &energy, &seed, &absvox);", "    source(&position, &direction, &energy, &seed, &absvox, &hr.s); hr.nv = 0; hr.ray = 0; hr.e0 = energy;")
    t = sub(t, "inline void source(float3* position, float3* direction, float* energy, int2* seed, int* absvox)", "inline void source(float3* position, float3* direction, float* energy, int2* seed, int* absvox, int* src_out)")
    t = sub(t, "  if (s >= num_sources_CONST) s = num_sources_CONST - 1;", "  if (s >= num_sources_CONST) s = num_sources_CONST - 1;\n  *src_out = s;")
    i = t.index("material_old = -2;"); j = t.index("\n", i); t = t[:j] + "\n          HREC_VERTEX(0)" + t[j:]
    i = t.index("rotate_double(&direction, costh_Rayleigh,"); j = t.index("\n", i); t = t[:j] + "\n          HREC_VERTEX(1)" + t[j:]
    t = sub(t, "signed char* scatter_state, unsigned long long int* image, float t_max)", "signed char* scatter_state, unsigned long long int* image, float t_max, struct hist_rec* hr)")
    t = sub(t, "inline void tally_image(float* energy, float3* position, float3* direction, signed char* scatter_state, unsigned long long int* image)", "inline void tally_image(float* energy, float3* position, float3* direction, signed char* scatter_state, unsigned long long int* image, struct hist_rec* hr)")
    t = sub(t, "(void)tally_image_limited(energy, position, direction, scatter_state, image, 1.0e30f);", "(void)tally_image_limited(energy, position, direction, scatter_state, image, 1.0e30f, hr);")
    t = sub(t, "&scatter_state, image, step - t_back)", "&scatter_state, image, step - t_back, &hr)")
    t = sub(t, "&scatter_state, image, step)", "&scatter_state, image, step, &hr)")
    t = sub(t, "tally_image(&energy, &position, &direction, &scatter_state, image);", "tally_image(&energy, &position, &direction, &scatter_state, image, &hr);")
    t = sub(t, "  const int pixel_offset  = ix + iy * d->num_pixels.x;", "  const int pixel_offset  = ix + iy * d->num_pixels.x;" + K_RECORD)
    # far-wall collimator
    t = sub(t, "  if (source_data_CONST[s].coll_r > 0.0f)", "  if (source_data_CONST[s].coll_r > 0.0f || source_data_CONST[s].coll_r < -1.5f)")
    t = sub(t, "      const float tc = (-b - sqrtf(disc)) / a;", "      const float tc = (source_data_CONST[s].coll_r > 0.0f) ? (-b - sqrtf(disc)) / a : (-b + sqrtf(disc)) / a;")
    k.write_text(t)
    # ---- header prototypes
    t = h.read_text()
    t = sub(t, "inline void source(float3* position, float3* direction, float* energy, int2* seed, int* absvox);", "struct hist_rec;\ninline void source(float3* position, float3* direction, float* energy, int2* seed, int* absvox, int* src_out);")
    t = sub(t, "signed char* scatter_state, unsigned long long int* image);", "signed char* scatter_state, unsigned long long int* image, struct hist_rec* hr);")
    t = sub(t, "signed char* scatter_state, unsigned long long int* image, float t_max);", "signed char* scatter_state, unsigned long long int* image, float t_max, struct hist_rec* hr);")
    h.write_text(t)
    # ---- host
    t = m.read_text()
    i = t.index("  init_CUDA_device(&gpu_id, myID, numprocs,"); j = t.index(";\n", i) + 2; t = t[:j] + H_ALLOC + t[j:]
    i = t.index("checkCudaErrors(cudaMemcpy(image, image_device, image_bytes, cudaMemcpyDeviceToHost) );"); j = t.index("\n", i) + 1; t = t[:j] + H_DUMP + t[j:]
    m.write_text(t); print("patched", src)


def build(src, arch=None):
    """nvcc build for the GPU in this machine, or for a list of compute capabilities (`arch`, e.g. "80,86,89,90,120")"""
    if arch is None: arch = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()[0].replace(".", "")
    gen = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in str(arch).split(",")]
    cmd = ["nvcc", "-O3", "-use_fast_math", "-m64", "-DUSING_CUDA", "-I.", "-I./helper", "MC-GPU_v1.3.cu", "-o", "MC-GPU_v1.3.x", "-lcudart", "-lm", "-lz"] + gen
    print(" ".join(cmd)); subprocess.run(cmd, cwd=src, check=True)


if __name__ == "__main__":
    patch(sys.argv[1])
    if "--build" in sys.argv: build(sys.argv[1], next((a.split("=")[1] for a in sys.argv if a.startswith("--arch=")), None))
