#include "integrator.h"
#include "wavefront.h"

namespace rmx {

__device__ __forceinline__ void accumulate(Color* buffer, const uint32_t idx,
                                           const Color& value) {
    if (is_valid_color(value)) {
        buffer[idx] = buffer[idx] + value;
    }
}

__global__ void generate_kernel(WavefrontState wf_state, const uint32_t spx_u,
                                const uint32_t spx_v) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t resolution_w = wf_state.camera.resolution_w;
    uint32_t resolution_h = wf_state.camera.resolution_h;
    if (tid >= resolution_w * resolution_h) {
        return;
    }

    uint32_t px_v = resolution_h - tid / resolution_w - 1;
    uint32_t px_u =
        resolution_w - (tid - (tid / resolution_w) * resolution_w) - 1;

    Point3 pixel_pos = wf_state.camera.get_pixel_pos(
        px_u, px_v, spx_u, spx_v, wf_state.config.supersamples,
        &wf_state.rnd_states.rnds[tid]);

    Ray ray = wf_state.camera.get_first_ray(pixel_pos);
    Color throughput =
        wf_state.camera.get_coefficient(pixel_pos) * wf_state.config.total_inv;

    wf_state.path_states.set(ray, throughput, tid);
    wf_state.intersection_queue.state_ids[tid] = tid;
    if (tid == 0) {
        wf_state.intersection_queue.reset(resolution_w * resolution_h);
        wf_state.material_queue.reset(0);
        wf_state.emissive_queue.reset();
        wf_state.shadowray_queue.reset_counter();
    }
}

__global__ void intersection_kernel(WavefrontState wf_state, Color* buffer) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= *wf_state.intersection_queue.valid_count) {
        return;
    }

    uint32_t state_idx = wf_state.intersection_queue.state_ids[tid];
    HitRecord record = HitRecord();

    if (!wf_state.scene.closest_hit(wf_state.path_states.rays[state_idx],
                                    &record)) {
        Color throughput = wf_state.path_states[state_idx].throughput;
        accumulate(buffer, state_idx, throughput * wf_state.scene.background);
        return;
    }

    wf_state.path_states.set(record.distance, record.id, state_idx);
    Primitive* prim = &wf_state.scene.primitives[record.id];

    if (prim->is_light()) {
        wf_state.emissive_queue.enqueue(state_idx);
    } else {
        const Bxdf* bxdf = &wf_state.scene.bxdfs[prim->bxdf_idx];
        wf_state.material_queue.enqueue(bxdf, state_idx);
    }
}

__global__ void emissive_kernel(WavefrontState wf_state, Color* buffer,
                                const uint32_t depth) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid == 0) {
        wf_state.intersection_queue.reset();
        wf_state.shadowray_queue.reset_counter();
    }

    if (tid >= *wf_state.emissive_queue.valid_count) {
        return;
    }

    uint32_t state_idx = wf_state.emissive_queue.state_ids[tid];
    PathState state = wf_state.path_states[state_idx];
    Primitive* prim = &wf_state.scene.primitives[state.prim_idx];
    Point3 light_pos = state.now_ray.org + state.now_ray.dir * state.distance;
    Vec3 light_normal = prim->shape.get_normal(light_pos);

    if (dot(state.now_ray.dir, light_normal) < 0.f) {
        if (depth == 0) {
            accumulate(buffer, state_idx, prim->emission * state.throughput);
            return;
        }

        float pdf_sample_light = wf_state.scene.pdf_sample_light_uniform() *
                                 prim->shape.pdf_sample_surface_area() *
                                 state.distance * state.distance /
                                 fabs(dot(light_normal, state.now_ray.dir));

        float mis_weight = state.prev_pdf_bxdf < 0.f
                               ? 1.f
                               : state.prev_pdf_bxdf /
                                     (state.prev_pdf_bxdf + pdf_sample_light);

        accumulate(buffer, state_idx,
                   prim->emission * state.throughput * mis_weight);
    }
}

template <typename T>
__global__ void material_kernel(WavefrontState wf_state, const uint32_t depth) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;

    if (tid >= wf_state.material_queue.get_valid_count<T>()) {
        return;
    }

    uint32_t state_idx = wf_state.material_queue.get_state_idx<T>(tid);
    PathState state = wf_state.path_states[state_idx];
    Random rnd = wf_state.rnd_states.rnds[state_idx];

    Primitive* prim = &wf_state.scene.primitives[state.prim_idx];
    HitpointInfo info =
        prim->shape.get_hitpoint_info(state.distance, state.now_ray);

    float roullete = roullete_prob(depth);
    if (rnd.gen() > roullete) {
        return;
    }

    Vec3 orienting_normal = dot(info.normal, state.now_ray.dir) < 0.f
                                ? info.normal
                                : -1.f * info.normal;
    Vec3 orienting_geom_normal =
        dot(state.now_ray.dir, info.geometry_normal) < 0.f
            ? info.geometry_normal
            : -1.f * info.geometry_normal;

    Vec3 wo = -1.f * state.now_ray.dir;
    bool into = dot(orienting_normal, info.normal) > 0.f;

    Bxdf* bxdf = &wf_state.scene.bxdfs[prim->bxdf_idx];
    Vec3 wi = bxdf->sample<T>(wo, orienting_normal, into, &rnd);

    float prev_pdf_bxdf = bxdf->sampling_pdf<T>(wo, wi, orienting_normal, into);
    Color new_throughput =
        state.throughput *
        bxdf->eval<T>(wi, wo, orienting_normal, orienting_geom_normal,
                      info.texcoord, into) *
        fabs(dot(orienting_normal, wi));
    new_throughput = new_throughput / (roullete * prev_pdf_bxdf);

    bool has_delta = bxdf->has_delta();
    if (has_delta) {
        prev_pdf_bxdf = -1.f;
    }

    if (!new_throughput.is_lezero() && wi != INVALID_VEC) {
        wf_state.path_states.set(Ray(info.hitpoint, wi, state.prim_idx),
                                 new_throughput, prev_pdf_bxdf, state_idx);
        wf_state.intersection_queue.enqueue(state_idx);
    }

    if (!has_delta && wf_state.scene.light_num > 0) {
        float pdf_sample_light = 1.f;
        uint32_t light_idx =
            wf_state.scene.sample_light_idx(&rnd, &pdf_sample_light);
        Primitive* light = &wf_state.scene.primitives[light_idx];

        Point3 light_pos = light->shape.sample_surface(&rnd, &pdf_sample_light);
        Vec3 light_normal = light->shape.get_normal(light_pos);

        Vec3 to_light = light_pos - info.hitpoint;
        Vec3 to_light_norm = normalize(to_light);
        pdf_sample_light *=
            to_light.len2() / fabs(dot(to_light_norm, light_normal));

        float pdf_bxdf_to_light =
            bxdf->sampling_pdf<T>(wo, to_light_norm, orienting_normal, into);

        if (pdf_bxdf_to_light > 0.f && dot(to_light_norm, light_normal) < 0.f) {
            float mis_weight = 1.f / (pdf_bxdf_to_light + pdf_sample_light);
            Color value =
                light->emission * state.throughput *
                bxdf->eval<T>(to_light_norm, wo, orienting_normal,
                              orienting_geom_normal, info.texcoord, into) *
                fabs(dot(orienting_normal, to_light_norm)) * mis_weight /
                roullete;

            wf_state.shadowray_queue.set(
                Ray(info.hitpoint, to_light_norm, state.prim_idx), value,
                to_light.len(), light_idx, state_idx);
        }
    }

    wf_state.rnd_states.rnds[state_idx] = rnd;
}

template __global__ void material_kernel<Lambertian>(WavefrontState wf_state,
                                                     const uint32_t depth);
template __global__ void material_kernel<Mirror>(WavefrontState wf_state,
                                                 const uint32_t depth);
template __global__ void material_kernel<Glass>(WavefrontState wf_state,
                                                const uint32_t depth);
template __global__ void material_kernel<MicroBrdf>(WavefrontState wf_state,
                                                    const uint32_t depth);
template __global__ void material_kernel<MicroBtdf>(WavefrontState wf_state,
                                                    const uint32_t depth);
template __global__ void material_kernel<MixtureBrdf>(WavefrontState wf_state,
                                                      const uint32_t depth);

__global__ void shadowray_kernel(WavefrontState wf_state, Color* buffer) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid == 0) {
        wf_state.material_queue.reset(0);
        wf_state.emissive_queue.reset();
    }

    if (tid >= *wf_state.shadowray_queue.counter) {
        return;
    }

    NeeState state = wf_state.shadowray_queue[tid];

    /*
    HitRecord test_record(state.to_light_len + 0.1f);
    wf_state.scene.closest_hit(state.shadow_ray, &test_record);

    if (test_record.id == state.light_idx) {
        accumulate(buffer, state.pixel_idx, state.value);
    }
    */

    HitRecord test_record(state.to_light_len + EPS);
    if (!wf_state.scene.any_hit(state.shadow_ray, &test_record,
                                state.light_idx)) {
        accumulate(buffer, state.pixel_idx, state.value);
    }
}
}  // namespace rmx
