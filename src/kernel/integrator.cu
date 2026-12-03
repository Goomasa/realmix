#include "integrator.h"

namespace rmx {

__host__ Color cpu_integrate(const HostScene& scene, const Ray& ray,
                             Random* rnd) {
    Ray now_ray = ray, test_ray = Ray(Point3(), Vec3());
    HitRecord record, test_record;
    Color throughput(1.f);
    float prev_pdf_bxdf = 1.f;
    Vec3 orienting_normal, wo;
    bool prev_specular = false;
    Color value = Color();

    for (uint32_t depth = 0;; depth++) {
        record.reset();
        if (!scene.intersect(now_ray, &record)) {
            value = value + scene.background * throughput;
            break;
        }

        const Primitive* prim = &scene.primitives[record.id];
        HitpointInfo info = prim->shape.get_hitpoint_info(record, now_ray);

        if (prim->is_light() && dot(now_ray.dir, info.normal) < 0.f) {
            if (depth == 0) {
                value = prim->emission * throughput;
                break;
            }

            Vec3 to_light = info.hitpoint - now_ray.org;
            float pdf_sample_light = scene.pdf_sample_light_uniform() *
                                     prim->shape.pdf_sample_surface_area() *
                                     to_light.len2() /
                                     fabs(dot(now_ray.dir, -1. * info.normal));
            float mis_weight =
                prev_specular
                    ? 1.
                    : prev_pdf_bxdf / (pdf_sample_light + prev_pdf_bxdf);

            value = value + prim->emission * mis_weight * throughput;
            break;
        } else if (prim->is_light()) {
            break;
        }

        float roullete = roullete_prob(depth);
        if (rnd->gen() > roullete) {
            break;
        }
        throughput = throughput / roullete;

        orienting_normal = dot(now_ray.dir, info.normal) < 0.
                               ? info.normal
                               : -1.f * info.normal;
        wo = -1.f * now_ray.dir;
        bool into = dot(orienting_normal, info.normal) > 0.f;

        const Bxdf* bxdf = &scene.bxdfs[prim->bxdf_idx];

        float pdf_sample_light = 1.f;
        int32_t light_id = scene.sample_light_idx(rnd, &pdf_sample_light);
        if (!bxdf->has_delta() && light_id != INVALID_IDX) {
            const Primitive* light = &scene.primitives[light_id];
            Point3 pos_on_light =
                light->shape.sample_surface(rnd, &pdf_sample_light);
            Vec3 to_light = pos_on_light - info.hitpoint;
            Vec3 to_light_norm = normalize(to_light);

            test_ray = Ray(info.hitpoint, to_light_norm, record.id);
            test_record.reset(to_light.len() + 0.1);

            float pdf_bxdf =
                bxdf->sampling_pdf(wo, to_light_norm, orienting_normal, into);
            scene.intersect(test_ray, &test_record);
            Vec3 light_normal = light->shape.get_normal();

            if (pdf_bxdf > 0.f && test_record.id == light_id &&
                dot(light_normal, to_light_norm) < 0.f) {
                pdf_sample_light *=
                    to_light.len2() / fabs(dot(light_normal, to_light_norm));
                float mis_weight = 1.f / (pdf_sample_light + pdf_bxdf);

                Color tmp_throughput =
                    throughput *
                    bxdf->eval(to_light_norm, wo, orienting_normal, into) *
                    fabs(dot(to_light_norm, orienting_normal));

                value = value + light->emission * mis_weight * tmp_throughput;
            }
        }

        Vec3 wi = bxdf->sample(wo, orienting_normal, into, rnd);
        now_ray = Ray(info.hitpoint, wi, record.id);

        throughput = throughput * bxdf->eval(wi, wo, orienting_normal, into) *
                     fabs(dot(wi, orienting_normal));

        if (throughput.is_lezero()) {
            break;
        }

        prev_pdf_bxdf = bxdf->sampling_pdf(wo, wi, orienting_normal, into);
        throughput = throughput / prev_pdf_bxdf;
        prev_specular = bxdf->has_delta();
    }

    return value;
}

__device__ Color megakernel_integrate(DeviceScene* scene, const Ray& ray,
                                      Random* rnd) {
    Ray now_ray = ray, test_ray = Ray(Point3(), Vec3());
    HitRecord record, test_record;
    Color throughput(1.f);
    float prev_pdf_bxdf = 1.f;
    Vec3 orienting_normal, wo;
    bool prev_specular = false;
    Color value = Color();

    for (uint32_t depth = 0;; depth++) {
        record.reset();
        if (!scene->closest_hit(now_ray, &record)) {
            value = value + scene->background * throughput;
            break;
        }

        const Primitive* prim = &scene->primitives[record.id];
        HitpointInfo info = prim->shape.get_hitpoint_info(record, now_ray);

        if (prim->is_light() && dot(now_ray.dir, info.normal) < 0.f) {
            if (depth == 0) {
                value = prim->emission * throughput;
                break;
            }

            Vec3 to_light = info.hitpoint - now_ray.org;
            float pdf_sample_light = scene->pdf_sample_light_uniform() *
                                     prim->shape.pdf_sample_surface_area() *
                                     to_light.len2() /
                                     fabs(dot(now_ray.dir, -1. * info.normal));
            float mis_weight =
                prev_specular
                    ? 1.
                    : prev_pdf_bxdf / (pdf_sample_light + prev_pdf_bxdf);

            value = value + prim->emission * mis_weight * throughput;
            break;
        } else if (prim->is_light()) {
            break;
        }

        float roullete = roullete_prob(depth);
        if (rnd->gen() > roullete) {
            break;
        }
        throughput = throughput / roullete;

        orienting_normal = dot(now_ray.dir, info.normal) < 0.
                               ? info.normal
                               : -1.f * info.normal;
        wo = -1.f * now_ray.dir;
        bool into = dot(orienting_normal, info.normal) > 0.f;

        const Bxdf* bxdf = &scene->bxdfs[prim->bxdf_idx];

        float pdf_sample_light = 1.f;
        int32_t light_id = scene->sample_light_idx(rnd, &pdf_sample_light);
        if (!bxdf->has_delta() && light_id != INVALID_IDX) {
            const Primitive* light = &scene->primitives[light_id];
            Point3 pos_on_light =
                light->shape.sample_surface(rnd, &pdf_sample_light);
            Vec3 to_light = pos_on_light - info.hitpoint;
            Vec3 to_light_norm = normalize(to_light);

            test_ray = Ray(info.hitpoint, to_light_norm, record.id);
            test_record.reset(to_light.len() + EPS);

            float pdf_bxdf =
                bxdf->sampling_pdf(wo, to_light_norm, orienting_normal, into);
            Vec3 light_normal = light->shape.get_normal();

            if (pdf_bxdf > 0.f &&
                !scene->any_hit(test_ray, &test_record, light_id) &&
                dot(light_normal, to_light_norm) < 0.f) {
                pdf_sample_light *=
                    to_light.len2() / fabs(dot(light_normal, to_light_norm));
                float mis_weight =
                    pdf_sample_light / (pdf_sample_light + pdf_bxdf);

                Color tmp_throughput =
                    throughput *
                    bxdf->eval(to_light_norm, wo, orienting_normal, into) *
                    fabs(dot(to_light_norm, orienting_normal));

                value = value + light->emission * (mis_weight * tmp_throughput /
                                                   pdf_sample_light);
            }
        }

        Vec3 wi = bxdf->sample(wo, orienting_normal, into, rnd);
        now_ray = Ray(info.hitpoint, wi, record.id);

        throughput = throughput * bxdf->eval(wi, wo, orienting_normal, into) *
                     fabs(dot(wi, orienting_normal));

        if (throughput.is_lezero()) {
            break;
        }

        prev_pdf_bxdf = bxdf->sampling_pdf(wo, wi, orienting_normal, into);
        throughput = throughput / prev_pdf_bxdf;
        prev_specular = bxdf->has_delta();
    }

    return value;
}

__device__ Color bvh_test_integrate(DeviceScene* scene, const Ray& ray,
                                    Random* rnd) {
    Ray now_ray = ray;
    HitRecord record;
    Color throughput(1.f);
    Vec3 orienting_normal;

    for (uint32_t depth = 0; depth < 5; depth++) {
        record.reset();
        if (!scene->closest_hit(now_ray, &record)) {
            return scene->background * throughput;
        }

        const Primitive* prim = &scene->primitives[record.id];
        HitpointInfo info = prim->shape.get_hitpoint_info(record, now_ray);

        if (prim->is_light()) {
            if (dot(now_ray.dir, info.normal) < 0.f) {
                return prim->emission * throughput;
            }

            return Color();
        }

        orienting_normal = dot(now_ray.dir, info.normal) < 0.
                               ? info.normal
                               : -1.f * info.normal;

        Vec3 wi = sample_cos_hemisphere(orienting_normal, rnd);
        now_ray = Ray(info.hitpoint, wi, record.id);

        throughput = throughput * 0.7;
    }

    return Color();
}
}  // namespace rmx