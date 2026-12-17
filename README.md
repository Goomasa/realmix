# Realmix

A GPU path tracer written in C++ and CUDA.

## Features

- Wavefront pathtracing with MIS
- BSDFs:
    + Ideal diffuse and specular
    + Microfacet BRDF/BTDF (GGX)
    + Mixture BRDF (UE4-like)
- BVH:
    + Compressed wide BVH
    + Linear BVH
    + H-PLOC (implementation based on [NexusBVH](https://github.com/pattimont/NexusBVH))
    + Fused collapsing for wide BVH construction

## Dependencies
- CUDA 13.2
- [tinyobjloader](https://github.com/tinyobjloader/tinyobjloader.git)
- [tinygltf](https://github.com/syoyo/tinygltf)
- [stb](https://github.com/nothings/stb/tree/master)

## Build
**Linux**
```sh
git clone https://github.com/Goomasa/realmix.git

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build 
```

## Gallery

<img src="images/fromage.jpg" width=80% height=80%/>
    
> Model: [Cannelle & Fromage](https://github.com/LuxCoreRender/LuxCoreTestScenes) by Charles Nandeya Ehouman (Sharlybg)

> GLB version used: obtained from [StokastX/Nexus](https://github.com/StokastX/Nexus)

## References

- Laine, Samuli, Tero Karras, and Timo Aila. "Megakernels considered harmful: Wavefront path tracing on GPUs." Proceedings of the 5th High-Performance Graphics Conference. 2013.
- Ylitie, Henri, Tero Karras, and Samuli Laine. "Efficient incoherent ray traversal on GPUs through compressed wide BVHs." Proceedings of High Performance Graphics. 2017. 1-13.
- Apetrei, Ciprian. "Fast and simple agglomerative LBVH construction." (2014).
- Benthin, Carsten, et al. "H-ploc: Hierarchical parallel locally-ordered clustering for bounding volume hierarchy construction." Proceedings of the ACM on Computer Graphics and Interactive Techniques 7.3 (2024): 1-14.
- Barbier, Wilhem, and Mathias Paulin. "Fused Collapsing for Wide BVH Construction." Computer Graphics Forum. 2025.
- https://github.com/pattimont/NexusBVH
- Matt Pharr, Wenzel Jakob, and Greg Humphreys. Physically Based Rendering: From Theory To Implementation. 
https://pbr-book.org/4ed/contents
