`moe_routing_bench.cpp`: the plain-SYCL sub-group routing kernel (`sg_route`) plus a harness that times it against the
ESIMD kernel of `../../moe-kernels/moe-routing/assets/moe_sigmoid_topk.h` and checks both against a CPU reference.
`utils.h` is the small shim that header needs outside its extension build. Written for this repository (same license).
Build: `icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device <dev>" -I. -I../../moe-kernels/moe-routing/assets moe_routing_bench.cpp`.
