// Original NK/group128, M1 routed UP only. No loader repacking or extra barrier.
#pragma once
namespace vllm::qwen38::moe_sycl::block::stages {
template<int I,int Packet,typename Reader,typename Writer>
[[clang::always_inline]] inline void up_inflight_m1(
 sycl::nd_item<1>item,Inputs p,int task,Reader read,Writer write){
 static_assert(I==160&&(Packet==128||Packet==256));
 constexpr int N=Packet/64,Parts=256/Packet;
 const int lane=item.get_local_linear_id()%16,route=task/I,col=task%I;
 const auto sg=item.get_sub_group();
 const int expert=read.id(route);
 const std::size_t row=std::size_t(expert)*(2*I)+col;
 const auto*gw=p.w13+row*1280;const auto*uw=gw+I*1280;
 const auto*gs=p.s13+row*20;const auto*us=gs+I*20;
 float ga[8]={},ua[8]={};
 for(int kb=0;kb<2560;kb+=512){
  // Coissue the complete current bank before any activation/weight consume.
  sycl::vec<uint32_t,N>g[Parts],u[Parts];
#pragma unroll
  for(int part=0;part<Parts;++part){
   g[part]=block_io::load<uint32_t,N>(sg,reinterpret_cast<const uint32_t*>(gw+kb/2+part*Packet));
   u[part]=block_io::load<uint32_t,N>(sg,reinterpret_cast<const uint32_t*>(uw+kb/2+part*Packet));
  }
  sycl::vec<uint32_t,4>x[4];
#pragma unroll
  for(int i=0;i<4;++i)x[i].load(0,reinterpret_cast<const uint32_t*>(p.x+kb+128*i+8*lane));
#pragma unroll
  for(int i=0;i<4;++i){
   const uint32_t gv=g[i/N][i%N],uv=u[i/N][i%N];
   const float ds=float(gs[kb/128+i]),du=float(us[kb/128+i]);
#pragma unroll
   for(int n=0;n<8;++n){
    const float xv=float(sycl::bit_cast<sycl::half>(uint16_t(x[i][n/2]>>(16*(n%2)))));
    const float gq=FloatMagicInput::decode((gv>>(4*n))&15u);
    const float uq=FloatMagicInput::decode((uv>>(4*n))&15u);
    ga[n]=sycl::fma(xv,gq*ds,ga[n]);
    ua[n]=sycl::fma(xv,uq*du,ua[n]);
   }
  }
 }
 float a=0,b=0;
#pragma unroll
 for(int n=0;n<8;++n){a+=ga[n];b+=ua[n];}
 a=sycl::reduce_over_group(sg,a,sycl::plus<float>());
 b=sycl::reduce_over_group(sg,b,sycl::plus<float>());
 if(lane==0)write.routed(task,sycl::half((a/(1.f+sycl::exp(-a)))*b));
}
}
