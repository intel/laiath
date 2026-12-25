// Private M1 instruction experiment. Q4_0 is unsigned nibble minus eight.
namespace fast_q4 {
using h2=sycl::vec<half,2>;
template<typename T,int N>
inline sycl::vec<T,N> local_read(sycl::sub_group sg,const T* ptr){
  auto p=sycl::address_space_cast<sycl::access::address_space::local_space,
      sycl::access::decorated::yes>(ptr);
  return sg.load<N>(p);
}
inline h2 decode_pair(uint32_t packed,int shift){
  // 0x6400 is half(1024): insert two 4-bit integers into its mantissas,
  // then subtract half(1032). Both resulting integer halfs are exact.
  const uint32_t bits=((packed>>shift)&0x000f000fu)|0x64006400u;
  return sycl::bit_cast<h2>(bits)-h2(half(1032));
}
template<int LocalSize>
inline void prepare(sycl::nd_item<1> item,const half* input,
                    const float* floats,float* shared,int k){
  const int sub=item.get_local_linear_id()/16,lane=item.get_local_linear_id()%16;
  // uint32 weight loads give each lane eight consecutive K values.
  // Store x0,x4,x1,x5,x2,x6,x3,x7 as four striped half2 planes.
  for(int g=sub;g<k/128;g+=LocalSize/16){
    if(floats){
      sycl::vec<float,8> v;v.load(0,floats+g*128+lane*8);
#pragma unroll
      for(int j=0;j<4;++j){shared[g*128+j*16+lane]=v[j];shared[g*128+64+j*16+lane]=v[j+4];}
    }else{
      sycl::vec<half,8> v;v.load(0,input+g*128+lane*8);
      auto* pairs=reinterpret_cast<uint32_t*>(shared);
#pragma unroll
      for(int j=0;j<4;++j)
        pairs[g*64+j*16+lane]=sycl::bit_cast<uint32_t>(h2(v[j],v[j+4]));
    }
  }
  item.barrier(sycl::access::fence_space::local_space);
}
template<bool HalfAcc>
inline float dot(sycl::sub_group sg,const MonoMatrix& p,int col,
                 const float* shared,bool float_input){
  const int lane=sg.get_local_linear_id(),groups=p.k/128;
  const auto* scale32=reinterpret_cast<const uint32_t*>(p.scale4+col*groups);
  const uint32_t scales=lane<groups/2?scale32[lane]:0u;
  float acc[4]={};
  for(int g=0;g<groups;++g){
    const auto* row=reinterpret_cast<const uint32_t*>(p.weight+int64_t(col)*p.k/2+g*64);
    const uint32_t packed=block_io::load<uint32_t,1>(sg,row)[0];
    const uint32_t pair=sycl::select_from_group(sg,scales,g/2);
    const float scale=float(sycl::bit_cast<half>(uint16_t(pair>>(16*(g&1)))));
    float dot=0;
    if(float_input){
      const auto lo=local_read<float,4>(sg,shared+g*128);
      const auto hi=local_read<float,4>(sg,shared+g*128+64);
      float a=0,b=0;
#pragma unroll
      for(int j=0;j<4;++j){
        const auto q=decode_pair(packed,4*j);
        a=sycl::fma(lo[j],float(q[0]),a);
        b=sycl::fma(hi[j],float(q[1]),b);
      }
      dot=a+b;
    }else{
      const auto xp=local_read<uint32_t,4>(sg,reinterpret_cast<const uint32_t*>(shared)+g*64);
      if constexpr(HalfAcc){
        h2 a(half(0));
#pragma unroll
        for(int j=0;j<4;++j){
          const auto q=decode_pair(packed,4*j),x=sycl::bit_cast<h2>(xp[j]);
          a=sycl::fma(q,x,a);
        }
        dot=float(a[0])+float(a[1]);
      }else{
        float a=0,b=0;
#pragma unroll
        for(int j=0;j<4;++j){
          const auto q=decode_pair(packed,4*j),x=sycl::bit_cast<h2>(xp[j]);
          a=sycl::fma(float(x[0]),float(q[0]),a);
          b=sycl::fma(float(x[1]),float(q[1]),b);
        }
        dot=a+b;
      }
    }
    acc[g&3]=sycl::fma(dot,scale,acc[g&3]);
  }
  const float sum=((acc[0]+acc[1])+acc[2])+acc[3];
  return sycl::reduce_over_group(sg,sum,sycl::plus<float>());
}
template<int LocalSize,bool HalfAcc>
inline void project(sycl::nd_item<1> item,const MonoMatrix& p,const half* input,
                    const float* floats,half* output,float* shared){
  prepare<LocalSize>(item,input,floats,shared,p.k);
  const int bid=item.get_group_linear_id(),sub=item.get_local_linear_id()/16;
  const int per_group=(p.n+Groups-1)/Groups;
  for(int col=bid*per_group+sub;col<sycl::min((bid+1)*per_group,p.n);col+=LocalSize/16){
    const float value=dot<HalfAcc>(item.get_sub_group(),p,col,shared,floats!=nullptr);
    if(item.get_local_linear_id()%16==0)output[col]=rounded(value);
  }
  // The following stage may immediately reuse this SLM.
  item.barrier(sycl::access::fence_space::local_space);
}
}
