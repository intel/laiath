// I1 QKV: one current K1024 bank, then compute; original NK/group128.
#pragma once
template<int Count>
[[clang::always_inline]] inline void q4_joint_step(
    sycl::sub_group sg,const MonoMatrix& p,int row,const half* input,
    int first,float (&acc)[8]) {
  constexpr int Elements=2*Count;
  // The 512B weight bank is issued before its corresponding activation bank.
  // No next-iteration bank, extra barrier, or activation rearrangement.
  auto w=block_io::load<uint16_t,Elements>(sg,
      reinterpret_cast<const uint16_t*>(p.weight+int64_t(row)*1280+first*64));
  auto x=block_io::load<uint64_t,Elements>(sg,
      reinterpret_cast<const uint64_t*>(input+first*128));
#pragma unroll
  for(int i=0;i<Elements;++i) {
    const float scale=float(p.scale4[row*20+first+i/2]);
#pragma unroll
    for(int j=0;j<4;++j) {
      const float value=float(sycl::bit_cast<half>(uint16_t(x[i]>>(16*j))));
      const float weight=(int((w[i]>>(4*j))&15)-8)*scale;
      acc[(i*4+j)%8]=sycl::fma(value,weight,acc[(i*4+j)%8]);
    }
  }
}
template<int LocalSize>
[[clang::always_inline]] inline void q4_joint_stage(
    sycl::nd_item<1> item,const MonoMatrix& p,const half* input,half* output) {
  const auto sg=item.get_sub_group();
  const int group=item.get_group_linear_id(),sub=item.get_local_linear_id()/16;
  const int lane=item.get_local_linear_id()%16,per_group=(p.n+Groups-1)/Groups;
  // Same WG span and SG row sequence as dense_stage: no load balancing.
  for(int row=group*per_group+sub;row<sycl::min((group+1)*per_group,p.n);row+=LocalSize/16) {
    float acc[8]={};
    for(int first=0;first<16;first+=8)
      q4_joint_step<8>(sg,p,row,input,first,acc);
    q4_joint_step<4>(sg,p,row,input,16,acc);
    float value=0;
#pragma unroll
    for(int i=0;i<8;++i)value+=acc[i];
    value=sycl::reduce_over_group(sg,value,sycl::plus<float>());
    if(lane==0)output[row]=rounded(value);
  }
}
