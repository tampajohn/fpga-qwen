#include <arm_neon.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using Half=__fp16;
#include "kernels.inc"
static uint32_t rng=0x7da1396bu;
static uint32_t next_bits(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static bool same(const std::vector<float>&a,const std::vector<float>&b){
 if(a.size()!=b.size())return false;
 for(size_t i=0;i<a.size();++i)if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]))return false;
 return true;
}
int main(){
 size_t cases=0;
 for(int n:{8,1024,2048,3072})for(int rows:{0,1,3,4,5,7,8,9,15,16,17,31,33,1024})for(int workers:{1,6,12,64})for(int pattern=0;pattern<4;++pattern){
  // Offset each payload by one element: aligned allocations must not hide
  // unaligned worker starts, overreads, or writes before/after the output.
  const float sentinel=std::bit_cast<float>(0x4e123456u);
  std::vector<float>input(n+2,sentinel),reference(rows+2,sentinel),candidate;
  std::vector<Half>weights(size_t(rows)*n+2,Half(13.0f));
  for(int j=0;j<n;++j){
   float value=float(int(next_bits()%2049)-1024)/1024.0f;
   if(pattern==1)value=(j%2)?-0.0f:0.0f;
   if(pattern==2)value=std::bit_cast<float>(uint32_t((j%2?0x80000000u:0u)|(1u+next_bits()%0x7fffffu)));
   if(pattern==3)value=(j%2)?-1.0f:1.0f;
   input[1+j]=value;
  }
  for(int row=0;row<rows;++row){
   float initial=float(int(next_bits()%4097)-2048)/512.0f;
   if(pattern==1)initial=(row%2)?-0.0f:0.0f;
   if(pattern==2)initial=std::bit_cast<float>(uint32_t((row%2?0x80000000u:0u)|(1u+next_bits()%0x7fffffu)));
   if(pattern==3)initial=(row%2)?-0x1p24f:0x1p24f;
   reference[1+row]=initial;
   for(int j=0;j<n;++j)weights[1+size_t(row)*n+j]=Half(float(int(next_bits()%2049)-1024)/2048.0f);
  }
  candidate=reference;const auto input_before=input;const auto weights_before=weights;
  std::vector<float>residual(rows);std::vector<unsigned>ownership(rows,0);
  for(int worker=0;worker<workers;++worker){
   size_t begin=size_t(rows)*worker/workers,end=size_t(rows)*(worker+1)/workers,i=begin;
   for(;i+4<=end;i+=4)dot4(input.data()+1,weights.data()+1+i*n,n,residual.data()+i);
   for(;i<end;++i)residual[i]=dot(input.data()+1,weights.data()+1+i*n,n);
  }
  // Exactly the baseline's post-barrier separate residual addition.
  for(int i=0;i<rows;++i)reference[1+i]+=residual[i];
  for(int worker=0;worker<workers;++worker){
   size_t begin=size_t(rows)*worker/workers,end=size_t(rows)*(worker+1)/workers,i=begin;
   for(size_t row=begin;row<end;++row)++ownership[row];
   for(;i+4<=end;i+=4)dot4_residual(input.data()+1,weights.data()+1+i*n,n,candidate.data()+1+i);
   for(;i<end;++i)candidate[1+i]=candidate[1+i]+dot(input.data()+1,weights.data()+1+i*n,n);
  }
  if(!same(reference,candidate)||!same(input,input_before))throw std::runtime_error("Residual bits, sentinels, or input changed");
  for(size_t i=0;i<weights.size();++i)if(std::bit_cast<uint16_t>(weights[i])!=std::bit_cast<uint16_t>(weights_before[i]))throw std::runtime_error("Weights changed");
  for(auto count:ownership)if(count!=1)throw std::runtime_error("Worker ownership invalid");
  ++cases;
 }
 std::cout<<"{\"passed\":true,\"cases\":"<<cases<<",\"scope\":\"extracted helpers and emulated static slices; not concurrent Pool or Model routing\"}\n";
}
