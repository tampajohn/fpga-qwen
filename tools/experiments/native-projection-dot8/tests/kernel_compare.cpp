#include <arm_neon.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using Half=__fp16;
#include "kernels.inc"
static uint32_t rng=0x91ce23a7;
static uint32_t next_bits(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
int main(){
 size_t cases=0;
 for(int n:{8,1024,2048,3072})for(int rows:{0,1,3,4,7,8,9,15,16,17,31,33})for(int workers:{1,6,12,64})for(int pattern=0;pattern<3;++pattern)for(bool grouped:{false,true}){
  std::vector<int>segments=grouped?std::vector<int>{rows,9,15}:std::vector<int>{rows};
  int total=0;for(int r:segments)total+=r;
  std::vector<float>x(n);std::vector<Half>w(size_t(total)*n);
  for(int j=0;j<n;++j){
   x[j]=float(int(next_bits()%2049)-1024)/1024.0f;
   if(pattern==1)x[j]=(j%2)?-0.0f:0.0f;
   if(pattern==2)x[j]=std::bit_cast<float>(uint32_t((j%2?0x80000000u:0u)|(1u+next_bits()%0x7fffffu)));
  }
  for(auto&v:w)v=Half(float(int(next_bits()%2049)-1024)/2048.0f);
  std::vector<float>reference(total+2,12345.0f),candidate=reference;
  auto run=[&](std::vector<float>&out,bool eight){
   for(int worker=0;worker<workers;++worker){
    size_t begin=size_t(total)*worker/workers,end=size_t(total)*(worker+1)/workers,offset=0;
    for(int r:segments){
     size_t limit=offset+r,first=std::max(begin,offset),last=std::min(end,limit),i=first;
     if(eight)for(;i+8<=last;i+=8)dot8_hidden(x.data(),w.data()+i*n,n,out.data()+1+i);
     for(;i+4<=last;i+=4)dot4(x.data(),w.data()+i*n,n,out.data()+1+i);
     for(;i<last;++i)out[1+i]=dot(x.data(),w.data()+i*n,n);
     offset=limit;
    }
   }
  };
  run(reference,false);run(candidate,true);
  for(size_t i=0;i<reference.size();++i)if(std::bit_cast<uint32_t>(reference[i])!=std::bit_cast<uint32_t>(candidate[i]))throw std::runtime_error("dot8 mismatch/sentinel overwrite");
  ++cases;
 }
 std::cout<<"{\"passed\":true,\"cases\":"<<cases<<",\"scope\":\"extracted helpers and emulated slices; not Model routing\"}\n";
}
