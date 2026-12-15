#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <algorithm>
#include <iostream>
class Pool {
    struct alignas(128) Completion { std::atomic<uint64_t> generation{0}; };
    int n_; std::vector<std::thread> threads_; std::mutex mutex_;
    std::condition_variable start_; std::atomic<bool> stop_{false};
    alignas(128) std::atomic<uint64_t> generation_{0};
    std::array<Completion,64> completed_{};
    int parked_=0; size_t count_=0;
    void* job_context_=nullptr;
    void (*job_)(void*,size_t,size_t,int)=nullptr; std::exception_ptr error_;
    void work(int i) {
        uint64_t seen=0;
        for(;;) {
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::microseconds(50);
            unsigned spins=0;
            while(generation_.load(std::memory_order_acquire)==seen && !stop_.load(std::memory_order_relaxed)) {
                // ARM's scheduling hint does not enter the kernel.
                __asm__ volatile("yield" ::: "memory");
                if((++spins&63)==0 && std::chrono::steady_clock::now()>=deadline)break;
            }
            if(stop_.load(std::memory_order_acquire))return;
            if(generation_.load(std::memory_order_acquire)==seen) {
                std::unique_lock lock(mutex_);++parked_;
                start_.wait(lock,[&]{return stop_.load(std::memory_order_relaxed) || generation_.load(std::memory_order_acquire)!=seen;});
                --parked_;
                if(stop_.load(std::memory_order_relaxed))return;
            }
            const uint64_t next=generation_.load(std::memory_order_acquire);
            const size_t count=count_;
            try {job_(job_context_,count*i/n_,count*(i+1)/n_,i);}
            catch(...) {std::lock_guard lock(mutex_);if(!error_)error_=std::current_exception();}
            seen=next;completed_[i].generation.store(seen,std::memory_order_release);
        }
    }
public:
    explicit Pool(int n):n_(n) {
        try {for(int i=1;i<n_;++i)threads_.emplace_back([this,i]{work(i);});}
        catch(...) {shutdown();throw;}
    }
    ~Pool(){shutdown();}
    int worker_count()const{return n_;}
    void shutdown() {
        {std::lock_guard lock(mutex_);stop_.store(true,std::memory_order_release);}
        start_.notify_all();for(auto& t:threads_)if(t.joinable())t.join();
    }
    template<class Fn> void run(size_t count,Fn fn) {
        uint64_t next;bool wake;
        {
            std::lock_guard lock(mutex_);
            // fn stays on this caller's stack until every completion is acquired.
            // A non-owning thunk avoids per-kernel std::function allocations.
            job_context_=&fn;job_=[](void* context,size_t begin,size_t end,int worker){(*static_cast<Fn*>(context))(begin,end,worker);};
            count_=count;error_=nullptr;
            next=generation_.load(std::memory_order_relaxed)+1;
            generation_.store(next,std::memory_order_release);wake=parked_!=0;
        }
        if(wake)start_.notify_all();
        try {job_(job_context_,0,count/n_,0);}
        catch(...) {std::lock_guard lock(mutex_);if(!error_)error_=std::current_exception();}
        for(int i=1;i<n_;++i) {
            unsigned spins=0;
            while(completed_[i].generation.load(std::memory_order_acquire)!=next) {
                __asm__ volatile("yield" ::: "memory");
                if((++spins&1023)==0)std::this_thread::yield();
            }
        }
        job_=nullptr;job_context_=nullptr;if(error_)std::rethrow_exception(error_);
    }
};
// Fixed row blocks; relaxed fetch_add assigns unique disjoint ranges.
// Existing Pool publication/completion owns all callback/cursor lifetimes.
template<class Fn> void projection_blocks(Pool& pool,size_t rows,size_t block,Fn fn) {
    struct alignas(128) Cursor {std::atomic<size_t> next{0};};
    Cursor cursor;
    pool.run(rows,[&](size_t,size_t,int worker){
        for(;;) {
            const size_t begin=cursor.next.fetch_add(block,std::memory_order_relaxed);
            if(begin>=rows)break;
            fn(begin,std::min(rows,begin+block),worker);
        }
    });
}

int main(){try{
 size_t jobs=0,checked_rows=0;
 const std::vector<std::vector<size_t>> shapes={{0},{1},{3},{63},{64},{65},{0,3,0,1},{3,61,1,63,65,257},{2048,1024,1024},{3072,3072},{1024},{151936}};
 for(int workers:{1,6,8,12,64}){
  Pool pool(workers);
  for(int repeat=0;repeat<8;++repeat){
   if(repeat%2==0)std::this_thread::sleep_for(std::chrono::milliseconds(1));
   for(size_t block:{size_t(64),size_t(256)})for(const auto& dims:shapes){
    size_t total=0;for(auto n:dims)total+=n;
    std::vector<std::atomic<unsigned>> seen(total);for(auto&x:seen)x.store(0);
    std::atomic<size_t> callbacks{0};
    projection_blocks(pool,total,block,[&](size_t begin,size_t end,int worker){
     if(begin>=end||end>total||end-begin>block||begin%block||worker<0||worker>=workers)throw std::runtime_error("claim bounds");
     callbacks.fetch_add(1,std::memory_order_relaxed);
     size_t offset=0;
     for(size_t rows:dims){const size_t limit=offset+rows,first=std::max(begin,offset),last=std::min(end,limit);size_t i=first;
      for(;i+4<=last;i+=4)for(size_t lane=0;lane<4;++lane)seen[i+lane].fetch_add(1,std::memory_order_relaxed);
      for(;i<last;++i)seen[i].fetch_add(1,std::memory_order_relaxed);
      offset=limit;
     }
    });
    if(callbacks.load()!=(total+block-1)/block)throw std::runtime_error("claim count");
    for(auto&x:seen)if(x.load()!=1)throw std::runtime_error("row omitted/duplicated");
    checked_rows+=total;++jobs;
   }
   bool caught=false;
   try{projection_blocks(pool,4096,64,[](size_t begin,size_t,int){if(begin==0)throw std::runtime_error("expected callback error");});}catch(const std::runtime_error&){caught=true;}
   if(!caught)throw std::runtime_error("exception lost");
   std::atomic<size_t> count{0};projection_blocks(pool,65,64,[&](size_t begin,size_t end,int){count.fetch_add(end-begin,std::memory_order_relaxed);});
   if(count.load()!=65)throw std::runtime_error("reuse after exception");
  }
 }
 std::cout<<"{\"completed\":true,\"passed\":true,\"jobs\":"<<jobs<<",\"rows_checked\":"<<checked_rows<<",\"workers\":[1,6,8,12,64],\"blocks\":[64,256]}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
