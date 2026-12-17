#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using I=int32_t;
using L=int64_t;
struct Link { I i; double w; };
struct Query { I q; double p; };
struct Mass {
    L last=-1;
    I bridges=0;
    double sum=0, forward=0, peak=0;
};
constexpr L DAY=86400;
constexpr int F=6;
}


extern "C" int paths(I review,I n,I N,I Q,I W,const I* u,const I* a,const L* t,const double* weight,
        const L* index,const I* candidate,const L* stamp,const L* limit,float* features,L* stats,I mapped){
    try{
        std::vector<std::vector<Link>> contacts(n),incoming(n);
        std::vector<std::vector<Query>> asking(n);
        std::vector<Mass> mass(n);
        std::vector<double> volume(n);
        std::vector<I> marker(n,-1),newest(n,-1);
        L half=review?365*DAY:7*DAY;
        I head=0,begin=0,group=0;
        while(begin<Q){
            I end=begin+1;
            const L snapshot=stamp[begin],bound=limit[begin];
            while(end<Q && stamp[end]==snapshot && limit[end]==bound)end++;
            if(head>bound || bound>N || bound<0)return 1;
            for(I q=begin;q<end;q++){
                if(snapshot>t[index[q]]||limit[q]<bound)return 2;
            }
            // Strictly earlier than the snapshot and before the release boundary.
            while(head<bound&&t[head]<snapshot){
                newest[a[head]]=head;
                contacts[u[head]].push_back({head,0});head++;
            }
            if(head<bound || (head && t[head-1]>=snapshot))return 3;
            const L oldest=review?INT64_MIN:snapshot-30*DAY;
            std::fill(marker.begin(),marker.end(),-1);
            std::fill(volume.begin(),volume.end(),0.);
            double total=0;
            // Keep each user's newest contact with each app or item. Equal
            // timestamps resolve by the already disclosed stream order.
            for(I i=0;i<n;i++){
                incoming[i].clear();
                asking[i].clear();
                auto& row=contacts[i];
                size_t used=0;
                for(size_t k=row.size();k>0;k--){
                    I e=row[k-1].i,c=a[e];
                    if(t[e]<oldest)break;
                    if(marker[c]==i)continue;
                    marker[c]=i;
                    double w=std::exp2(double(t[e]-snapshot)/half);
                    if(review)w*=std::exp2(weight[e])/5.;
                    total+=w;volume[c]+=w;
                    row[row.size()-1-used++]={e,w};
                }
                if(used<row.size())std::move(row.end()-used,row.end(),row.begin());
                row.resize(used);
            }
            for(I i=0;i<n;i++){
                auto& row=contacts[i];
                double den=0;
                for(auto& l:row)den+=l.w;
                for(auto& l:row){
                    const I item=a[l.i];
                    incoming[item].push_back({l.i,l.w/volume[item]});
                    l.w/=den;
                }
                stats[1]+=row.size();
            }
            // A query sends its first-step mass only to items in its history.
            std::vector<I> awake;
            std::fill(features+size_t(begin)*W*F,features+size_t(end)*W*F,0.f);
            for(I q=begin;q<end;q++){
                const auto& row=contacts[u[index[q]]];
                for(auto& l:row){
                    auto& rowq=asking[a[l.i]];
                    if(rowq.empty())awake.push_back(a[l.i]);
                    rowq.push_back({q,l.w});
                }
                stats[2]+=row.size();
                for(I k=0;k<W;k++){
                    const size_t h=size_t(q)*W+k;
                    const I c=candidate[h];
                    if(c>=0 && total>0)features[h*F+5]=float(volume[c]/total);
                }
            }
            // The first request that needs an item can be outside another
            // request's horizon. Order additions by the last disclosed event
            // instead. Each event has exactly one item, so there are no ties.
            std::sort(awake.begin(),awake.end(),[&newest](I x,I y){
                return newest[x]<newest[y];
            });
            for(I item:awake){
                const L tag=++stats[5];
                // P(item,user) P(user,candidate). Accumulate just one row.
                for(auto& left:incoming[item]){
                    auto& row=contacts[u[left.i]];
                    for(auto& right:row){
                        const I c=a[right.i];
                        auto& m=mass[c];
                        if(m.last!=tag){m=Mass{};m.last=tag;}
                        const double h=left.w*right.w;
                        m.sum+=h;m.bridges++;
                        m.forward+=h*(t[right.i]>t[left.i]?1.:(t[right.i]==t[left.i]?0.5:0.));
                        m.peak=std::max(m.peak,h);
                    }
                    stats[3]+=row.size();
                }
                for(auto& l:asking[item]){
                    const size_t base=size_t(l.q)*W;
                    for(I k=0;k<W;k++){
                        I c=candidate[base+k];
                        if(c<0)continue;
                        auto& m=mass[c];
                        if(m.last!=tag)continue;
                        float* f=features+(base+k)*F;
                        if(c==item)f[0]=l.p;
                        f[1]+=float(l.p*m.sum);
                        f[2]+=float(l.p*m.forward);
                        f[3]=std::max(f[3],float(l.p*m.peak));
                        f[4]+=float(l.p*m.bridges);
                    }
                    stats[4]+=W;
                }
            }
            stats[0]++;stats[6]=head;
            if(mapped){
                uintptr_t mask=uintptr_t(sysconf(_SC_PAGESIZE)-1);
                uintptr_t lo=(uintptr_t(features+size_t(begin)*W*F)+mask)&~mask;
                uintptr_t hi=uintptr_t(features+size_t(end)*W*F)&~mask;
                if(hi>lo)madvise(reinterpret_cast<void*>(lo),hi-lo,MADV_DONTNEED);
            }
            if(mapped&&group++%20==0){
                std::printf("bridge %d / %d committed %d rows %ld\n",end,Q,head,stats[5]);
                std::fflush(stdout);
            }
            begin=end;
        }
        return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 4;}
}
