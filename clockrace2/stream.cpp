// Stream the same released observations into the two feature banks without
// materialising a candidate-feature array for the whole evaluation.
#ifndef LINK_BANK
#error define LINK_BANK
#endif
#if LINK_BANK == 0
#include "clocks.hpp"
#elif LINK_BANK == 6
#include "airport.hpp"
using Memory = Air;
#elif LINK_BANK == 3
#include "forum.hpp"
using Memory = Forum;
#elif LINK_BANK == 2 || LINK_BANK == 4
#include "items.hpp"
using Memory = Choice<LINK_BANK == 2>;
#else
#error unknown feature bank
#endif

namespace {
using Tick = int64_t;
struct Stream {
    int nodes, length;
    const int32_t *s;
    const Tick *t;
    const int16_t *r;
    Tick *stats;
    int pos = 0;
#if LINK_BANK == 0
    Engine bank;
#else
    Memory bank;
#endif
    Stream(int kind, int n, int size, const int32_t *u, const int32_t *d,
           const Tick *time, const int16_t *rel, const double *aux, Tick *work)
        :nodes(n), length(size), s(u), t(time), r(rel), stats(work),
#if LINK_BANK == 0
         bank(Task(kind), n, u, d, time, rel, aux)
#else
         bank(route::View{n, size, u, d, time, rel, aux, work})
#endif
    { (void)kind; }

    int advance(int q, int width, const Tick *ix, const Tick *stop, const int32_t *c,
                void *buffer, void *common) {
        if (q<=0 || width<=0 || !buffer) return 1;
#if LINK_BANK == 0
        if (!common) return 1;
        H *out = static_cast<H*>(buffer);
#else
        (void)common;
        auto *out = static_cast<uint8_t*>(buffer);
        std::fill_n(out, size_t(q)*width*route::F, uint8_t(0));
#endif
        for (int i=0; i<q; ++i) {
            if (ix[i]<0 || ix[i]>=length || stop[i]<pos || stop[i]>ix[i]) return 2;
            const int j = int(ix[i]), a = s[j], k = r[j];
            const Tick now = t[j];
            if (stop[i] && t[stop[i]-1]>=now) return 3;
            while (pos<stop[i]) {
#if LINK_BANK == 0
                bank.add(bank.cursor++);
#else
                bank.commit(pos);
#endif
                ++pos;
            }
#if LINK_BANK == 0
            bank.context(static_cast<H*>(common) + size_t(i)*G, a, k, now);
            const double da=angle(now,bank.day), we=angle(now,bank.week);
            Phase ph{float(std::cos(da)), float(std::sin(da)), float(std::cos(we)), float(std::sin(we))};
#else
            bank.issue(a,k,now,pos ? t[pos-1] : now);
#endif
            for (int m=0; m<width; ++m) {
                size_t z=size_t(i)*width+m;
                int v=c[z];
                if (v>=nodes || v< -1) return 4;
#if LINK_BANK == 0
                bank.emit(out+z*F,a,v,k,now,ph);
#else
                if (v<0) continue;
                bank.read(v,out+z*route::F);
                ++stats[1];
#endif
            }
        }
        stats[0]=pos;
#if LINK_BANK == 0
        stats[1]=bank.reads; stats[2]=bank.writes; stats[3]=bank.links;
        stats[4]=bank.pair.size(); stats[5]=bank.transition.size();
        stats[7]=bank.pair_rel.size();
        stats[8]=bank.recv_rel.size(); stats[9]=bank.send_rel.size();
#endif
        return 0;
    }
};
}
extern "C" void* begin_link(int task,int n,int count,const int32_t *s,const int32_t *d,
        const Tick *t,const int16_t *r,const double *aux,Tick *work) {
    try {return new Stream(task,n,count,s,d,t,r,aux,work);}
    catch (const std::exception&){return nullptr;}
}
extern "C" int advance_link(void *handle,int count,int width,const Tick *ix,
        const Tick *limit,const int32_t *c,void *out,void *context) {
    try {return static_cast<Stream*>(handle)->advance(count,width,ix,limit,c,out,context);}
    catch (const std::exception&){return 5;}
}
extern "C" void end_link(void *p){delete static_cast<Stream*>(p);}
