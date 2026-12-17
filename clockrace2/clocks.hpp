// Delayed-reveal ClockRace. One state write per event, only after its disclosure.
// In-memory positions index real timestamps. No row, key, node ID or candidate
// ordinal is emitted. All pending edges remain physically outside the banks.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
using I=int32_t;
using U=uint64_t;
using H=_Float16;
constexpr I F=56, G=16;
constexpr double DAY=86400, PI=3.14159265358979323846;
enum Task {REVIEW=2,FORUM=3,MYKET=4,FLIGHT=6};
struct Trace {
    I count=0,last=-1,previous=-1,first=-1,distinct=0,streak=0;
    float fast=0,medium=0,slow=0;
};
struct Phase {
    float x=0,y=0,z=0,w=0;
};
struct Slot {
    Trace tr;
    I at=0;
};
struct PairHash {
    size_t operator()(U k) const {
        k^=k>>30; k*=UINT64_C(0xbf58476d1ce4e5b9);
        k^=k>>27; k*=UINT64_C(0x94d049bb133111eb);
        return k^(k>>31);
    }
};
template<class T> using Map=std::unordered_map<U,T,PairHash>;
inline U key(I a,I b) { return (U(uint32_t(a))<<32) | uint32_t(b); }
template<class T> const T &lookup(const Map<T>& bank, U k){
    static const T empty{};
    const auto it=bank.find(k);
    return it==bank.end()?empty:it->second;
}
inline float logp(double value){return float(std::log1p(value));}
inline float decay(double gap,double period) {return std::exp(float(-gap/period));}
inline double angle(int64_t t,double period){return (2*PI/period)*double(t%int64_t(period));}

struct Engine {
    Task task;
    I n;
    const I *s,*d;
    const int64_t *t;
    const int16_t *r;
    const double *weight;
    bool typed,shared;
    std::array<double,3> tau;
    double day,week;
    std::vector<Trace> src,dst;
    std::vector<Phase> phase;
    std::vector<I> topic;
    Map<Slot> pair;
    Map<Trace> pair_rel,recv_rel,send_rel,transition;
    I cursor=0;
    U reads=0,writes=0,links=0;
    Engine(Task kind,I size,const I* from,const I* to,const int64_t* times,
            const int16_t* rel,const double* amount)
        :task(kind),n(size),s(from),d(to),t(times),r(rel),weight(amount),
         typed(kind==FORUM||kind==MYKET),
         shared(kind==FORUM||kind==FLIGHT),
         tau{900.,0.5*DAY,7*DAY},day(DAY),week(7*DAY),src(n),dst(n),phase(n),
         topic(n,-1) {
        if(kind==REVIEW||kind==FLIGHT){
            tau={3*DAY,28*DAY,365*DAY};day=7*DAY;week=365*DAY;
        }else if(kind==MYKET) tau={3600.,2*DAY,14*DAY};
        else if(kind==FORUM) tau={180.,10800.,3*DAY};
    }
    void tick(Trace& x,I i,bool fresh,bool again){
        const auto dt=x.last<0?0:t[i]-t[x.last];
        x.fast=x.fast*decay(dt,tau[0])+1;
        x.medium=x.medium*decay(dt,tau[1])+1;
        x.slow=x.slow*decay(dt,tau[2])+1;
        if(!x.count)x.first=i;
        x.previous=x.last;x.last=i;
        x.count++;x.distinct+=fresh;
        x.streak=again?x.streak+1:1;
        writes++;
    }
    void add(I i){
        I a=s[i],c=d[i],k=r[i];
        Trace &out=src[a], &in=dst[c];
        Slot &p=pair[key(a,c)];
        bool fresh=!p.tr.count;
        if(out.count && t[out.last]<t[i] && task!=FORUM){
            tick(transition[key(d[out.last],c)],i,false,false);links++;
        }
        tick(out,i,fresh,out.count&&d[out.last]==c);
        tick(in,i,fresh,in.count&&s[in.last]==a);
        tick(p.tr,i,false,false);p.at=out.count;
        Phase &ph=phase[c];
        double w=angle(t[i],day), z=angle(t[i],week);
        ph.x+=float(std::cos(w));ph.y+=float(std::sin(w));
        ph.z+=float(std::cos(z));ph.w+=float(std::sin(z));
        if(typed){
            Trace& pr=pair_rel[(U(k)*n+a)*n+c];
            tick(recv_rel[key(k,c)],i,!pr.count,false);
            tick(send_rel[key(k,a)],i,!pr.count,false);
            tick(pr,i,false,false);
        }
        if(task==FORUM && k==1)topic[a]=c;
    }
    double lag(I i,int64_t now) const {return i<0?0:double(now-t[i]);}
    double span(const Trace& p) const {return p.count?double(t[p.last]-t[p.first]):0;}
    double gap(const Trace& p) const {return p.count>=2?double(t[p.last]-t[p.previous]):0;}
    void clock(H* f,const Trace& p,int64_t now) const {
        if(!p.count)return;
        double age=lag(p.last,now),mean=span(p)/std::max(1,p.count-1);
        f[0]=H(logp(p.count));f[1]=H(logp(age));f[2]=H(logp(span(p)));f[3]=H(logp(gap(p)));
        f[4]=H(logp(p.fast*decay(age,tau[0])));
        f[5]=H(logp(p.medium*decay(age,tau[1])));
        f[6]=H(logp(p.slow*decay(age,tau[2])));
        f[7]=H(p.count>1?logp(age)-logp(mean):0);
    }
    void context(H* g,I a,I k,int64_t now) const {
        std::fill(g,g+G,H(0));
        const Trace& u=src[a];
        clock(g,u,now);
        g[8]=H(logp(u.distinct));g[9]=H(logp(u.streak));
        const Trace& w=typed?lookup(send_rel,key(k,a)):u;
        g[10]=H(logp(w.count));g[11]=H(logp(lag(w.last,now)));
        g[12]=H(logp(lag(cursor-1,now)));
        g[13]=H(std::sin(angle(now,day)));
        g[14]=H(std::cos(angle(now,day)));
        g[15]=H(std::cos(angle(now,week)));
    }
    void emit(H* f,I a,I c,I k,int64_t now,const Phase& q){
        std::fill(f,f+F,H(0));
        if(c<0)return;
        const Trace &u=src[a], &v=dst[c];
        const Slot &p=lookup(pair,key(a,c));
        clock(f,p.tr,now);
        if(p.tr.count){
            f[8]=H(u.last==p.tr.last);
            f[9]=H(logp(u.count-p.at));
        }
        clock(f+10,v,now);
        f[18]=H(logp(v.distinct));f[19]=H(logp(v.streak));
        if(shared){
            const Trace& z=src[c];
            f[20]=H(logp(z.count));f[21]=H(logp(lag(z.last,now)));
            f[22]=H(logp(span(z)));f[23]=H(logp(z.distinct));
            f[24]=H(logp(z.fast*decay(lag(z.last,now),tau[0])));
            f[25]=H(logp(z.medium*decay(lag(z.last,now),tau[1])));
            const Trace& back=lookup(pair,key(c,a)).tr;
            f[26]=H(logp(back.count));f[27]=H(logp(lag(back.last,now)));
            f[28]=H(logp(back.fast*decay(lag(back.last,now),tau[0])));
            f[29]=H(logp(back.medium*decay(lag(back.last,now),tau[1])));
            reads+=2;
        }
        if(typed){
            const Trace& pr=lookup(pair_rel,(U(k)*n+a)*n+c);
            const Trace& rr=lookup(recv_rel,key(k,c));
            f[30]=H(logp(pr.count));f[31]=H(logp(lag(pr.last,now)));
            f[32]=H(logp(rr.count));f[33]=H(logp(lag(rr.last,now)));
            f[34]=H(logp(rr.fast*decay(lag(rr.last,now),tau[0])));
            f[35]=H(logp(rr.medium*decay(lag(rr.last,now),tau[1])));
            f[36]=H(logp(rr.slow*decay(lag(rr.last,now),tau[2])));
            f[37]=H(logp(rr.distinct));reads+=2;
        } else if(p.tr.count){
            double dt=lag(p.tr.last,now);
            f[30]=H(logp(std::abs(dt-day)));
            f[31]=H(logp(std::abs(dt-week)));
            f[32]=H(logp(std::abs(dt-2*day)));
            f[33]=H(logp(std::abs(dt-4*day)));
            f[34]=H(logp(std::abs(dt-gap(p.tr))));
            f[35]=H(logp(p.tr.count)-logp(u.count));
            f[36]=H(logp(p.tr.count)-logp(v.count));
            f[37]=H(logp(lag(u.last,now))-logp(dt));
        }
        if(v.count){
            const Phase& ph=phase[c];
            f[38]=H((ph.x*q.x+ph.y*q.y)/v.count);
            f[39]=H((ph.z*q.z+ph.w*q.w)/v.count);
            f[40]=H((ph.x*q.y-ph.y*q.x)/v.count);
            f[41]=H((ph.z*q.w-ph.w*q.z)/v.count);
            f[42]=H(logp(lag(v.last,now))-logp(lag(cursor-1,now)));
            f[43]=H(logp(v.count)-logp(span(v)/DAY));
        }
        if(task==FORUM){
            I x=topic[a],y=topic[c];
            f[44]=H((x>=0&&x==y));f[45]=H((x==c));
            const Trace& sy=lookup(pair,key(a,y)).tr;
            const Trace& cx=lookup(pair,key(c,x)).tr;
            f[46]=H(logp(sy.count));f[47]=H(logp(lag(sy.last,now)));
            f[48]=H(logp(cx.count));f[49]=H(logp(lag(cx.last,now)));
            f[50]=H(x>=0?logp(dst[x].count):0);
            f[51]=H(y>=0?logp(dst[y].count):0);
            f[52]=H(x>=0&&v.last>=0&&topic[s[v.last]]==x);
            f[53]=H(x>=0&&v.previous>=0&&topic[s[v.previous]]==x);
            f[54]=H(src[c].count?logp(lag(src[c].previous,now)):0);
            f[55]=H(k==0 && src[c].count && d[src[c].last]==a);
            reads+=5;
        }else{
            if(u.count){
                const Trace& z=lookup(transition,key(d[u.last],c));
                f[44]=H(logp(z.count));f[45]=H(logp(lag(z.last,now)));
                f[46]=H(logp(z.medium*decay(lag(z.last,now),tau[1])));
                f[47]=H(logp(z.slow*decay(lag(z.last,now),tau[2])));
                f[48]=H(z.count?logp(z.count)-logp(v.count):0);
                f[49]=H(u.previous>=0&&d[u.previous]==c);
                reads++;
            }
            f[50]=H(v.previous>=0&&s[v.previous]==a);
            f[51]=H(v.last>=0&&s[v.last]==a);
            f[52]=H(logp(lag(v.previous,now)));
            if(task==REVIEW){
                f[53]=H(v.count?std::asinh(weight[v.last]):0);
                f[54]=H(p.tr.count?std::asinh(weight[p.tr.last]):0);
                f[55]=H((v.count&&u.count)?std::asinh(weight[v.last]-weight[u.last]):0);
            }else if(v.count){
                double dt=lag(v.last,now);
                f[53]=H(logp(std::abs(dt-week)));f[54]=H(logp(std::abs(dt-day)));
                f[55]=H(logp(std::abs(dt-gap(v))));
            }
        }
        reads+=3;
    }
};
}
