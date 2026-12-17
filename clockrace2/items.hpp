#include "common.hpp"
namespace {
using namespace route;
struct Association{
    I n=0,last=-1,near=0;
    float marked=0;
};
struct History{
    I n=0;
    std::array<I,8> recent{};
};
struct Record{
    Trace install,update;
    double sum=0,squares=0,prior_pop=0;
    I count=0,last=-1,first=-1,new_users=0;
    void add(double y,I i){
        if(!count)first=i;
        ++count;sum+=y;squares+=y*y;last=i;
    }
    double mean()const{return sum/std::max(count,1);}
    double deviation()const{return std::sqrt(std::max(0.,squares/std::max(1,count)-mean()*mean()));}
};
template<bool Review> struct Choice{
    View v;
    Table<Association> links;
    std::vector<History> basket;
    std::vector<Record> record,customers;
    I s=-1,k=-1;L now=0,when=0;
    explicit Choice(View a):v(a),basket(a.n),record(a.n),customers(a.n){links.reserve(Review?6000000:18000000);}
    double outcome(I e)const{return Review?v.amount[e]:v.r[e];}
    // An unordered co-visit is one address. Orientation and numeric order are unobservable.
    static K address(I a,I b){return key(std::min(a,b),std::max(a,b));}
    void commit(I e){
        I a=v.s[e],c=v.d[e],r=v.r[e];auto& u=customers[a];auto& d=record[c];
        History& h=basket[a];I used=0,pos=h.n;
        for(I i=0;i<h.n;++i){
            I j=h.recent[i],p=v.d[j];
            if(p==c){pos=i;continue;}
            if((!Review && v.r[j]!=r)||used>=(Review?8:2))continue;
            ++used;
            auto& z=links[address(p,c)];
            v.stats[5]+=z.n==0;
            ++z.n;z.last=e;
            z.near+=v.lag(j,v.t[e])<=(Review?7*DAY:3600);
            z.marked+=Review?float(std::abs(outcome(e)-outcome(j))):float(r);
            ++v.stats[3];
        }
        for(I i=std::min(pos,7);i>0;--i)h.recent[i]=h.recent[i-1];
        h.recent[0]=e;
        if(pos==h.n&&h.n<8)++h.n;
        auto& z=r?d.update:d.install;
        z.add(e,v,Review?7*DAY:3600.,Review?60*DAY:3*DAY);
        u.prior_pop+=std::log1p(d.count);
        d.prior_pop+=std::log1p(u.count);
        d.new_users+=u.count<3;
        u.add(outcome(e),e);d.add(outcome(e),e);
        v.stats[2]+=3;
    }
    void issue(I a,I b,L t,L cutoff){s=a;k=b;now=t;when=cutoff;}
    void read(I c,B* f){
        const auto& d=record[c];const auto& u=customers[s];
        if(!d.count)return;
        f[0]=rate(d.count);
        const auto& h=basket[s];
        I total=0,touch=0,hits=0,max_count=0,latest=-1;
        double lift=0,directional=0;
        for(I i=0;i<h.n;++i){
            I j=h.recent[i],p=v.d[j];
            if(p==c)continue;
            const auto& z=get(links,address(p,c));
            ++v.stats[4];
            if(!z.n)continue;
            ++hits;total+=z.n;touch+=z.near;max_count=std::max(max_count,z.n);
            latest=std::max(latest,z.last);
            double share=double(z.n)/std::max(1,record[p].count);
            lift+=share/(1.+i);
            directional+=Review?z.n/(1.+z.marked/z.n):(k?z.marked:z.n-z.marked);
            if(i==0){f[1]=rate(z.n);f[2]=rate(v.lag(z.last,when));}
            ++v.stats[6];
        }
        f[3]=rate(total);f[4]=rate(touch);f[5]=rate(hits);f[6]=rate(max_count);
        f[7]=rate(v.lag(latest,when));f[8]=rate(1e6*lift);f[9]=rate(directional);
        f[10]=code(d.prior_pop/d.count);f[11]=code(8.*d.new_users/d.count);
        f[12]=code(u.prior_pop/std::max(1,u.count));
        f[13]=rate(v.lag(d.first,now));
        if constexpr(Review){
            f[14]=code(d.mean());f[15]=code(d.deviation());f[16]=code(u.mean());
            f[17]=code(u.deviation());
            f[18]=code(std::abs(u.mean()-d.mean()));
            f[19]=code(std::abs(u.mean()-outcome(d.last)));
            f[20]=code(u.count?std::abs(outcome(u.last)-d.mean()):0.);
            f[21]=rate(d.install.short_mass);f[22]=rate(d.install.long_mass);
            f[23]=rate(v.lag(d.last,when));
        }else{
            auto fast=[&](const Trace& z){return z.short_mass*std::exp(-v.lag(z.last,when)/3600.);};
            auto slow=[&](const Trace& z){return z.long_mass*std::exp(-v.lag(z.last,when)/(3.*DAY));};
            f[14]=rate(d.install.count);f[15]=rate(d.update.count);
            f[16]=rate(fast(d.install));f[17]=rate(fast(d.update));
            f[18]=rate(slow(d.install));f[19]=rate(slow(d.update));
            f[20]=rate(v.lag(d.update.last,when));f[21]=rate(v.lag(d.install.last,when));
            f[22]=code(8.*d.mean());f[23]=code(8.*u.mean());
        }
        ++v.stats[7];
    }
};
}
