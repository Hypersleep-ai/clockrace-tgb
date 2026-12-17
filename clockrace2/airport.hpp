#include "common.hpp"
namespace {
using namespace route;
struct Day {
    I when,count;
};
struct Service {
    std::vector<Day> days;
    I total=0, repeated=0,named=0;
    std::array<double,8> recent{};
    void commit(I now,double call,L* stats){
        if(!total || days.back().when!=now)days.push_back({now,0});
        ++days.back().count;
        if(call>0){
            ++named;
            for(I j=0;j<std::min(total,8);++j){
                ++stats[7];
                if(recent[j]==call){++repeated;break;}
            }
        }
        recent[total%8]=call;
        ++total;
    }
};
struct Airport {
    bool visible=false;
    // Uninitialized properties are never read from the static table before first receipt.
    double x=0,y=0,z=0;
    int country=0,region=0,scale=0;
    void reveal(const double* a){
        visible=true;country=I(a[2]);region=I(a[3]);scale=I(a[4]);
        const double pi=3.14159265358979323846;
        double lon=a[0]*pi/180.,lat=a[1]*pi/180.;
        x=std::cos(lat)*std::cos(lon);y=std::cos(lat)*std::sin(lon);z=std::sin(lat);
    }
    bool ready()const{return visible&&region>0;}
};
struct Air{
    View v;
    std::vector<Airport> ports;
    Table<Service> path;
    Table<Trace> region;
    I s=-1,today=0;L now=0;
    explicit Air(View a):v(a),ports(a.n){path.reserve(a.n*48);}
    void reveal(I a){if(!ports[a].visible)ports[a].reveal(v.amount+size_t(a)*5);}
    void commit(I i){
        I a=v.s[i],b=v.d[i];reveal(a);reveal(b);
        Service &p=path[key(a,b)];
        v.stats[5]+=!p.total;
        p.commit(I(v.t[i]/DAY),v.amount[size_t(v.n)*5+i],v.stats);
        ++v.stats[2];
        if(ports[b].ready()){
            region[key(a,ports[b].region)].add(i,v,7*DAY,28*DAY);++v.stats[6];
        }
    }
    void issue(I a,I,L t,L){s=a;today=I(t/DAY);now=t;}
    void read(I c,B* f){
        const Airport& a=ports[s];const Airport& b=ports[c];
        if(a.ready()&&b.ready()){
            // Chord length on the unit sphere is monotone in great-circle distance.
            double dist=6371.*std::sqrt(std::max(0.,2.-2.*(a.x*b.x+a.y*b.y+a.z*b.z)));
            f[1]=rate(dist);f[2]=code(a.country==b.country);f[3]=code(a.region==b.region);
            f[4]=code(a.scale);f[5]=code(b.scale);
            const Trace& z=get(region,key(s,b.region));
            f[6]=rate(z.count);f[7]=rate(z.long_mass*std::exp(-v.lag(z.last,now)/(28.*DAY)));
            ++v.stats[4];
        }
        const auto& p=get(path,key(s,c));
        if(!p.total)return;
        f[0]=rate(p.total);
        f[8]=rate(p.days.size());f[9]=code(8.*p.named/p.total);
        f[10]=code(8.*p.repeated/p.total);
        I month=0,weekly=0,nweekly=0,fortnight=0,four=0,near=0;
        for(auto it=p.days.rbegin();it!=p.days.rend();++it){
            I gap=today-it->when;
            ++v.stats[3];
            if(gap>56)break;
            if(gap<=28)++month;
            if(gap<=14)++fortnight;
            if(gap<=4)near+=it->count;
            if(gap%7==0){++weekly;nweekly+=it->count;}
            if(gap%7==0 && gap<=28)++four;
            if(gap==2)f[11]=rate(it->count);
            if(gap==3)f[12]=rate(it->count);
            if(gap==21)f[13]=rate(it->count);
            if(gap==28)f[14]=rate(it->count);
        }
        f[15]=rate(month);f[16]=rate(fortnight);f[17]=rate(four);
        f[18]=rate(weekly);f[19]=rate(nweekly);f[20]=rate(near);
        if(today-p.days.front().when>=357){
            auto e=std::lower_bound(p.days.begin(),p.days.end(),today-371,
                    [](const Day& a,I t){return a.when<t;});
            I count=0;
            while(e!=p.days.end()&&e->when<=today-357){
                if(today-e->when==364)f[21]=rate(e->count);
                count+=e->count;++e;++v.stats[3];
            }
            f[22]=rate(count);
        }
        const auto& back=get(path,key(c,s));
        if(back.total)f[23]=rate(today-back.days.back().when);
    }
};
}
