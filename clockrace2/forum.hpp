#include "common.hpp"
namespace {
using namespace route;
// Both writing to a forum and being answered there establish membership.
struct Membership{
    I group,posts=0,replies=0,post=-1,answer=-1;
    I total()const{return posts+replies;}
    I last()const{return std::max(post,answer);}
};
struct Pending {
    I last=-1,position=0;
    std::vector<I> items;
};
struct Peer{
    static constexpr int limit=16;
    std::array<I,limit> last{};
    I n=0;
    void add(I i){ last[n%limit]=i;++n; }
    I at(I j)const{return last[(n-1-j)%limit];}
};
struct Forum {
    View v;
    Table<I> index;
    Table<Trace> moves;
    std::vector<std::vector<Membership>> topics;
    std::vector<Pending> pending;
    std::vector<Peer> peer;
    std::vector<I> last,posts,size,echo,received,stamp,position,met,met_age,suggest,support;
    I source=-1,kind=-1,turn=0,group=-1;
    L now=0,when=0;
    explicit Forum(View a):v(a),topics(a.n),pending(a.n),peer(a.n),last(a.n,-1),
        posts(a.n),size(a.n),echo(a.n,-1),received(a.n),stamp(a.n),position(a.n),
        met(a.n),met_age(a.n),suggest(a.n),support(a.n){index.reserve(a.n*12);}
    Membership& ensure(I user,I g){
        auto &b=topics[user];
        const auto [it,inserted]=index.try_emplace(key(user,g),I(b.size()));
        if(inserted){b.push_back({g});++v.stats[5];}
        ++v.stats[2];
        return b[it->second];
    }
    void commit(I i){
        const I a=v.s[i], c=v.d[i], k=v.r[i];
        if(k==1){
            auto& m=ensure(a,c);m.posts++;m.post=i;
            ++posts[a];++size[c];
            if(last[a]>=0 && v.t[last[a]]<v.t[i]){
                moves[key(v.d[last[a]],c)].add(i,v);
                ++v.stats[6];
            }
            last[a]=i;
        }else{
            peer[a].add(i);peer[c].add(i);
        }
        // A co-occurrence, not an asserted message identity. Pair in reveal order.
        Pending &p=pending[a];
        if(p.last<0||v.t[p.last]!=v.t[i]||p.position==I(p.items.size())){
            p.items.clear();p.position=0;
        }
        if(p.items.empty()||v.r[p.items[p.position]]==k)p.items.push_back(i);
        else{
            I j=p.items[p.position++],u=k?v.d[j]:c,g=k?c:v.d[j];
            auto& m=ensure(u,g);m.replies++;m.answer=i;
            echo[u]=g;++received[u];++v.stats[4];
        }
        p.last=i;
    }
    I other(I a,I e)const{return v.s[e]==a?v.d[e]:v.s[e];}
    void issue(I a,I k,L t,L cutoff){
        source=a;kind=k;now=t;when=cutoff;turn++;
        group=last[a]<0?-1:v.d[last[a]];
        if(k==0){
            I z=0;
            for(const auto& m:topics[a]){
                stamp[m.group]=turn;position[m.group]=z++;
            }
            v.stats[3]+=z;
        }
        const auto& q=peer[a];
        for(I i=0;i<std::min(q.n,Peer::limit);++i){
            I e=q.at(i),b=other(a,e);
            if(met[b]!=turn){met[b]=turn;met_age[b]=e;}
            auto add=[&](I w){
                if(w<0)return;
                if(suggest[w]!=turn){suggest[w]=turn;support[w]=0;}
                ++support[w];
            };
            if(k==1){
                add(echo[b]);if(last[b]>=0)add(v.d[last[b]]);
            }
            ++v.stats[7];
        }
    }
    void board(I c,B* f){
        f[0]=rate(size[c]);f[1]=code(echo[source]==c);
        f[2]=rate(suggest[c]==turn?support[c]:0);
        auto it=index.find(key(source,c));
        if(it!=index.end()){
            const auto& m=topics[source][it->second];
            f[3]=rate(m.replies);f[4]=rate(v.lag(m.answer,when));
            f[5]=rate(v.lag(m.post,when));f[6]=code(8.*m.total()/(posts[source]+received[source]));
        }
        if(group>=0){
            const auto& z=get(moves,key(group,c));
            f[7]=rate(z.count);f[8]=rate(v.lag(z.last,now));f[9]=rate(z.short_mass);
            f[10]=rate(z.long_mass);f[11]=code(12.*std::sqrt(z.count/double(size[group])));
        }
        f[12]=rate(topics[source].size());f[13]=rate(posts[source]);
    }
    void read(I c,B* f){
        if(kind==1){board(c,f);return;}
        f[0]=rate(posts[c]);f[1]=rate(received[c]);f[2]=rate(topics[c].size());
        f[3]=code(group>=0&&echo[c]==group);f[4]=code(echo[c]>=0&&echo[c]==echo[source]);
        f[5]=rate(v.lag(last[c],when));
        f[6]=rate(echo[c]<0?0:size[echo[c]]);
        I common=0,own=0,answers=0,last_c=-1,last_s=-1,smallest=0;
        double dot=0,overlap=0,rare=0;
        L closest=0,active=0;
        v.stats[3]+=topics[c].size();
        for(const auto& d:topics[c]){
            I g=d.group;
            if(stamp[g]!=turn)continue;
            const auto& a=topics[source][position[g]];
            ++common;answers+=d.replies;own+=(a.posts>0 && d.posts>0);
            last_s=std::max(last_s,a.last());last_c=std::max(last_c,d.last());
            if(!smallest||size[g]<smallest)smallest=size[g];
            dot+=double(a.total())*d.total();
            overlap+=std::min(a.total(),d.total());
            rare+=1e5*double(a.total())*d.total()/size[g];
            L sync=std::abs(v.t[d.last()]-v.t[a.last()]);
            L cold=std::max(v.lag(a.last(),when),v.lag(d.last(),when));
            if(common==1||sync<closest)closest=sync;
            if(common==1||cold<active)active=cold;
            if(g==group){f[18]=rate(d.replies);f[19]=rate(v.lag(d.answer,when));}
        }
        f[7]=rate(common);f[8]=rate(own);f[9]=rate(answers);
        f[10]=rate(v.lag(last_s,when));f[11]=rate(v.lag(last_c,when));
        f[12]=rate(smallest);f[13]=rate(dot);f[14]=rate(overlap);
        f[15]=rate(rare);f[16]=rate(closest);f[17]=rate(active);
        const auto& q=peer[c];
        I together=0,match=-1;
        for(I i=0;i<std::min(q.n,Peer::limit);++i){
            I e=q.at(i),b=other(c,e);
            if(met[b]==turn){++together;match=std::max(match,std::min(met_age[b],e));}
            ++v.stats[7];
        }
        f[20]=rate(together);f[21]=rate(v.lag(match,when));
        f[22]=code(met[c]==turn);
        f[23]=rate(topics[source].size());
    }
};
}
