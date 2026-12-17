#include "common.hpp"
#include <unordered_set>
using namespace route;
extern "C" int supervise(I n,I length,I q,I width,const I* s,const I* d,const L* t,const int16_t* r,
                          const L* j,const I* cand,B* mask,L* stats){
    I end=0;
    try{
        std::unordered_set<K,Hasher> success;
        for(I i=0;i<q;i++){
            const I ix=j[i];
            if(ix<0||ix>=length||(i>0&&ix<=j[i-1]))return 1;
            const size_t p=size_t(i)*width;
            if(d[ix]!=cand[p])return 2;
            if(ix>=end){
                I start=ix;
                while(start>0&&t[start-1]==t[ix])--start;
                end=ix+1;while(end<length&&t[end]==t[ix])++end;
                success.clear();
                if(end>start+1){
                    for(I k=start;k<end;k++)
                        success.insert(key(s[k]+r[k]*n,d[k]));
                }
                stats[0]++;stats[1]+=end-start;
            }
            const I src=s[ix]+r[ix]*n;
            for(I m=1;m<width;m++){
                I c=cand[p+m];
                if(c>=n||c<0||c==d[ix])return 3;
                if(success.contains(key(src,c))){
                    mask[p+m]=0;
                    ++stats[2];
                }
            }
        }
        return 0;
    } catch (const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 4;}
}
