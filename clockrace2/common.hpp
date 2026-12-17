#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unistd.h>
#include <vector>

namespace route {
using I=int32_t;
using L=int64_t;
using B=uint8_t;
using K=uint64_t;
constexpr I F=24;
constexpr L DAY=86400;
inline B code(double y){return B(std::clamp(std::round(y*16.),0.,255.));}
inline B rate(double raw){return code(std::log1p(std::max(0.,raw)));}
inline K key(I a,I b){return (K(uint32_t(a))<<32)|uint32_t(b);}
inline L cyclic(L x,L p){x=std::abs(x)%p;return std::min(x,p-x);}
struct View{
    I n,length;
    const I *s,*d;
    const L *t;
    const int16_t *r;
    const double *amount;
    L *stats;
    L lag(I index,L now)const{return index<0?0:now-t[index];}
};
struct Trace{
    I count=0,last=-1,previous=-1;
    float short_mass=0,long_mass=0;
    void add(I e,const View& v,double fast=3600.,double slow=86400.){
        auto age=last<0?0:v.t[e]-v.t[last];
        short_mass=1+short_mass*std::exp(float(-age/fast));
        long_mass=1+long_mass*std::exp(float(-age/slow));
        ++count;previous=last;last=e;
    }
};
struct Hasher{
    size_t operator()(K v)const{
        v=(v^(v>>30))*UINT64_C(0xbf58476d1ce4e5b9);
        v=(v^(v>>27))*UINT64_C(0x94d049bb133111eb);
        return v^(v>>31);
    }
};
template<class T> using Table=std::unordered_map<K,T,Hasher>;
template<class T> const T& get(const Table<T>& t,K k){
    const static T zero{};
    const auto it=t.find(k);
    return it==t.end()?zero:it->second;
}
}
