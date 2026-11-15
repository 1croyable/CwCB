#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <math.h>
#endif

#ifndef RAYBIND_REV_INTERVAL
#define RAYBIND_REV_INTERVAL 0
#endif
#ifndef RAYBIND_LANES
#define RAYBIND_LANES 32
#endif
#ifndef RAYBIND_PIPE_TILE
#define RAYBIND_PIPE_TILE 0
#endif

constexpr int CACHE_FIELDS = 8;
enum { VLEN=64/RAYBIND_LANES };
struct V { float v[VLEN]; };
__device__ __forceinline__ unsigned group_mask(){return (0xffffffffu>>(32-RAYBIND_LANES))<<((threadIdx.x&31)&~(RAYBIND_LANES-1));}
__device__ __forceinline__ V operator+(V x,V y){V r;
    #pragma unroll
    for(int i=0;i<VLEN;++i)r.v[i]=x.v[i]+y.v[i];return r;}
__device__ __forceinline__ V operator-(V x,V y){V r;
    #pragma unroll
    for(int i=0;i<VLEN;++i)r.v[i]=x.v[i]-y.v[i];return r;}
__device__ __forceinline__ V operator*(float s,V x){V r;
    #pragma unroll
    for(int i=0;i<VLEN;++i)r.v[i]=s*x.v[i];return r;}
__device__ __forceinline__ V operator*(V x,float s){return s*x;}
__device__ __forceinline__ V operator/(V x,float s){return (1.f/s)*x;}
__device__ __forceinline__ float sum_warp(float x){
    #pragma unroll
    for(int k=RAYBIND_LANES/2;k;k>>=1)x+=__shfl_xor_sync(group_mask(),x,k,RAYBIND_LANES);
    return x;
}

__device__ __forceinline__ float dot_local(V x,V y){float partial[VLEN/2];
    #pragma unroll
    for(int i=0;i<VLEN/2;++i)partial[i]=fmaf(x.v[2*i],y.v[2*i],x.v[2*i+1]*y.v[2*i+1]);
    #pragma unroll
    for(int stride=VLEN/4;stride>0;stride>>=1){
        #pragma unroll
        for(int i=0;i<stride;++i)partial[i]+=partial[i+stride];
    }
    return partial[0];}
__device__ __forceinline__ float dot(V x,V y){return sum_warp(dot_local(x,y));}
// Joint Gram evaluation removes a normalization dependency between reductions.
// Near cancellation, retain the explicit vector norm to avoid subtractive loss.
__device__ __forceinline__ V unit_or(V x,V fallback){float n=sqrtf(dot(x,x));return n>1e-7f?(1.f/fmaxf(n,1e-7f))*x:fallback;}
__device__ __forceinline__ V load_v(const float *x,int off,int stride=1){V r;
    #pragma unroll
    for(int i=0;i<VLEN;++i)r.v[i]=x[(off+i*RAYBIND_LANES)*stride];return r;}
__device__ __forceinline__ void store_v(float *x,int off,V v,int stride=1){
    #pragma unroll
    for(int i=0;i<VLEN;++i)x[(off+i*RAYBIND_LANES)*stride]=v.v[i];}

__device__ __forceinline__ V address_v(const float *x,int ti,int lane){V r;
    #pragma unroll
    for(int i=0;i<VLEN;++i)r.v[i]=x[ti*8+(lane+i*RAYBIND_LANES)/8];return r;}

__device__ __forceinline__ void store_checkpoint(float *sm,float *sh,int off,int lane,V m,V h0,V h1){
    store_v(sm,off,m);store_v(sh,off,h0,2);store_v(sh+1,off,h1,2);
}

__device__ __forceinline__ void load_checkpoint(const float *sm,const float *sh,int off,int lane,V &m,V &h0,V &h1){
    m=load_v(sm,off);h0=load_v(sh,off,2);h1=load_v(sh+1,off,2);
}

__device__ __forceinline__ float previous_code(const float *pc,const float *ck,int bh,int t,int T,int C,int d,int binding){
    #if RAYBIND_SHIFT_CODE
    return t==0?pc[(bh*C+d)*8+binding]:ck[((bh*T+t-1)*C+d)*8+binding];
    #else
    return pc[((bh*T+t)*C+d)*8+binding];
    #endif
}

template<class D> struct Math;
template<> struct Math<float>{
    __device__ static float ex(float x){return expf(x);}
    __device__ static float em(float x){return expm1f(x);}
    __device__ static float sn(float x){return sinf(x);}
    __device__ static float cs(float x){return cosf(x);}
    __device__ static float sq(float x){return sqrtf(x);}
    __device__ static float ab(float x){return fabsf(x);}
    __device__ static float fm(float x,float y,float z){return fmaf(x,y,z);}
};
template<> struct Math<double>{
    __device__ static double ex(double x){return exp(x);}
    __device__ static double em(double x){return expm1(x);}
    __device__ static double sn(double x){return sin(x);}
    __device__ static double cs(double x){return cos(x);}
    __device__ static double sq(double x){return sqrt(x);}
    __device__ static double ab(double x){return fabs(x);}
    __device__ static double fm(double x,double y,double z){return fma(x,y,z);}
};

template<class D> __device__ __forceinline__ D scalar_phi(D x,bool fp32){
    if(Math<D>::ab(x)<D(fp32?.25:.001))
        return D(1)+x*(D(.5)+x*(D(1./6)+x*(D(1./24)+x*(D(1./120)+x*(D(1./720)+x*D(1./5040))))));
    return Math<D>::em(x)/x;
}

template<class D> __device__ __forceinline__ void moments(D mu,D *out,bool fp32){
    const double inv[16]={1.,1.,.5,1./6,1./24,1./120,1./720,1./5040,
        1./40320,1./362880,1./3628800,1./39916800,1./479001600,
        1./6227020800,1./87178291200,1./1307674368000};
    #pragma unroll
    for(int j=0;j<8;++j)out[j]=D(0);
    if(fp32){
        int count=Math<D>::ab(mu)<D(.25)?8:16;
        #pragma unroll
        for(int n=15;n>=0;--n){
            if(n<count){
                #pragma unroll
                for(int j=0;j<8;++j)out[j]=Math<D>::fm(mu,out[j],D(inv[n]/(n+j+1)));
            }
        }
    }else if(Math<D>::ab(mu)<D(2)){
        D term=D(1);
        #pragma unroll
        for(int j=0;j<8;++j)out[j]=D(1)/D(j+1);
        #pragma unroll
        for(int n=1;n<24;++n){
            term=term*mu/D(n);
            #pragma unroll
            for(int j=0;j<8;++j)out[j]+=term/D(n+j+1);
        }
    }else{
        D ex=Math<D>::ex(mu);out[0]=Math<D>::em(mu)/mu;
        #pragma unroll
        for(int j=1;j<8;++j)out[j]=(ex-D(j)*out[j-1])/mu;
    }
}

// Cayley-Hamilton evaluation of phi_1(mu I+C), C^2=disc I. For every
// polynomial, da/ddisc = .5 db/dmu; only five scalar recurrences are needed
// for a,b and all first derivatives. This is a numerical evaluation change.
// Cayley-Hamilton in the unshifted generator A: A^2=2*mu*A-det*I.
// The identical degree-K phi polynomial needs two FMAs per Horner step,
// rather than multiplying a general pair in the centered basis.
template<class D,int K,bool GRAD> __device__ __forceinline__ void pair_poly(
    D mu,D disc,D &a,D &b,D &am,D &bm,D &ad,D &bd){
    const double inv[18]={1.,1.,.5,1./6,1./24,1./120,1./720,1./5040,
        1./40320,1./362880,1./3628800,1./39916800,1./479001600,
        1./6227020800,1./87178291200,1./1307674368000,1./20922789888000,1./355687428096000};
    a=b=am=bm=ad=bd=D(0);
    #pragma unroll
    for(int n=K;n>=0;--n){
        D an=Math<D>::fm(mu,a,Math<D>::fm(disc,b,D(inv[n+1])));
        D bn=Math<D>::fm(mu,b,a);
        if(GRAD){
            D amn=Math<D>::fm(mu,am,Math<D>::fm(disc,bm,a));
            D bmn=Math<D>::fm(mu,bm,am+b);
            bd=Math<D>::fm(mu,bd,D(.5)*bm);am=amn;bm=bmn;
        }
        a=an;b=bn;
    }
    ad=D(.5)*bm;
}

// The same degree-12 polynomial, grouped in powers of A^4 for A=mu I+C,
// C^2=disc I. This reduces the serial dependency depth without truncation.
template<class D,bool GRAD> __device__ __forceinline__ void pair_fast(
    D mu,D disc,D &a,D &b,D &am,D &bm,D &ad,D &bd){
    if(Math<D>::ab(mu)<D(.25))pair_poly<D,8,GRAD>(mu,disc,a,b,am,bm,ad,bd);
    else pair_poly<D,16,GRAD>(mu,disc,a,b,am,bm,ad,bd);
}

// phi_1(A) = N(A) / Q(A), from the diagonal [5/5] exponential Pade
// approximant after analytically cancelling A. No inverse of A is taken.
// A^2=tau*A-det*I reduces both polynomials and the solve to scalar pairs.
template<class D> __device__ __forceinline__ void source(float mu0,float disc0,float k0,float qq0,float wq0,bool fp32,float &sw,float &sq){
    D mu=D(mu0),disc=D(disc0),a,b;
    if(fp32 && fabsf(mu0)+sqrtf(fabsf(disc0))<=1.f){
        D am,bm,ad,bd;pair_poly<D,12,false>(mu,disc,a,b,am,bm,ad,bd);
    }else
    if(Math<D>::ab(disc)<D(fp32?.01:1e-5)){
        if(fp32){D am,bm,ad,bd;pair_fast<D,false>(mu,disc,a,b,am,bm,ad,bd);}else{
        D v[8];moments(mu,v,fp32);D ds=disc*disc;
        a=v[0]+disc*v[2]*D(.5)+ds*v[4]/D(24)+ds*disc*v[6]/D(720);
        b=v[1]+disc*v[3]/D(6)+ds*v[5]/D(120)+ds*disc*v[7]/D(5040);
        }
    }else if(disc>=D(0)){
        D r=Math<D>::sq(disc),p=scalar_phi(mu+r,fp32),m=scalar_phi(mu-r,fp32);
        a=(p+m)*D(.5);b=(p-m)/(D(2)*r);
    }else{
        D omega=Math<D>::sq(-disc),s=Math<D>::sn(omega),c=Math<D>::cs(omega),e=Math<D>::ex(mu);
        D half=Math<D>::sn(omega*D(.5));
        D diff=Math<D>::em(mu)*c-D(2)*half*half;
        D den=mu*mu+omega*omega;
        a=(mu*diff+omega*e*s)/den;b=(mu*e*s/omega-diff)/den;
    }
    D k=D(k0),qq=D(qq0),wq=D(wq0);
    sw=float(-k*b*qq);sq=float(k*(a+b*(wq-D(.5)*k*qq)));
}

extern "C" __global__ void raybind_forward64(
    const float *M,const float *H,const float *A,const float *CK,
    const float *PA,const float *PC,const float *RA,const float *CQ,
    const float *P,const float *P0,const float *PN,
    const float *KAPPA,
    const float *ALPHA,const float *BETA,const float *NU,const float *THETA,
    const float *LABEL,const float *LQUERY,const float *GAIN,
    float *Y,float *MF,float *HF,float *SM,float *SH,float *CACHE,float *FLAGS,
    int BH,int HEADS,int T,int C,int STORE,float EPS,int PREPARED,int REV_BI){
    #if RAYBIND_REVERSE_BUILD
    REV_BI=RAYBIND_REV_INTERVAL;STORE=0;PREPARED=1;
    #else
    REV_BI=0;
    #endif
    int lane=threadIdx.x&(RAYBIND_LANES-1);
    int channel=(blockIdx.x*blockDim.x+threadIdx.x)/RAYBIND_LANES;
    if(channel>=BH*C)return;
    int bh=channel/C,d=channel%C;
    int off=channel*64+lane;
    V m=load_v(M,off),h0=load_v(H,off,2),h1=load_v(H+1,off,2);
    float gain=tanhf(GAIN[bh%HEADS]);
    float amp_m=1.f,amp_h=1.f,amp_cross=0.f;
    int checkpoints=REV_BI?(T+REV_BI-1)/REV_BI:0;
    for(int t=0;t<T;++t){
        int ti=bh*T+t,seq=(ti*C+d)*64+lane;
        if(STORE==1){store_v(SM,seq,m);store_v(SH,seq,h0,2);store_v(SH+1,seq,h1,2);}
        if(REV_BI&&t%REV_BI==0){
            int co=((bh*(checkpoints+1)+t/REV_BI)*C+d)*64+lane;
            store_checkpoint(SM,SH,co,lane,m,h0,h1);
            amp_m=amp_h=1.f;amp_cross=0.f;
        }
        int binding=lane&7;
        float code=CK[(ti*C+d)*8+binding];
        float oldcode=previous_code(PC,CK,bh,t,T,C,d,binding);
        V q=code*address_v(A,ti,lane);
        V previous=oldcode*address_v(PA,ti,lane);
        V p0;
        if(PREPARED)p0=load_v(P0,seq);
        else{
            V raw0=previous;
            #pragma unroll
            for(int b=0;b<8;++b){float c=CK[(ti*C+d)*8+b];
                #pragma unroll
                for(int i=0;i<VLEN;++i)raw0.v[i]=fmaf(P[(ti*64+lane+i*RAYBIND_LANES)*8+b],c,raw0.v[i]);}
            p0=unit_or(raw0,previous);
        }
        float rc=CQ[(ti*C+d)*8+binding];
        V r=rc*address_v(RA,ti,lane);
        float alpha=ALPHA[ti],beta=BETA[ti],nu=NU[ti*C+d],theta=THETA[ti];
        float l0=LABEL[ti*2],l1=LABEL[ti*2+1],q0=LQUERY[ti*2],q1=LQUERY[ti*2+1];
        V signal=q0*h0+q1*h1;
        float signal2=dot(signal,signal)+EPS*EPS,den=sqrtf(signal2);
        V z=(1.f/den)*signal,raw=p0+gain*z;float pn=sqrtf(dot(raw,raw));
        V editor=pn>1e-7f?raw/fmaxf(pn,1e-7f):p0,w=theta*editor;
        float ww,wq=dot(w,q),qq;
        ww=dot(w,w);qq=dot(q,q);
        float det=ww*qq-wq*wq;
        float sw=0.f,sq=0.f,first=0.f,second=0.f;
        if(lane==0){
            float k=PREPARED?KAPPA[ti]:-log1pf(-fminf(beta,1.f-1.1920928955078125e-7f));
            float mu=-.5f*k*qq,disc=mu*mu-det;
            bool fast=beta<.95f&&beta>=0.f&&fabsf(theta)<8.f&&qq<=1.01f;
            if(fast)source<float>(mu,disc,k,qq,wq,true,sw,sq);
            else source<double>(mu,disc,k,qq,wq,false,sw,sq);
            float x=fmaxf(det,1e-24f);
            if(x<1e-3f){first=1.f+x*(-1.f/6+x*(1.f/120+x*(-1.f/5040+x/362880)));
                second=.5f+x*(-1.f/24+x*(1.f/720+x*(-1.f/40320+x/3628800)));}
            else{float omega=sqrtf(x),half=sinf(.5f*omega)/(.5f*omega);first=sinf(omega)/omega;second=.5f*half*half;}
        }
        sw=__shfl_sync(group_mask(),sw,0,RAYBIND_LANES);sq=__shfl_sync(group_mask(),sq,0,RAYBIND_LANES);
        float qm=dot(q,m);
        first=__shfl_sync(group_mask(),first,0,RAYBIND_LANES);second=__shfl_sync(group_mask(),second,0,RAYBIND_LANES);
        float wm=dot(w,m);
        float r0=-second*qq*wm+(-first+second*wq)*qm,r1=(first+second*wq)*wm-second*ww*qm;
        float rq=dot(r,q),rw=dot(r,w);
        float out=dot(r,m)+rw*r0+rq*r1;
        if(lane==0)Y[ti*C+d]=out;
        V xi=sw*w+sq*q;
        if(REV_BI){
            float ca=sw*theta*(pn>1e-7f?1.f/pn:1.f),cc=pn>1e-7f?ca*gain/den:0.f;
            xi=ca*p0+sq*q+cc*signal;
            if(lane==0){
                int ci=(ti*C+d)*CACHE_FIELDS;CACHE[ci]=ca;CACHE[ci+1]=sq;CACHE[ci+2]=cc;
                CACHE[ci+3]=ww;CACHE[ci+4]=wq;CACHE[ci+5]=qq;CACHE[ci+6]=den;CACHE[ci+7]=pn;
                float tau=alpha+cc*(q0*l0+q1*l1);
                float denom=1.f-beta*qq;
                float inv_a=1.f/fmaxf(fabsf(alpha),1e-30f);
                float local_m=inv_a*fmaxf(1.f,1.f/fmaxf(fabsf(denom),1e-30f));
                float local_h=inv_a*(1.f+fabsf(cc)*sqrtf((q0*q0+q1*q1)*(l0*l0+l1*l1))/fmaxf(fabsf(tau),1e-30f));
                amp_cross=amp_m*local_m*fabsf(nu*cc)*sqrtf(q0*q0+q1*q1)*local_h+amp_cross*local_h;
                amp_m*=local_m;amp_h*=local_h;
                if((t+1)%REV_BI==0||t==T-1)
                    FLAGS[(bh*checkpoints+t/REV_BI)*C+d]=(amp_m+amp_cross<=64.f&&amp_h<=64.f)?0.f:1.f;
            }
        }
        m=alpha*m+(-alpha*beta*qm)*q+nu*xi;
        h0=alpha*h0+l0*xi;h1=alpha*h1+l1*xi;
    }
    if(REV_BI){
        int co=((bh*(checkpoints+1)+checkpoints)*C+d)*64+lane;
        store_checkpoint(SM,SH,co,lane,m,h0,h1);
    }
    store_v(MF,off,m);store_v(HF,off,h0,2);store_v(HF+1,off,h1,2);
}

// H is independent of M. Two specialized warps advance the two original
// recurrences concurrently, exchanging bounded tiles in shared memory.
// No full H trajectory or global-memory control tape is introduced.
#if RAYBIND_PIPE_TILE>0 && RAYBIND_LANES==32
__device__ __forceinline__ unsigned pipe_address(const unsigned *p){
    unsigned long long address;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(p));
    return unsigned(address);
}
__device__ __forceinline__ unsigned pipe_acquire(const unsigned *p){
    unsigned value,address=pipe_address(p);
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(value) : "r"(address) : "memory");
    return value;
}
__device__ __forceinline__ void pipe_release(unsigned *p,unsigned value){
    unsigned address=pipe_address(p);
    asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(address),"r"(value) : "memory");
}
__device__ __forceinline__ void pipe_wait(unsigned *p,unsigned wanted,int lane){
    if(lane==0){
        unsigned attempts=0;
        while(pipe_acquire(p)!=wanted){
            // Bound a protocol failure rather than leaving a spinning GPU.
            if(++attempts==1000000u)asm volatile("trap;");
            __nanosleep(32);
        }
    }
    __syncwarp();
}

extern "C" __global__ void raybind_forward_pipeline(
    const float *M,const float *H,const float *A,const float *CK,const float *RA,const float *CQ,
    const float *P0,const float *KAPPA,const float *ALPHA,const float *BETA,const float *NU,
    const float *THETA,const float *LABEL,const float *LQUERY,const float *GAIN,
    float *Y,float *MF,float *HF,int HEADS,int T,int C,float EPS){
    enum { STAT=192, WORDS=200 };
    __shared__ float buffers[2][RAYBIND_PIPE_TILE][WORDS];
    __shared__ unsigned sequence[2];
    if(threadIdx.x<2)sequence[threadIdx.x]=0;
    __syncthreads();
    int channel=blockIdx.x,bh=channel/C,d=channel%C,lane=threadIdx.x&31;
    int offset=channel*64+lane;
    int tiles=(T-1)/RAYBIND_PIPE_TILE+1;
    if(threadIdx.x<32){
        V h0=load_v(H,offset,2),h1=load_v(H+1,offset,2);
        float gain=tanhf(GAIN[bh%HEADS]);
        for(int tile=0;tile<tiles;++tile){
            int slot=tile&1;unsigned epoch=2u*unsigned(tile/2);
            pipe_wait(sequence+slot,epoch,lane);
            int start=tile*RAYBIND_PIPE_TILE,stop=min(start+RAYBIND_PIPE_TILE,T);
            for(int t=start;t<stop;++t){
                int ti=bh*T+t,seq=(ti*C+d)*64+lane;
                float code=CK[(ti*C+d)*8+(lane&7)];
                V q=code*address_v(A,ti,lane),p0=load_v(P0,seq);
                float alpha=ALPHA[ti],beta=BETA[ti],nu=NU[ti*C+d],theta=THETA[ti];
                float l0=LABEL[ti*2],l1=LABEL[ti*2+1],q0=LQUERY[ti*2],q1=LQUERY[ti*2+1];
                V signal=q0*h0+q1*h1;
                float signal2=dot(signal,signal)+EPS*EPS,den=sqrtf(signal2);
                V z=(1.f/den)*signal,raw=p0+gain*z;float pn=sqrtf(dot(raw,raw));
                V editor=pn>1e-7f?raw/fmaxf(pn,1e-7f):p0,w=theta*editor;
                float ww=dot(w,w),wq=dot(w,q),qq=dot(q,q);
                float det=ww*qq-wq*wq,sw=0.f,sq=0.f;
                if(lane==0){
                    float k=KAPPA[ti],mu=-.5f*k*qq,disc=mu*mu-det;
                    bool fast=beta<.95f&&beta>=0.f&&fabsf(theta)<8.f&&qq<=1.01f;
                    if(fast)source<float>(mu,disc,k,qq,wq,true,sw,sq);
                    else source<double>(mu,disc,k,qq,wq,false,sw,sq);
                }
                sw=__shfl_sync(0xffffffffu,sw,0);sq=__shfl_sync(0xffffffffu,sq,0);
                V xi=sw*w+sq*q;
                float *packet=buffers[slot][t-start];store_v(packet,lane,w);
                store_v(packet+64,lane,q);
                store_v(packet+128,lane,xi);
                if(lane==0){packet[STAT]=alpha;packet[STAT+1]=beta;packet[STAT+2]=nu;
                    packet[STAT+3]=ww;packet[STAT+4]=qq;packet[STAT+5]=wq;packet[STAT+6]=det;}
                h0=alpha*h0+l0*xi;h1=alpha*h1+l1*xi;
            }
            __syncwarp();if(lane==0)pipe_release(sequence+slot,epoch+1u);
        }
        store_v(HF,offset,h0,2);store_v(HF+1,offset,h1,2);
    }else{
        V m=load_v(M,offset);
        for(int tile=0;tile<tiles;++tile){
            int slot=tile&1;unsigned epoch=2u*unsigned(tile/2);
            pipe_wait(sequence+slot,epoch+1u,lane);
            int start=tile*RAYBIND_PIPE_TILE,stop=min(start+RAYBIND_PIPE_TILE,T);
            for(int t=start;t<stop;++t){
                int ti=bh*T+t;
                const float *packet=buffers[slot][t-start];
                V w=load_v(packet,lane),q=load_v(packet+64,lane);
                float alpha=packet[STAT],beta=packet[STAT+1],nu=packet[STAT+2],ww=packet[STAT+3],qq=packet[STAT+4],wq=packet[STAT+5];
                float qm=dot(q,m);
                float det=packet[STAT+6],first=0.f,second=0.f;
                if(lane==0){float x=fmaxf(det,1e-24f);
                    if(x<1e-3f){first=1.f+x*(-1.f/6+x*(1.f/120+x*(-1.f/5040+x/362880)));
                        second=.5f+x*(-1.f/24+x*(1.f/720+x*(-1.f/40320+x/3628800)));}
                    else{float omega=sqrtf(x),half=sinf(.5f*omega)/(.5f*omega);first=sinf(omega)/omega;second=.5f*half*half;}}
                first=__shfl_sync(0xffffffffu,first,0);second=__shfl_sync(0xffffffffu,second,0);
                float rc=CQ[(ti*C+d)*8+(lane&7)];V r=rc*address_v(RA,ti,lane);
                float wm=dot(w,m);
                float r0=-second*qq*wm+(-first+second*wq)*qm,r1=(first+second*wq)*wm-second*ww*qm;
                float rq=dot(r,q),rw=dot(r,w),out=dot(r,m)+rw*r0+rq*r1;
                if(lane==0)Y[ti*C+d]=out;
                V xi=load_v(packet+128,lane);m=alpha*m+(-alpha*beta*qm)*q+nu*xi;
            }
            __syncwarp();if(lane==0)pipe_release(sequence+slot,epoch+2u);
        }
        store_v(MF,offset,m);
    }
}
#endif

struct SourceVJP {float sw,sq,gb,gww,gqq,gwq;};
template<class D> __device__ __forceinline__ SourceVJP source_vjp(
    float ww0,float wq0,float qq0,float k0,float mu0,float disc0,float beta,
    float gsw0,float gsq0,bool fp32){
    D mu=D(mu0),disc=D(disc0),a,b,am,bm,ad,bd;
    if(fp32 && fabsf(mu0)+sqrtf(fabsf(disc0))<=1.f){
        pair_poly<D,12,true>(mu,disc,a,b,am,bm,ad,bd);
    }else
    if(Math<D>::ab(disc)<D(fp32?.01:1e-5)){
        if(fp32)pair_fast<D,true>(mu,disc,a,b,am,bm,ad,bd);else{
        D v[8];moments(mu,v,fp32);D ds=disc*disc;
        a=v[0]+disc*v[2]*D(.5)+ds*v[4]/D(24)+ds*disc*v[6]/D(720);
        b=v[1]+disc*v[3]/D(6)+ds*v[5]/D(120)+ds*disc*v[7]/D(5040);
        am=v[1]+disc*v[3]*D(.5)+ds*v[5]/D(24)+ds*disc*v[7]/D(720);
        bm=v[2]+disc*v[4]/D(6)+ds*v[6]/D(120);
        ad=v[2]*D(.5)+disc*v[4]/D(12)+ds*v[6]/D(240);
        bd=v[3]/D(6)+disc*v[5]/D(60)+ds*v[7]/D(1680);
        }
    }else if(disc>=D(0)){
        D r=Math<D>::sq(disc),xp=mu+r,xm=mu-r;
        D p=scalar_phi(xp,fp32),m=scalar_phi(xm,fp32),dp,dm;
        if(Math<D>::ab(xp)<D(fp32?.25:.001))
            dp=D(.5)+xp*(D(1./3)+xp*(D(1./8)+xp*(D(1./30)+xp*(D(1./144)+xp/D(840)))));
        else dp=(Math<D>::ex(xp)-p)/xp;
        if(Math<D>::ab(xm)<D(fp32?.25:.001))
            dm=D(.5)+xm*(D(1./3)+xm*(D(1./8)+xm*(D(1./30)+xm*(D(1./144)+xm/D(840)))));
        else dm=(Math<D>::ex(xm)-m)/xm;
        a=(p+m)*D(.5);b=(p-m)/(D(2)*r);
        am=(dp+dm)*D(.5);bm=(dp-dm)/(D(2)*r);
        ad=bm*D(.5);bd=(am-b)/(D(2)*disc);
    }else{
        D omega=Math<D>::sq(-disc),s=Math<D>::sn(omega),c=Math<D>::cs(omega),e=Math<D>::ex(mu);
        D half=Math<D>::sn(omega*D(.5));
        D diff=Math<D>::em(mu)*c-D(2)*half*half,den=mu*mu+omega*omega;
        a=(mu*diff+omega*e*s)/den;b=(mu*e*s/omega-diff)/den;
        am=(mu*(e*c-a)+omega*(e*s-omega*b))/den;
        bm=(mu*(e*s/omega-b)-(e*c-a))/den;
        ad=bm*D(.5);bd=(am-b)/(D(2)*disc);
    }
    D k=D(k0),qq=D(qq0),wq=D(wq0),local=wq-D(.5)*k*qq;
    D gsw=D(gsw0),gsq=D(gsq0);
    D gk=-gsw*b*qq+gsq*(a+b*local),gbb=-gsw*k*qq+gsq*k*local;
    D gqq=-gsw*k*b,gaa=gsq*k,gwq=gsq*k*b;
    D gmu=gwq+gaa*am+gbb*bm,gd=gaa*ad+gbb*bd;
    gmu+=D(2)*mu*gd;
    D gww=-qq*gd;gqq-=D(ww0)*gd;gwq+=D(2)*wq*gd;
    gk-=D(.5)*qq*gmu;gqq-=D(.5)*k*gmu;
    const float edge=1.f-1.1920928955078125e-7f;
    return {float(-k*b*qq),float(k*(a+b*local)),
        beta<=edge?float(gk/Math<D>::ab(D(fmaxf(1.f-beta,1.1920928955078125e-7f)))):0.f,
        float(gww),float(gqq),float(gwq)};
}

__device__ __forceinline__ void rotation_vjp(float det,float &first,float &second,float &df,float &ds){
    float x=fmaxf(det,1e-24f);
    if(x<1e-3f){
        first=1.f+x*(-1.f/6+x*(1.f/120+x*(-1.f/5040+x/362880)));
        second=.5f+x*(-1.f/24+x*(1.f/720+x*(-1.f/40320+x/3628800)));
        df=-1.f/6+x*(1.f/60+x*(-1.f/1680+x/90720));
        ds=-1.f/24+x*(1.f/360+x*(-1.f/13440+x/907200));
    }else{
        float omega=sqrtf(x),half=sinf(.5f*omega)/(.5f*omega);
        first=sinf(omega)/omega;second=.5f*half*half;
        df=(cosf(omega)-first)/(2.f*x);ds=(.5f*first-second)/x;
    }
}

__device__ __forceinline__ float sum_binding(float x){
    x+=__shfl_xor_sync(group_mask(),x,4,RAYBIND_LANES);x+=__shfl_xor_sync(group_mask(),x,2,RAYBIND_LANES);x+=__shfl_xor_sync(group_mask(),x,1,RAYBIND_LANES);return x;
}
__device__ __forceinline__ float sum_rays(float x){
    #pragma unroll
    for(int k=RAYBIND_LANES/2;k>=8;k>>=1)x+=__shfl_xor_sync(group_mask(),x,k,RAYBIND_LANES);return x;
}

// A rejected inverse uses the exact saved scalar controls and a short forward
// replay. This also supports alpha=0 and singular/ill-conditioned H/M updates.
__device__ __noinline__ void replay_coefficients(V &m,V &h0,V &h1,int start,int stop,
    int bh,int d,int C,int T,int lane,const float *A,const float *CK,const float *P0,
    const float *ALPHA,const float *BETA,const float *NU,const float *LABEL,const float *LQUERY,const float *CACHE){
    int binding=lane&7;
    for(int s=start;s<stop;++s){
        int ti=bh*T+s,seq=(ti*C+d)*64+lane,ci=(ti*C+d)*CACHE_FIELDS;
        float code=CK[(ti*C+d)*8+binding];V q=code*address_v(A,ti,lane);
        V p0=load_v(P0,seq),sig=LQUERY[ti*2]*h0+LQUERY[ti*2+1]*h1;
        V xi=CACHE[ci]*p0+CACHE[ci+1]*q+CACHE[ci+2]*sig;
        float alpha=ALPHA[ti],beta=BETA[ti],nu=NU[ti*C+d];
        m=alpha*m+(-alpha*beta*dot(q,m))*q+nu*xi;
        h0=alpha*h0+LABEL[ti*2]*xi;h1=alpha*h1+LABEL[ti*2+1]*xi;
    }
}

extern "C" __global__ void raybind_backward64(
    const float *SM,const float *SH,const float *A,const float *CK,
    const float *PA,const float *PC,const float *RA,const float *CQ,const float *P,const float *P0,const float *PN,const float *KAPPA,
    const float *ALPHA,const float *BETA,const float *NU,const float *THETA,
    const float *LABEL,const float *LQUERY,const float *GAIN,
    const float *GY,const float *GM,const float *GH,
    float *GMI,float *GHI,float *GA,float *GCK,float *GPA,float *GPC,float *GRA,float *GCQ,float *GP,
    float *GALPHA,float *GBETA,float *GNU,float *GTHETA,float *GLABEL,float *GLQUERY,float *GGAIN,float *GRAW,
    const float *CACHE,const float *FLAGS,float *HEADTMP,float *REPLAY,
    int BH,int HEADS,int T,int C,float EPS,int PREPARED,int REV_BI){
    #if RAYBIND_REVERSE_BUILD
    REV_BI=RAYBIND_REV_INTERVAL;PREPARED=1;
    #else
    REV_BI=0;
    #endif
    int lane=threadIdx.x&(RAYBIND_LANES-1),channel=(blockIdx.x*blockDim.x+threadIdx.x)/RAYBIND_LANES;
    int checkpoints=REV_BI?(T+REV_BI-1)/REV_BI:0;
    int local_block=0;
    if(channel>=BH*C)return;
    int bh=channel/C,d=channel%C,off=channel*64+lane,binding=lane&7,ray=lane>>3;
    V gm=load_v(GM,off),gh0=load_v(GH,off,2),gh1=load_v(GH+1,off,2);
    int start=0,stop=T;
    float gain=tanhf(GAIN[bh%HEADS]),ggain=0.f,future_code_gradient=0.f;
    V current_m={0,0},current_h0={0,0},current_h1={0,0};
    for(int t=stop-1;t>=start;--t){
        int ti=bh*T+t,seq=(ti*C+d)*64+lane;
        V m,h0,h1;
        if(!REV_BI){m=load_v(SM,seq);h0=load_v(SH,seq,2);h1=load_v(SH+1,seq,2);}
        else if(t==T-1||(t+1)%REV_BI==0){
            int co=((bh*(checkpoints+1)+t/REV_BI+1)*C+d)*64+lane;
            load_checkpoint(SM,SH,co,lane,current_m,current_h0,current_h1);
        }
        float code=CK[(ti*C+d)*8+binding],oldcode=previous_code(PC,CK,bh,t,T,C,d,binding);
        V aa=address_v(A,ti,lane),paa=address_v(PA,ti,lane);
        V q=code*aa,previous=oldcode*paa,p0;float norm0;
        if(PREPARED){p0=load_v(P0,seq);norm0=PN[ti*C+d];}
        else{
            V raw0=previous;
            #pragma unroll
            for(int b=0;b<8;++b){float c=CK[(ti*C+d)*8+b];
                #pragma unroll
                for(int i=0;i<VLEN;++i)raw0.v[i]=fmaf(P[(ti*64+lane+i*RAYBIND_LANES)*8+b],c,raw0.v[i]);}
            norm0=sqrtf(dot(raw0,raw0));p0=norm0>1e-7f?raw0/fmaxf(norm0,1e-7f):previous;
        }
        float rc=CQ[(ti*C+d)*8+binding];V rr=address_v(RA,ti,lane),r=rc*rr;
        float alpha=ALPHA[ti],beta=BETA[ti],nu=NU[ti*C+d],theta=THETA[ti];
        float l0=LABEL[ti*2],l1=LABEL[ti*2+1],q0=LQUERY[ti*2],q1=LQUERY[ti*2+1],go=GY[ti*C+d];
        if(REV_BI){
            int block=t/REV_BI;
            if(FLAGS[(bh*checkpoints+block)*C+d]!=0.f){
                #if RAYBIND_REVERSE_BUILD
                int base=(bh*C+d)*REV_BI*192;
                if(t==T-1||(t+1)%REV_BI==0){
                    int co=((bh*(checkpoints+1)+block)*C+d)*64+lane;
                    V rm,rh0,rh1;load_checkpoint(SM,SH,co,lane,rm,rh0,rh1);
                    for(int s=block*REV_BI;s<=t;++s){
                        int dest=base+(s%REV_BI)*192+lane;
                        store_v(REPLAY,dest,rm);store_v(REPLAY,dest+64,rh0);store_v(REPLAY,dest+128,rh1);
                        if(s<t)replay_coefficients(rm,rh0,rh1,s,s+1,bh,d,C,T,lane,A,CK,P0,ALPHA,BETA,NU,LABEL,LQUERY,CACHE);
                    }
                }
                int src=base+(t%REV_BI)*192+lane;
                m=load_v(REPLAY,src);h0=load_v(REPLAY,src+64);h1=load_v(REPLAY,src+128);
                #else
                int co=((bh*(checkpoints+1)+block)*C+d)*64+lane;
                load_checkpoint(SM,SH,co,lane,m,h0,h1);
                replay_coefficients(m,h0,h1,block*REV_BI,t,bh,d,C,T,lane,A,CK,P0,ALPHA,BETA,NU,LABEL,LQUERY,CACHE);
                #endif
            }else{
                int ci=(ti*C+d)*CACHE_FIELDS;float ca=CACHE[ci],cb=CACHE[ci+1],cc=CACHE[ci+2];
                V base=ca*p0+cb*q;
                float prod=q0*l0+q1*l1,tau=alpha+cc*prod;
                V sig=(q0*current_h0+q1*current_h1-prod*base)/tau;
                V xi=base+cc*sig;
                h0=(current_h0-l0*xi)/alpha;h1=(current_h1-l1*xi)/alpha;
                V retained=(current_m-nu*xi)/alpha;
                float qq_inv=CACHE[ci+5],qm_inv=dot(q,retained)/(1.f-beta*qq_inv);
                m=retained+(beta*qm_inv)*q;
            }
            current_m=m;current_h0=h0;current_h1=h1;
        }
        V signal=q0*h0+q1*h1;float den;
        if(REV_BI)den=CACHE[(ti*C+d)*CACHE_FIELDS+6];else den=sqrtf(dot(signal,signal)+EPS*EPS);
        V z=signal/den,raw=p0+gain*z;float pn;
        if(REV_BI)pn=CACHE[(ti*C+d)*CACHE_FIELDS+7];else pn=sqrtf(dot(raw,raw));
        V editor=pn>1e-7f?raw/fmaxf(pn,1e-7f):p0,w=theta*editor;
        float ww,wq,qq;
        if(REV_BI){int ci=(ti*C+d)*CACHE_FIELDS;ww=CACHE[ci+3];wq=CACHE[ci+4];qq=CACHE[ci+5];}
        else{
            ww=dot(w,w);qq=dot(q,q);
            wq=dot(w,q);
        }
        V gxi=nu*gm+l0*gh0+l1*gh1;float gsw=dot(gxi,w),gsq=dot(gxi,q);
        SourceVJP s={0,0,0,0,0,0};float first=0,second=0,df=0,ds=0;
        float det=ww*qq-wq*wq;
        if(lane==0){
            float k=PREPARED?KAPPA[ti]:-log1pf(-fminf(beta,1.f-1.1920928955078125e-7f)),mu=-.5f*k*qq,disc=mu*mu-det;
            bool fast=beta<.95f&&beta>=0.f&&fabsf(theta)<8.f&&qq<=1.01f;
            if(fast)s=source_vjp<float>(ww,wq,qq,k,mu,disc,beta,gsw,gsq,true);
            else s=source_vjp<double>(ww,wq,qq,k,mu,disc,beta,gsw,gsq,false);
            rotation_vjp(det,first,second,df,ds);
        }
        s.sw=__shfl_sync(group_mask(),s.sw,0,RAYBIND_LANES);s.sq=__shfl_sync(group_mask(),s.sq,0,RAYBIND_LANES);s.gb=__shfl_sync(group_mask(),s.gb,0,RAYBIND_LANES);
        s.gww=__shfl_sync(group_mask(),s.gww,0,RAYBIND_LANES);s.gqq=__shfl_sync(group_mask(),s.gqq,0,RAYBIND_LANES);s.gwq=__shfl_sync(group_mask(),s.gwq,0,RAYBIND_LANES);
        first=__shfl_sync(group_mask(),first,0,RAYBIND_LANES);second=__shfl_sync(group_mask(),second,0,RAYBIND_LANES);
        df=__shfl_sync(group_mask(),df,0,RAYBIND_LANES);ds=__shfl_sync(group_mask(),ds,0,RAYBIND_LANES);
        float wm,qm,rq,rw;
        wm=dot(w,m);qm=dot(q,m);rw=dot(r,w);
        rq=dot(r,q);
        float r0=-second*qq*wm+(-first+second*wq)*qm,r1=(first+second*wq)*wm-second*ww*qm;
        V xi=s.sw*w+s.sq*q;
        float gmq=dot(gm,q),galpha;
        galpha=dot(gm,m-beta*qm*q)+dot(gh0,h0)+dot(gh1,h1);
        float gbeta=-alpha*qm*gmq+s.gb,gnu=dot(gm,xi),gqm=-alpha*beta*gmq;
        float gl0=dot(gh0,xi),gl1=dot(gh1,xi);
        V gq=(-alpha*beta*qm)*gm+s.sq*gxi,gw=s.sw*gxi;
        gm=alpha*gm;gh0=alpha*gh0;gh1=alpha*gh1;
        V gr=go*(m+r0*w+r1*q);
        gm=gm+go*r;gw=gw+(go*r0)*r;gq=gq+(go*r1)*r;
        float gr0=go*rw,gr1=go*rq;
        float gsecond=gr0*(-qq*wm+wq*qm)+gr1*(wq*wm-ww*qm),gfirst=-gr0*qm+gr1*wm;
        float gqq=s.gqq-gr0*second*wm,gwm=-gr0*second*qq+gr1*(first+second*wq);
        float gwq=s.gwq+gr0*second*qm+gr1*second*wm,gww=s.gww-gr1*second*qm;
        gqm+=gr0*(-first+second*wq)-gr1*second*ww;
        float gd=det>=1e-24f?(gfirst*df+gsecond*ds):0.f;
        gww+=qq*gd;gqq+=ww*gd;gwq-=2.f*wq*gd;
        gm=gm+gwm*w+gqm*q;gw=gw+gwm*m+(2.f*gww)*w+gwq*q;gq=gq+gqm*m+(2.f*gqq)*q+gwq*w;
        float gtheta=dot(gw,editor);
        V gp=theta*gw;
        V gu=pn>1e-7f?(gp-dot(gp,editor)*editor)/fmaxf(pn,1e-7f):V{0,0};
        V gp0=pn>1e-7f?gu:gp;
        float ug=dot(gu,z),local_gain=ug*(1.f-gain*gain);ggain+=local_gain;
        V gz=gain*gu;
        V gs=(gz-dot(gz,z)*z)/den;
        float gq0=dot(gs,h0),gq1=dot(gs,h1);gh0=gh0+q0*gs;gh1=gh1+q1*gs;
        // gu is tangent to editor=(p0+gain*z)/pn; hence gu.p0=-gain*gu.z.
        // Retain the direct projection near cancellation in the raw editor.
        float pp=dot(gp0,p0);
        V graw=norm0>1e-7f?(gp0-pp*p0)/fmaxf(norm0,1e-7f):V{0,0};
        V gprevious=norm0>1e-7f?graw:gp0;
        store_v(GRAW,seq,graw);
        float gck=sum_rays(dot_local(gq,aa)),gpc=sum_rays(dot_local(gprevious,paa)),gcq=sum_rays(dot_local(gr,rr));
        if(lane<8){
            #if RAYBIND_SHIFT_CODE
            GCK[(ti*C+d)*8+binding]=gck+future_code_gradient;future_code_gradient=gpc;
            #else
            GCK[(ti*C+d)*8+binding]=gck;GPC[(ti*C+d)*8+binding]=gpc;
            #endif
            GCQ[(ti*C+d)*8+binding]=gcq;
        }
        #pragma unroll
        for(int i=0;i<VLEN;++i){
            float ga=sum_binding(gq.v[i]*code),gpa=sum_binding(gprevious.v[i]*oldcode),gra=sum_binding(gr.v[i]*rc);
            if(binding==0){int ri=(lane+i*RAYBIND_LANES)/8;
                int ho=(ti*C+d)*32;HEADTMP[ho+ri]=ga;HEADTMP[ho+8+ri]=gpa;HEADTMP[ho+16+ri]=gra;
            }
        }
        if(lane==0){int ho=(ti*C+d)*32;GNU[ti*C+d]=gnu;
            HEADTMP[ho+24]=galpha;HEADTMP[ho+25]=gbeta;HEADTMP[ho+26]=gtheta;
            HEADTMP[ho+27]=gl0;HEADTMP[ho+28]=gl1;HEADTMP[ho+29]=gq0;HEADTMP[ho+30]=gq1;
        }
    }
    store_v(GMI,off,gm);store_v(GHI,off,gh0,2);store_v(GHI+1,off,gh1,2);
    #if RAYBIND_SHIFT_CODE
    if(lane<8)GPC[(bh*C+d)*8+binding]=future_code_gradient;
    #endif
    if(lane==0)atomicAdd(GGAIN+bh%HEADS,ggain);
}
