// Persistent FP32 cuBLAS path. Only acoustic features and final HC rows cross PCIe per job.
// Included inside namespace o4 by the CUDA build.
namespace gpu {
static void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
static void blas(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error " + std::to_string(int(s)));
}
struct Buffer {
    float* ptr = nullptr;
    size_t capacity = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr) cudaFree(ptr); }
    float* get(size_t n) {
        if (n > capacity) {
            if (ptr) check(cudaFree(ptr));
            ptr = nullptr;
            capacity = 0;
            check(cudaMalloc(&ptr,n*sizeof(float)));
            capacity = n;
        }
        return ptr;
    }
};

static int blocks(int n) { return (n+255)/256; }

__global__ void widen(const __half* src, float* dst, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) dst[i] = __half2float(src[i]);
}

// Inputs are [time, channel]. Each window is convolved independently with zero padding.
__global__ void columns(const float* src, float* dst, int frames, int window,
                        int channels, int stride, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int r=i/(channels*3), channel=(i/3)%channels;
    int center=r*stride, t=center+i%3-1;
    dst[i]=(t>=0 && t<frames && t/window==center/window) ? src[t*channels+channel] : 0.f;
}

__global__ void bias_act(float* x, const float* bias, int dim, int n, bool gelu,
                         const float* pos, int window) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float z=x[i]+(bias ? bias[i%dim] : 0.f);
    if (gelu) z=.5f*z*(1.f+erff(z*.70710678118654752440f));
    x[i]=z+(pos ? pos[i%(dim*window)] : 0.f);
}

__global__ void swiglu(float* g,const float* u,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) g[i]=g[i]/(1.f+expf(-g[i]))*u[i];
}

__global__ void pool(const float* src,float* dst,int dim,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int j=i+i/dim*dim;
    if (i<n) dst[i]=(src[j]+src[j+dim])*.5f;
}

// One block per row. All lanes take the same barriers, including at the last partial tile.
template<class T> __device__ T reduce_sum(T value) {
    __shared__ T tmp[256];
    int tid=threadIdx.x;
    tmp[tid]=value;
    __syncthreads();
    for (int k=blockDim.x/2;k;k/=2) {
        if(tid<k) tmp[tid]+=tmp[tid+k];
        __syncthreads();
    }
    T result=tmp[0];
    __syncthreads();
    return result;
}
__global__ void norm(const float* x,float* out,int dim,const float* scale,
                     const float* bias,float eps) {
    x+=blockIdx.x*dim;
    out+=blockIdx.x*dim;
    double mean=0, sum=0;
    if(bias) {
        for(int i=threadIdx.x;i<dim;i+=blockDim.x) sum+=x[i];
        mean=reduce_sum(sum)/dim;
    }
    sum=0;
    for(int i=threadIdx.x;i<dim;i+=blockDim.x) {
        double v=x[i]-mean;
        sum+=v*v;
    }
    float inv=float(1./sqrt(reduce_sum(sum)/dim+eps));
    for(int i=threadIdx.x;i<dim;i+=blockDim.x)
        out[i]=bias ? float((x[i]-mean)*inv*scale[i]+bias[i]) : x[i]*inv*scale[i];
}

__global__ void rotate(float* x,int n,int heads,int dim,double theta) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int d=i%(dim/2), t=i/(heads*dim/2), j=i/(dim/2)*dim+d;
    double angle=t/pow(theta,double(2*d)/dim);
    float cs=float(cos(angle)), sn=float(sin(angle)), a=x[j], b=x[j+dim/2];
    x[j]=a*cs-b*sn;
    x[j+dim/2]=b*cs+a*sn;
}

// Transpose K once so adjacent threads read adjacent keys in the dot-product loop.
__global__ void transpose(const float* k,float* kt,int rows,int dim) {
    __shared__ float tile[32][33];
    int x=blockIdx.x*32+threadIdx.x, y=blockIdx.y*32+threadIdx.y;
    for(int j=0;j<32;j+=8)
        if(x<dim && y+j<rows) tile[threadIdx.y+j][threadIdx.x]=k[(y+j)*dim+x];
    __syncthreads();
    x=blockIdx.y*32+threadIdx.x; y=blockIdx.x*32+threadIdx.y;
    for(int j=0;j<32;j+=8)
        if(x<rows && y+j<dim) kt[(y+j)*rows+x]=tile[threadIdx.x][threadIdx.y+j];
}

// Windowed audio or causal grouped-query attention, no quadratic global score tensor.
template<int D> __global__ void attention(const float* q,const float* kt,const float* v,
        float* out,int rows,int heads,int kvheads,int window) {
    extern __shared__ float scores[];
    __shared__ float maxima[128];
    int row=blockIdx.x, head=blockIdx.y, tid=threadIdx.x;
    int lo=window ? row/window*window : 0;
    int len=window ? min(window,rows-lo) : row+1;
    int kh=head/(heads/kvheads);
    int offset=(row*heads+head)*D;
    float m=-INFINITY;
    for(int j=tid;j<len;j+=blockDim.x) {
        float s=0;
#pragma unroll 8
        for(int d=0;d<D;d++) s+=q[offset+d]*kt[(kh*D+d)*rows+lo+j];
        scores[j]=s/sqrtf(float(D));
        m=fmaxf(m,scores[j]);
    }
    maxima[tid]=m;
    __syncthreads();
    for(int k=64;k;k/=2) {
        if(tid<k) maxima[tid]=fmaxf(maxima[tid],maxima[tid+k]);
        __syncthreads();
    }
    double sum=0;
    for(int j=tid;j<len;j+=blockDim.x) {
        scores[j]=expf(scores[j]-maxima[0]);
        sum+=scores[j];
    }
    float inv=float(1./reduce_sum(sum));
    if(tid<D) {
        float s=0;
        for(int j=0;j<len;j++) s+=(scores[j]*inv)*v[((lo+j)*kvheads+kh)*D+tid];
        out[offset+tid]=s;
    }
}
__global__ void depthwise(const float* z,float* out,int n,int width,const float* w,
                          const float* b,const float* gate) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int c=i%width;
    float acc=b[c];
    if(i>=width) acc+=w[c*3]*z[i-width];
    acc+=w[c*3+1]*z[i];
    if(i+width<n) acc+=w[c*3+2]*z[i+width];
    out[i]=z[i]+acc*tanhf(gate[c]);
}

class Encoder {
    Gguf& model;
    cublasHandle_t handle{};
    std::map<std::string, Buffer> weights;
    Buffer upload, hidden, normalized, query, key, value, transposed, attended, up, gate, temp;

    const float* w(const std::string& name) {
        auto& buf=weights[name];
        if(!buf.ptr) {
            size_t n=model.numel(name);
            float* dst=buf.get(n);
            if(model.ttype(name)==1) {
                auto* src=reinterpret_cast<__half*>(upload.get((n+1)/2));
                check(cudaMemcpy(src,model.raw(name),n*2,cudaMemcpyHostToDevice));
                widen<<<blocks(n),256>>>(src,dst,n);
            } else {
                check(cudaMemcpy(dst,model.f(name).data(),n*4,cudaMemcpyHostToDevice));
                model.release_layer(name);
            }
        }
        return buf.ptr;
    }

    // y = x W^T for tower weights, x W for the bridge. beta=1 folds a residual into GEMM.
    void linear(const float* x,float* y,int rows,int in,int out,const std::string& name,
                bool bias=false,bool residual=false,bool bridge=false) {
        float one=1, beta=residual ? 1.f : 0.f;
        const float* m=w(bridge ? name : name+".weight");
        blas(cublasSgemm(handle,bridge ? CUBLAS_OP_N : CUBLAS_OP_T,CUBLAS_OP_N,
                         out,rows,in,&one,m,bridge ? out : in,x,in,&beta,y,out));
        if(bias) {
            const float* b=w(bridge ? "o4.b_base" : name+".bias");
            bias_act<<<blocks(rows*out),256>>>(y,b,out,rows*out,false,nullptr,0);
        }
    }
    void normalize(const float* x,float* y,int rows,int dim,const std::string& name,float eps,bool rms=false) {
        const float* s=w(name+".weight");
        const float* b=rms ? nullptr : w(name+".bias");
        norm<<<rows,256>>>(x,y,dim,s,b,eps);
    }

    void layers(float* x,int rows,const Cfg& c,bool text,Stages& st) {
        int dim=text ? c.h : c.d_model, heads=text ? c.n_q : c.heads_a;
        int kvheads=text ? c.n_kv : heads, hd=dim/heads, kv=kvheads*hd;
        int ffn=text ? c.ffn_t : c.ffn_a;
        float eps=text ? c.rms_eps : c.ln_eps;
        float *y=normalized.get(rows*dim), *q=query.get(rows*dim), *k=key.get(rows*kv);
        float *v=value.get(rows*kv), *kt=transposed.get(rows*kv), *a=attended.get(rows*dim);
        float *u=up.get(rows*ffn), *g=text ? gate.get(rows*ffn) : nullptr;
        for(int i=0;i<(text ? c.n_txt : c.n_layers);i++) {
            std::string p=(text ? "blk." : "a.blk.")+std::to_string(i)+".";
            normalize(x,y,rows,dim,p+(text ? "attn_norm" : "ln1"),eps,text);
            linear(y,q,rows,dim,dim,p+"attn_q",true);
            linear(y,k,rows,dim,kv,p+"attn_k",text);
            linear(y,v,rows,dim,kv,p+"attn_v",true);
            if(text) {
                rotate<<<blocks(rows*dim/2),256>>>(q,rows*dim/2,heads,hd,c.rope_theta);
                rotate<<<blocks(rows*kv/2),256>>>(k,rows*kv/2,kvheads,hd,c.rope_theta);
            }
            transpose<<<dim3((kv+31)/32,(rows+31)/32),dim3(32,8)>>>(k,kt,rows,kv);
            if(text)
                attention<128><<<dim3(rows,heads),128,rows*4>>>(q,kt,v,a,rows,heads,kvheads,0);
            else
                attention<64><<<dim3(rows,heads),128,c.n_window*4>>>(q,kt,v,a,rows,heads,kvheads,c.n_window);
            linear(a,x,rows,dim,dim,p+(text ? "attn_output" : "attn_out"),!text,true);
            normalize(x,y,rows,dim,p+(text ? "ffn_norm" : "ln2"),eps,text);
            linear(y,u,rows,dim,ffn,p+"ffn_up",!text);
            if(text) {
                linear(y,g,rows,dim,ffn,p+"ffn_gate");
                swiglu<<<blocks(rows*ffn),256>>>(g,u,rows*ffn);
            } else {
                bias_act<<<blocks(rows*ffn),256>>>(u,nullptr,ffn,rows*ffn,true,nullptr,0);
            }
            linear(text ? g : u,x,rows,ffn,dim,p+"ffn_down",!text,true);
            if(st.enabled) {
                std::string name=text ? "txt_layer" : (i<10 ? "aut_layer0" : "aut_layer");
                save(st,name+std::to_string(i),x,rows,dim);
            }
        }
    }
    static void save(Stages& st,const std::string& name,const float* x,int rows,int dim) {
        if(!st.enabled) return;
        std::vector<float> values(size_t(rows)*dim);
        check(cudaMemcpy(values.data(),x,values.size()*4,cudaMemcpyDeviceToHost));
        st.put(name,std::move(values),{rows,dim});
    }
public:
    explicit Encoder(Gguf& model):model(model) {}
    bool init(int device) {
        return cudaSetDevice(device)==cudaSuccess && cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS;
    }
    ~Encoder() { if(handle) cublasDestroy(handle); }

    void run(const Cfg& c,const std::vector<float>& mel,int frames,int stride,const Chunks& ch,
             std::vector<float>& result,Stages& st) {
        if(c.d_model!=64*c.heads_a || c.h!=128*c.n_q || c.n_q%c.n_kv || c.proj_out!=c.h)
            throw std::runtime_error("unsupported O4 head layout");
        const int m=c.n_mel,d=c.d_model,t=ch.n_pool,h=c.h,r=ch.total,win=c.n_window;
        const int p=c.pre_ids.size(),s=c.suf_ids.size(),len=p+t+s,width=c.bridge_width;
        std::vector<float> input(frames*m);
        for(int j=0;j<frames;j++)
            for(int i=0;i<m;i++) input[j*m+i]=mel[i*stride+j];
        float* in=temp.get(frames*m);
        check(cudaMemcpy(in,input.data(),input.size()*4,cudaMemcpyHostToDevice));
        float* col=up.get(std::max(frames*m*3,r*d*3));
        float* c1=normalized.get(frames*d);
        columns<<<blocks(frames*m*3),256>>>(in,col,frames,2*win,m,1,frames*m*3);
        linear(col,c1,frames,m*3,d,"a.conv1d.1",true);
        save(st,"conv1",c1,frames,d);
        bias_act<<<blocks(frames*d),256>>>(c1,nullptr,d,frames*d,true,nullptr,0);
        float* x=hidden.get(std::max(r*d,len*h));
        columns<<<blocks(r*d*3),256>>>(c1,col,frames,2*win,d,2,r*d*3);
        linear(col,x,r,d*3,d,"a.conv1d.2",true);
        save(st,"conv2",x,r,d);
        const float* pos=w("a.position_embd.weight");
        bias_act<<<blocks(r*d),256>>>(x,nullptr,d,r*d,true,pos,win);
        save(st,"tower_in",x,r,d);
        layers(x,r,c,false,st);

        float *pooled=query.get(t*d), *y=normalized.get(t*d);
        pool<<<blocks(t*d),256>>>(x,pooled,d,t*d);
        normalize(pooled,y,t,d,"a.post_ln",c.ln_eps);
        save(st,"ln_post",y,t,d);
        linear(y,x+p*h,t,d,h,"mm.a.fc",true);
        save(st,"tower_features",x+p*h,t,h);
        const float* emb=w("o4.template_embd");
        check(cudaMemcpyAsync(x,emb,p*h*4,cudaMemcpyDeviceToDevice));
        check(cudaMemcpyAsync(x+(p+t)*h,emb+p*h,s*h*4,cudaMemcpyDeviceToDevice));
        layers(x,len,c,true,st);
        save(st,"text_features",x+p*h,t,h);
        float *z=up.get(t*width), *low=query.get(t*c.a_rank), *final=gate.get(t*width);
        linear(x+p*h,z,t,h,width,"o4.W_base",true,false,true);
        linear(x+p*h,low,t,h,c.a_rank,"o4.a",false,false,true);
        linear(low,z,t,c.a_rank,width,"o4.b",false,true,true);
        const float *dw=w("o4.dw_w"), *bias=w("o4.dw_b"), *gain=w("o4.dw_gate");
        depthwise<<<blocks(t*width),256>>>(z,final,t*width,width,dw,bias,gain);
        check(cudaGetLastError());
        save(st,"bridge_z",final,t,width);
        const auto& soft=model.f("o4.soft");
        int left=c.left_ids.size()*width;
        result.resize((t+c.n_soft)*width);
        std::copy_n(soft.begin(),left,result.begin());
        check(cudaMemcpy(result.data()+left,final,size_t(t)*width*4,cudaMemcpyDeviceToHost));
        std::copy(soft.begin()+left,soft.end(),result.begin()+left+t*width);
        st.put("sve3_rows",result,{t+c.n_soft,width});
    }
};
} // namespace gpu
