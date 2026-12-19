// strata_audio.cu - the Breeze-O4 audio encoder as a native reader: GGUF package in, SVE3 embedding record out.
//
// Build with a C++17 compiler and OpenMP. Define O4_CUDA and link cuBLAS/cudart for GPU.
#ifdef O4_AVX2
#include <immintrin.h>
#endif
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef O4_CUDA
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#endif

namespace o4 {

// --------------------------------------------------------------------------- scalars

static inline float f16_to_f32(uint16_t h) {
    const unsigned e = (h >> 10) & 31, m = h & 1023;
    if (!e) return (h & 32768 ? -1.f : 1.f) * m * 0x1p-24f;
    const uint32_t w = ((h & 32768u) << 16) | ((e == 31 ? 255 : e+112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

// --------------------------------------------------------------------------- GGUF reader

struct Tensor {
    std::string name;
    std::vector<uint64_t> ne;      // ggml order (ne[0] fastest)
    uint32_t type = 0;
    uint64_t off = 0;
    std::vector<float> f32;        // materialized on demand, torch layout (dims reversed)
    std::vector<int32_t> i32;
    std::vector<int64_t> dims;
};

class Gguf {
public:
    explicit Gguf(const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        std::fseek(f, 0, SEEK_END);
        const long long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        blob_.resize(static_cast<size_t>(sz));
        if (std::fread(blob_.data(), 1, blob_.size(), f) != blob_.size()) {
            std::fclose(f);
            throw std::runtime_error("short read of " + path);
        }
        std::fclose(f);
        if (blob_.size() < 24 || std::memcmp(blob_.data(), "GGUF", 4) != 0) throw std::runtime_error(path + ": not a GGUF file");
        size_t p = 4;
        version_ = rd_u32(p);
        const uint64_t n_tensors = rd_u64(p), n_kv = rd_u64(p);
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string k = rd_str(p);
            const uint32_t t = rd_u32(p);
            kv_[k] = read_kv(p, t);
        }
        for (uint64_t i = 0; i < n_tensors; ++i) {
            Tensor t;
            t.name = rd_str(p);
            const uint32_t nd = rd_u32(p);
            t.ne.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.ne[d] = rd_u64(p);
            t.type = rd_u32(p);
            t.off = rd_u64(p);
            tensors_.push_back(std::move(t));
            by_[tensors_.back().name] = &tensors_.back();
        }
        data_start_ = (p + kv_u32("general.alignment", 32) - 1) / kv_u32("general.alignment", 32) * kv_u32("general.alignment", 32);
    }

    void release_layer(const std::string& prefix) {
        for(auto it=by_.lower_bound(prefix);it!=by_.end() && it->first.compare(0,prefix.size(),prefix)==0;++it)
            std::vector<float>().swap(it->second->f32);
    }

    bool has(const std::string& n) const { return by_.count(n) != 0; }
    uint32_t ttype(const std::string& n) const { return by_.at(n)->type; }
    std::vector<uint64_t> ne(const std::string& n) const { return by_.at(n)->ne; }

    // The tensor in torch/HF layout: dims reversed, degenerate axes collapsed (a conv bias with ne=[1,1280]
    // is a vector), C-contiguous.
    const std::vector<float>& f(const std::string& n) {
        Tensor* t = by_.at(n);
        if (!t->f32.empty()) return t->f32;
        uint64_t numel = 1;
        for (uint64_t d : t->ne) numel *= d;
        const size_t bytes=t->type==8 ? numel/32*34 : numel*(t->type==0 ? 4 : 2);
        if(data_start_+t->off+bytes>blob_.size()) throw std::runtime_error("truncated tensor "+n);
        t->f32.resize(numel);
        const uint8_t* p = blob_.data() + data_start_ + t->off;
        switch (t->type) {
            case 0:
                std::memcpy(t->f32.data(), p, numel * 4);
                break;
            case 1:
                {
                uint64_t i=0;
#ifdef O4_AVX2
                for(; i+8<=numel; i+=8) {
                    auto a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2*i));
                    _mm256_storeu_ps(t->f32.data()+i,_mm256_cvtph_ps(a));
                }
#endif
                for (; i < numel; ++i) {
                    uint16_t h;
                    std::memcpy(&h, p + 2 * i, 2);
                    t->f32[i] = f16_to_f32(h);
                }
                }
                break;
            case 8:
                for (uint64_t blk = 0; blk < numel / 32; ++blk) {
                    const uint8_t* q = p + blk * 34;
                    uint16_t sh;
                    std::memcpy(&sh, q, 2);
                    const float d = f16_to_f32(sh);
                    for (int i = 0; i < 32; ++i) t->f32[blk * 32 + i] = d * static_cast<float>(static_cast<int8_t>(q[2 + i]));
                }
                break;
            case 30:
                for (uint64_t i = 0; i < numel; ++i) {
                    uint32_t w = static_cast<uint32_t>(p[2 * i] | (p[2 * i + 1] << 8)) << 16;
                    float v;
                    std::memcpy(&v, &w, 4);
                    t->f32[i] = v;
                }
                break;
            default:
                throw std::runtime_error(n + ": ggml type " + std::to_string(t->type) + " not supported (F32/F16/Q8_0/BF16 only)");
        }
        std::vector<int64_t> dims;
        for (auto it = t->ne.rbegin(); it != t->ne.rend(); ++it) dims.push_back(static_cast<int64_t>(*it));
        std::vector<int64_t> keep;
        for (int64_t d : dims) if (d != 1) keep.push_back(d);
        if (keep.empty()) keep.push_back(1);
        int64_t prod = 1;
        for (int64_t d : keep) prod *= d;
        if (prod != static_cast<int64_t>(numel)) keep = dims;
        t->dims = keep;
        return t->f32;
    }

    // The tensor's bytes exactly as stored (F16/F32 upload without a round trip through float).
    const uint8_t* raw(const std::string& n) const {
        auto off=by_.at(n)->off;
        if(data_start_>blob_.size() || off>blob_.size()-data_start_ || raw_bytes(n)>blob_.size()-data_start_-off)
            throw std::runtime_error("truncated tensor "+n);
        return blob_.data()+data_start_+off;
    }
    size_t raw_bytes(const std::string& n) const {
        const Tensor* t = by_.at(n);
        const size_t per = t->type == 1 ? 2 : t->type == 0 ? 4 : t->type == 30 ? 2 : 34;
        return numel(n) / (t->type == 8 ? 32 : 1) * per;
    }

    std::vector<int64_t> shape(const std::string& n) { f(n); return by_.at(n)->dims; }
    size_t numel(const std::string& n) const { uint64_t v = 1; for (uint64_t d : by_.at(n)->ne) v *= d; return v; }

    std::vector<int32_t> i32_vec(const std::string& n) {
        Tensor* t = by_.at(n);
        if (t->type != 26 && t->type != 23) throw std::runtime_error(n + ": expected I32, got type " + std::to_string(t->type));
        const uint8_t* p = blob_.data() + data_start_ + t->off;
        const size_t cnt = numel(n);
        std::vector<int32_t> v(cnt);
        for (size_t i = 0; i < cnt; ++i) std::memcpy(&v[i], p + 4 * i, 4);
        return v;
    }

    double kv_f(const std::string& k, double dflt) const { auto it = kv_.find(k); return it == kv_.end() ? dflt : it->second.d; }
    int64_t kv_i(const std::string& k, int64_t dflt) const { auto it = kv_.find(k); return it == kv_.end() ? dflt : (int64_t) it->second.d; }
    uint32_t kv_u32(const std::string& k, uint32_t dflt) const { auto it = kv_.find(k); return it == kv_.end() ? dflt : (uint32_t) it->second.d; }
    std::string kv_s(const std::string& k, const std::string& dflt) const { auto it = kv_.find(k); return it == kv_.end() ? dflt : it->second.s; }
    size_t n_tensors() const { return tensors_.size(); }

private:
    struct KV { double d = 0.0; std::string s; };

    uint32_t rd_u32(size_t& p) const { uint32_t v; std::memcpy(&v, blob_.data() + p, 4); p += 4; return v; }
    uint64_t rd_u64(size_t& p) const { uint64_t v; std::memcpy(&v, blob_.data() + p, 8); p += 8; return v; }
    std::string rd_str(size_t& p) const { const uint64_t n = rd_u64(p); std::string s(reinterpret_cast<const char*>(blob_.data() + p), n); p += n; return s; }
    KV read_kv(size_t& p, uint32_t t) {
        KV o;
        switch (t) {
            case 0: o.d = blob_[p++]; break;
            case 1: { int8_t v; std::memcpy(&v, blob_.data() + p, 1); p += 1; o.d = v; break; }
            case 2: { uint16_t v; std::memcpy(&v, blob_.data() + p, 2); p += 2; o.d = v; break; }
            case 3: { int16_t v; std::memcpy(&v, blob_.data() + p, 2); p += 2; o.d = v; break; }
            case 4: o.d = rd_u32(p); break;
            case 5: { int32_t v; std::memcpy(&v, blob_.data() + p, 4); p += 4; o.d = v; break; }
            case 6: { float v; std::memcpy(&v, blob_.data() + p, 4); p += 4; o.d = v; break; }
            case 7: o.d = blob_[p++] ? 1 : 0; break;
            case 8: o.s = rd_str(p); break;
            case 9: { const uint32_t e = rd_u32(p); const uint64_t n = rd_u64(p); for (uint64_t i = 0; i < n; ++i) read_kv(p, e); break; }
            case 10: o.d = (double) rd_u64(p); break;
            case 11: { int64_t v; std::memcpy(&v, blob_.data() + p, 8); p += 8; o.d = (double) v; break; }
            case 12: { double v; std::memcpy(&v, blob_.data() + p, 8); p += 8; o.d = v; break; }
            default: throw std::runtime_error("kv type " + std::to_string(t));
        }
        return o;
    }

    std::vector<uint8_t> blob_;
    std::deque<Tensor> tensors_;                // deque: pointers into it stay valid as more tensors are added
    std::map<std::string, Tensor*> by_;
    std::map<std::string, KV> kv_;
    uint64_t data_start_ = 0;
    uint32_t version_ = 0;
};

// --------------------------------------------------------------------------- geometry (all from the package)

struct Cfg {
    int n_mel = 128, n_fft = 400, hop = 160, n_samples = 4800000, nb_max_frames = 30000;
    int d_model = 1280, n_layers = 32, ffn_a = 5120, heads_a = 20, n_window = 100, max_pos = 1500;
    float ln_eps = 1e-5f;
    int h = 2048, n_q = 16, n_kv = 2, ffn_t = 11008, n_txt = 4;
    double rope_theta = 1e6;
    float rms_eps = 1e-6f;
    int bridge_width = 8192, n_soft = 7, inject_layer = 2;
    int proj_out = 2048, a_rank = 32, n_template = 0;
    std::vector<int32_t> pre_ids, suf_ids, left_ids;

    static Cfg from(Gguf& g) {
        Cfg c;
        c.n_mel = (int) g.kv_i("mel.feature_size", 128);
        c.n_fft = (int) g.kv_i("mel.n_fft", 400);
        c.hop = (int) g.kv_i("mel.hop_length", 160);
        c.n_samples = (int) g.kv_i("mel.n_samples", 4800000);
        c.nb_max_frames = (int) g.kv_i("mel.nb_max_frames", 30000);
        c.d_model = (int) g.kv_i("audio.embedding_length", 1280);
        c.n_layers = (int) g.kv_i("audio.block_count", 32);
        c.ffn_a = (int) g.kv_i("audio.feed_forward_length", 5120);
        c.heads_a = (int) g.kv_i("audio.attention.head_count", 20);
        c.n_window = (int) g.kv_i("audio.n_window", 100);
        c.max_pos = (int) g.kv_i("audio.max_source_positions", 1500);
        c.ln_eps = (float) g.kv_f("audio.layer_norm_epsilon", 1e-5);
        c.h = (int) g.kv_i("text.embedding_length", 2048);
        c.n_q = (int) g.kv_i("text.attention.head_count", 16);
        c.n_kv = (int) g.kv_i("text.attention.head_count_kv", 2);
        c.ffn_t = (int) g.kv_i("text.feed_forward_length", 11008);
        c.n_txt = (int) g.kv_i("text.block_count", 4);
        c.rope_theta = g.kv_f("text.rope_theta", 1e6);
        c.rms_eps = (float) g.kv_f("text.rms_norm_eps", 1e-6);
        c.bridge_width = (int) g.kv_i("o4.bridge_width", 8192);
        c.n_soft = (int) g.kv_i("o4.n_soft", 7);
        c.inject_layer = (int) g.kv_i("breeze.inject_layer", 2);
        c.proj_out = (int) g.shape("mm.a.fc.weight")[0];
        c.pre_ids = g.i32_vec("o4.pre_ids");
        c.suf_ids = g.i32_vec("o4.suf_ids");
        c.left_ids = g.i32_vec("o4.left_ids");
        c.a_rank = (int) g.shape("o4.a")[1];
        c.n_template = (int) g.kv_i("o4.n_template", (int64_t)(c.pre_ids.size() + c.suf_ids.size()));
        return c;
    }
};

// window-chunk geometry of the tower for one waveform
struct Chunks {
    int nchunks = 0, L = 0, L2 = 0, total = 0, n_pool = 0;
    std::vector<int> len, after, cu;             // cu has nchunks + 1 entries
};

static Chunks chunk_geometry(const Cfg& c, int feature_lens) {
    const int win2 = 2 * c.n_window;
    Chunks g;
    g.nchunks = (feature_lens + win2 - 1) / win2;
    g.len.assign(g.nchunks, win2);
    g.len.back() = (feature_lens % win2) ? feature_lens % win2 : win2;
    for (int l : g.len) g.L = std::max(g.L, l);
    g.L2 = (g.L - 1) / 2 + 1;
    for (int l : g.len) g.after.push_back((l - 1) / 2 + 1);
    g.cu.push_back(0);
    for (int a : g.after) g.cu.push_back(g.cu.back() + a);
    g.total = g.cu.back();
    g.n_pool = (g.total - 2) / 2 + 1;
    return g;
}

// --------------------------------------------------------------------------- wav input

static bool decode_wav16(const std::string& path, std::vector<float>& pcm, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char riff[4] = {0};
    if (std::fread(riff, 1, 4, f) != 4 || std::memcmp(riff, "RIFF", 4) != 0) { std::fclose(f); err = path + ": not RIFF/WAVE"; return false; }
    uint32_t riff_size = 0;
    if (std::fread(&riff_size, 4, 1, f) != 1) { std::fclose(f); err = path + ": truncated header"; return false; }
    char wave[4] = {0};
    if (std::fread(wave, 1, 4, f) != 4 || std::memcmp(wave, "WAVE", 4) != 0) { std::fclose(f); err = path + ": not RIFF/WAVE"; return false; }
    // the chunk list starts at byte 12: "RIFF", the RIFF length, then "WAVE"
    int channels = 0, bits = 0, rate = 0;
    uint16_t format = 1;
    std::vector<int16_t> samples;
    std::fseek(f, 0, SEEK_END);
    const long long file_end = std::ftell(f);
    std::fseek(f, 12, SEEK_SET);
    while (true) {
        char id[4];
        uint32_t size = 0;
        if (std::fread(id, 1, 4, f) != 4) break;
        if (std::fread(&size, 4, 1, f) != 1) break;
        const long long next = std::ftell(f) + (long long) size + (size & 1);
        if (std::memcmp(id, "fmt ", 4) == 0) {
            uint16_t af = 0, nch = 0, b = 0, block = 0;
            uint32_t sr = 0, brate = 0;
            if(size<16 || std::fread(&af,2,1,f)!=1 || std::fread(&nch,2,1,f)!=1 ||
               std::fread(&sr,4,1,f)!=1 || std::fread(&brate,4,1,f)!=1 ||
               std::fread(&block,2,1,f)!=1 || std::fread(&b,2,1,f)!=1 || !nch){
                std::fclose(f); err="bad WAV format"; return false;
            }
            format = af; channels = nch; rate = (int) sr; bits = b;
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (bits != 16 || format != 1) {
                std::fclose(f);
                err = path + ": only 16-bit PCM is supported (format=" + std::to_string(format) +
                      ", bits=" + std::to_string(bits) + ")";
                return false;
            }
            if (rate && rate != 16000) { std::fclose(f); err = path + ": expected 16 kHz, got " + std::to_string(rate); return false; }
            // streamed writers often leave a bogus (0xffffffff) data length; clamp to the file
            long long avail = file_end - std::ftell(f);
            if (avail < 0) avail = 0;
            const size_t n = (size_t) std::min<long long>((long long) (size / 2), avail / 2);
            if(!channels || n/size_t(channels)>4800000){ std::fclose(f);err="bad audio length";return false; }
            samples.resize(n);
            if (std::fread(samples.data(), 2, n, f) != n) { std::fclose(f); err = path + ": short data chunk"; return false; }
        }
        if(next>=file_end) break;
        std::fseek(f, next, SEEK_SET);
    }
    std::fclose(f);
    if (samples.empty()) { err = path + ": no PCM data"; return false; }
    if (format != 1) { err = path + ": not uncompressed PCM"; return false; }
    if (rate != 16000) { err = path + ": needs 16 kHz (got " + std::to_string(rate) + ")"; return false; }
    const int ch = channels;
    const size_t frames = samples.size() / (size_t) ch;
    pcm.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
        float acc = 0.0f;
        for (int k = 0; k < ch; ++k) acc += (float) samples[i * ch + k];
        pcm[i] = (acc / (float) ch) / 32768.0f;          // same order as the reference: mean, then scale
    }
    return true;
}

// --------------------------------------------------------------------------- mel front end (host)

// transformers' WhisperFeatureExtractor, reproduced: zero-pad the waveform to n_samples, centre-pad by
// n_fft/2 with the REFLECT mode, multiply each 400-sample frame by a PERIODIC Hann window, rfft into
// n_fft/2+1 bins, power spectrum, mel projection with a 1e-10 floor, log10, drop the last frame, clamp to
// (global max - 8), then (x + 4) / 4.  Output [n_mel, nb_max_frames].
static void mel_features(const std::vector<float>& pcm, const std::vector<float>& filters /* [n_freq, n_mel] */, const Cfg& c,
                         std::vector<float>& out, int& feature_lens, int stride) {
    feature_lens = (int) (pcm.size() + c.hop - 1) / c.hop;
    const int total = stride*c.hop;
    const int pad = c.n_fft / 2;
    std::vector<double> wav((size_t) total + 2 * pad, 0.0);
    for (size_t i = 0; i < pcm.size(); ++i) wav[pad + i] = pcm[i];
    for (int i = 0; i < pad; ++i) {                                   // reflect (the padded tail is silent)
        wav[i] = wav[2 * pad - i];
        wav[total + pad + i] = wav[total + pad - i - 2];
    }
    std::vector<double> window(c.n_fft);
    for (int i = 0; i < c.n_fft; ++i) window[i] = 0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * i / (double) c.n_fft);
    const int num_frames = 1 + (total / c.hop);
    const int n_bins = c.n_fft / 2 + 1;
    // twiddle tables: cos/sin of 2*pi*k*i/n_fft, k < n_bins, i < n_fft
    // A worker handles one model and serializes requests.
    static std::vector<float> ct, st;
    if (ct.size()!=size_t(n_bins)*c.n_fft) {
    ct.resize(size_t(n_bins)*c.n_fft);
    st.resize(ct.size());
    for (int k = 0; k < n_bins; ++k)
        for (int i = 0; i < c.n_fft; ++i) {
            const double a = 2.0 * 3.14159265358979323846 * (double) k * (double) i / (double) c.n_fft;
            ct[(size_t) k * c.n_fft + i] = (float) std::cos(a);
            st[(size_t) k * c.n_fft + i] = (float) std::sin(a);
        }
    }
    std::vector<std::vector<std::pair<int,float>>> bands(n_bins);
    for(int k=0;k<n_bins;k++)
        for(int m=0;m<c.n_mel;m++)
            if(float v=filters[k*c.n_mel+m]) bands[k].emplace_back(m,v);
    std::vector<double> mel((size_t) c.n_mel * num_frames, 0.0);
    // Only the frames whose 400-sample window can touch the (centre-padded) signal are transformed; the
    // padded tail is exactly zero, so its power spectrum is zero and its log-mel value is the clamp floor.
    // The reference transforms them too and gets exactly the same numbers, so this is not an approximation.
    const int content_frames = std::min(num_frames, (int) ((pad + (int) pcm.size() - 1) / c.hop) + 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < content_frames; ++t) {
        std::vector<float> win(c.n_fft);
        for (int i = 0; i < c.n_fft; ++i) win[i] = (float) wav[(size_t) t * c.hop + i] * (float) window[i];
        for (int k = 0; k < n_bins; ++k) {
            const float* ctab = ct.data() + (size_t) k * c.n_fft;
            const float* stab = st.data() + (size_t) k * c.n_fft;
            double re = 0.0, im = 0.0;
            for (int i = 0; i < c.n_fft; ++i) { re += (double) win[i] * ctab[i]; im -= (double) win[i] * stab[i]; }
            const double power = re * re + im * im;
            for (auto [m,weight] : bands[k]) mel[(size_t) m * num_frames + t] += power * weight;
        }
    }
    const int keep = num_frames - 1;
    double max_log = -1e30;
    std::vector<float> lg((size_t) c.n_mel * keep);
    // the skipped frames still hold mel = 0, so their log-mel value is log10(1e-10) = -10 exactly, which is
    // what transforming them would have produced
    for (int m = 0; m < c.n_mel; ++m)
        for (int t = 0; t < keep; ++t) {
            const double l = std::log10(std::max(1e-10, mel[(size_t) m * num_frames + t]));
            lg[(size_t) m * keep + t] = (float) l;
            max_log = std::max(max_log, l);
        }
    out.assign((size_t) c.n_mel * stride, 0.0f);
    const double fl = max_log - 8.0;
    const int copy_cols = std::min(keep, stride);
    for (int m = 0; m < c.n_mel; ++m)
        for (int t = 0; t < copy_cols; ++t)
            out[(size_t) m * stride + t] = (float) ((std::max((double) lg[(size_t) m * keep + t], fl) + 4.0) / 4.0);
}

// --------------------------------------------------------------------------- stages, for the dumps

struct Stages {
    bool enabled = false;
    std::map<std::string, std::vector<float>> a;
    std::map<std::string, std::vector<int64_t>> shp;
    void put(const std::string& n, const std::vector<float>& v, std::vector<int64_t> shape) { if (!enabled) return; a[n] = v; shp[n] = std::move(shape); }
    void put(const std::string& n, std::vector<float>&& v, std::vector<int64_t> shape) { if (!enabled) return; a[n] = std::move(v); shp[n] = std::move(shape); }
};

static bool dump_stages(const std::string& dir, const Stages& s, std::string& err) {
    std::filesystem::create_directories(dir);
    std::FILE* idx = std::fopen((dir + "/stages.txt").c_str(), "w");
    if (!idx) { err = "cannot write " + dir + "/stages.txt"; return false; }
    for (const auto& kv : s.a) {
        std::fprintf(idx, "%s %d", kv.first.c_str(), (int) kv.second.size());
        for (int64_t d : s.shp.at(kv.first)) std::fprintf(idx, " %lld", (long long) d);
        std::fprintf(idx, "\n");
        std::FILE* f = std::fopen((dir + "/" + kv.first + ".f32").c_str(), "wb");
        if (!f) { std::fclose(idx); err = "cannot write " + dir + "/" + kv.first + ".f32"; return false; }
        std::fwrite(kv.second.data(), 4, kv.second.size(), f);
        std::fclose(f);
    }
    std::fclose(idx);
    return true;
}

static bool write_sve3(const std::string& path, const std::vector<float>& rows, int n_tok, const Cfg& c) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const int32_t hdr[5] = {0x33455653, n_tok, c.inject_layer, 1 | 2, c.bridge_width};
    bool ok = std::fwrite(hdr, sizeof(int32_t), 5, f) == 5 &&
              std::fwrite(rows.data(), 4, rows.size(), f) == rows.size();
    return std::fclose(f) == 0 && ok;
}

// ============================================================================ CPU backend

namespace cpu {

static void linear(const float* x, int rows, int in, int out, const float* w, const float* bias, float* y) {
#ifdef O4_AVX2
    // Pack 16 output columns at a time. Reuse both vectors for six input rows.
    if(out%16==0) {
#pragma omp parallel for schedule(static)
        for(int j=0;j<out;j+=16) {
            std::vector<float> tile(size_t(in)*16);
            for(int i=0;i<in;i++)
                for(int k=0;k<16;k++) tile[i*16+k]=w[size_t(j+k)*in+i];
            for(int r=0;r<rows;r+=6) {
                __m256 lo[6],hi[6];
                for(int l=0;l<6;l++) {
                    lo[l]=bias ? _mm256_loadu_ps(bias+j) : _mm256_setzero_ps();
                    hi[l]=bias ? _mm256_loadu_ps(bias+j+8) : _mm256_setzero_ps();
                }
                const float* xr[6];
                for(int l=0;l<6;l++) xr[l]=x+size_t(std::min(rows-1,r+l))*in;
                for(int i=0;i<in;i++) {
                    const __m256 a=_mm256_loadu_ps(tile.data()+i*16);
                    const __m256 b=_mm256_loadu_ps(tile.data()+i*16+8);
                    for(int l=0;l<6;l++) {
                        __m256 v=_mm256_broadcast_ss(xr[l]+i);
                        lo[l]=_mm256_fmadd_ps(v,a,lo[l]);
                        hi[l]=_mm256_fmadd_ps(v,b,hi[l]);
                    }
                }
                for(int l=0;l<6 && r+l<rows;l++) {
                    float* yr=y+size_t(r+l)*out+j;
                    _mm256_storeu_ps(yr,lo[l]);
                    _mm256_storeu_ps(yr+8,hi[l]);
                }
            }
        }
        return;
    }
#endif
    // Reuse each packed tile of output channels over all input rows.
#pragma omp parallel for schedule(static)
    for(int j=0;j<out;j+=64){
        int n=std::min(64,out-j);
        std::vector<float> tile(size_t(in)*64);
        for(int i=0;i<in;i++) for(int k=0;k<n;k++) tile[i*64+k]=w[size_t(j+k)*in+i];
        for(int r=0;r<rows;r++){
            alignas(64) float acc[64]={};
            if(bias) std::copy_n(bias+j,n,acc);
            for(int i=0;i<in;i++){
                float v=x[size_t(r)*in+i];
#pragma omp simd
                for(int k=0;k<64;k++) acc[k]+=v*tile[i*64+k];
            }
            std::copy_n(acc,n,y+size_t(r)*out+j);
        }
    }
}

static void layer_norm(const float* x, float* y, int rows, int D, const float* w, const float* b, float eps) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t) r * D;
        float* yr = y + (size_t) r * D;
        double s = 0.0;
        for (int c = 0; c < D; ++c) s += xr[c];
        const double mu = s / D;
        double v = 0.0;
        for (int c = 0; c < D; ++c) { const double d = xr[c] - mu; v += d * d; }
        const float inv = (float) (1.0 / std::sqrt(v / D + eps));
        for (int c = 0; c < D; ++c) yr[c] = (xr[c] - mu) * inv * w[c] + b[c];
    }
}

static void rms_norm(const float* x, float* y, int rows, int D, const float* w, float eps) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t) r * D;
        float* yr = y + (size_t) r * D;
        double s = 0.0;
        for (int c = 0; c < D; ++c) s += (double) xr[c] * xr[c];
        const float inv = (float) (1.0 / std::sqrt(s / D + eps));
        for (int c = 0; c < D; ++c) yr[c] = xr[c] * inv * w[c];
    }
}

static void gelu_inplace(std::vector<float>& v) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < v.size(); ++i) v[i] = 0.5f * v[i] * (1.0f + std::erff(v[i] * 0.70710678118654752440f));
}

static void add_inplace(std::vector<float>& a, const std::vector<float>& b) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
}

static float softmax_row(float* v, int n) {
    float m = -1e30f;
    for (int i = 0; i < n; ++i) m = std::max(m, v[i]);
    double s = 0.0;
    for (int i = 0; i < n; ++i) { v[i] = std::exp(v[i] - m); s += v[i]; }
    const float inv = (float) (1.0 / s);
    for (int i = 0; i < n; ++i) v[i] *= inv;
    return inv;
}

// kernel-3 zero-padded conv over [b, C, L] -> [b, Lout, Cout] (channel last is what the next matmul wants)
static void conv_k3(const float* x, int b, int C, int L, int Cout, int stride, int Lout, const float* w, const float* bias, float* out) {
    std::vector<float> col(size_t(b)*Lout*C*3);
#pragma omp parallel for
    for(int r=0;r<b*Lout;r++)
        for(int c=0;c<C;c++)
            for(int k=0;k<3;k++){
                int src=(r%Lout)*stride+k-1;
                col[(size_t(r)*C+c)*3+k]=(src>=0 && src<L)? x[(size_t(r/Lout)*C+c)*L+src]:0;
            }
    linear(col.data(),b*Lout,C*3,Cout,w,bias,out);
}

}   // namespace cpu

#ifdef O4_CUDA
#include "gpu.cuh"
#endif
}   // namespace o4

// ============================================================================ entry

int main(int argc, char** argv) {
    using namespace o4;
    std::string model, wav, out, dump, backend = "auto";
    int device = 0, threads = 0;

    bool json_out = false, serve = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model = next("--model");
        else if (a == "--wav") wav = next("--wav");
        else if (a == "--out") out = next("--out");
        else if (a == "--dump") dump = next("--dump");
        else if (a == "--backend") backend = next("--backend");
        else if (a == "--device") device = std::stoi(next("--device"));

        else if (a == "--threads") threads = std::stoi(next("--threads"));
        else if (a == "--json") json_out = true;
        else if (a == "--serve") serve = true;
        else if (a == "--help") {
            std::printf("usage: strata-audio --model PKG.gguf --wav IN.wav --out OUT.sve3\n"
                        "          [--backend auto|cpu|gpu] [--device N] [--dump DIR]\n"
                        "          [--threads N] [--json] [--serve]\n"
                        "  --serve reads '<wav>TAB<out>' lines on stdin so the weights stay on the device.\n");
            return 0;
        } else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); return 2; }
    }
    if (model.empty()) { std::fprintf(stderr, "--model is required\n"); return 2; }
#ifdef _OPENMP
    omp_set_num_threads(threads>0 ? threads : std::min(8,omp_get_max_threads()));
#endif
    try {
        Gguf g(model);
        const Cfg cfg = Cfg::from(g);
        if (backend != "auto" && backend != "cpu" && backend != "gpu") throw std::runtime_error("unknown backend");
        bool gpu_backend = false;
#ifdef O4_CUDA
        gpu::Encoder encoder(g);
        gpu_backend = backend != "cpu" && encoder.init(device);
#endif
        if (!gpu_backend && backend=="gpu") throw std::runtime_error("CUDA unavailable in this build or device");
        if (!serve && (wav.empty() || out.empty())) throw std::runtime_error("--wav and --out required");
        if (cfg.pre_ids.size()!=15 || cfg.suf_ids.size()!=3 || cfg.left_ids.size()!=5 ||
            cfg.n_soft!=7 || cfg.bridge_width!=8192 || cfg.inject_layer!=2 ||
            cfg.n_template != 18 || g.numel("o4.template_embd") != 18u*cfg.h ||
            g.numel("o4.soft") != size_t(cfg.n_soft)*cfg.bridge_width ||
            g.numel("o4.right_ids")+cfg.left_ids.size()!=size_t(cfg.n_soft))
            throw std::runtime_error("invalid template or soft token layout");
        const auto& filters = g.f("mel.filters");
        if (serve) { std::puts("ready"); std::fflush(stdout); json_out=true; }
        do {
            if (serve) {
                std::string line;
                if (!std::getline(std::cin,line) || line=="quit") break;
                auto sep=line.find('\t');
                if (sep==std::string::npos) throw std::runtime_error("expected WAV TAB OUT");
                wav=line.substr(0,sep);
                out=line.substr(sep+1);
            }
            auto job=std::make_pair(wav,out);
            std::string err;
            std::vector<float> pcm;
            if (!decode_wav16(job.first, pcm, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
            if (pcm.size()<480 || pcm.size()>size_t(cfg.n_samples)) throw std::runtime_error("expected 30 ms to 300 s");
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<float> mel;
            int flen = 0;
            // Keep every frame with a non-zero window contribution for the global log floor.
            const int mel_stride = dump.empty() ? std::min(cfg.nb_max_frames,
                (int(pcm.size()) + cfg.n_fft/2 + cfg.hop - 1) / cfg.hop) : cfg.nb_max_frames;
            mel_features(pcm, filters, cfg, mel, flen, mel_stride);
            const auto t1 = std::chrono::steady_clock::now();
            Chunks ch = chunk_geometry(cfg, flen);
            std::vector<float> rows;
            Stages st; st.enabled = !dump.empty();
            st.put("mel", mel, {cfg.n_mel, cfg.nb_max_frames});
#ifdef O4_CUDA
            if (gpu_backend) encoder.run(cfg,mel,flen,mel_stride,ch,rows,st);
            else
#endif
            {
                auto& G = g;
                std::vector<float> padded((size_t) ch.nchunks * cfg.n_mel * ch.L, 0.0f);
                // mel columns advance by the real chunk lengths (cu counts post-conv rows)
                int col = 0;
                for (int c = 0; c < ch.nchunks; ++c) {
                    for (int m = 0; m < cfg.n_mel; ++m)
                        for (int t = 0; t < ch.len[c]; ++t) padded[((size_t) c * cfg.n_mel + m) * ch.L + t] = mel[(size_t) m * mel_stride + col + t];
                    col += ch.len[c];
                }
                std::vector<float> h1((size_t) ch.nchunks * ch.L * cfg.d_model);
                cpu::conv_k3(padded.data(), ch.nchunks, cfg.n_mel, ch.L, cfg.d_model, 1, ch.L, G.f("a.conv1d.1.weight").data(), G.f("a.conv1d.1.bias").data(), h1.data());
                st.put("conv1", h1, {ch.nchunks, ch.L, cfg.d_model});
                cpu::gelu_inplace(h1);
                for (int c = 0; c < ch.nchunks; ++c)
                    for (int t = ch.len[c]; t < ch.L; ++t)
                        for (int u = 0; u < cfg.d_model; ++u) h1[((size_t) c * ch.L + t) * cfg.d_model + u] = 0.0f;
                std::vector<float> h1c((size_t) ch.nchunks * cfg.d_model * ch.L);
                for (int c = 0; c < ch.nchunks; ++c)
                    for (int t = 0; t < ch.L; ++t)
                        for (int u = 0; u < cfg.d_model; ++u) h1c[((size_t) c * cfg.d_model + u) * ch.L + t] = h1[((size_t) c * ch.L + t) * cfg.d_model + u];
                std::vector<float> h2((size_t) ch.nchunks * ch.L2 * cfg.d_model);
                cpu::conv_k3(h1c.data(), ch.nchunks, cfg.d_model, ch.L, cfg.d_model, 2, ch.L2, G.f("a.conv1d.2.weight").data(), G.f("a.conv1d.2.bias").data(), h2.data());
                st.put("conv2", h2, {ch.nchunks, ch.L2, cfg.d_model});
                cpu::gelu_inplace(h2);
                {
                    const std::vector<float>& pe = G.f("a.position_embd.weight");
                    for (int c = 0; c < ch.nchunks; ++c)
                        for (int t = 0; t < ch.L2; ++t)
                            for (int u = 0; u < cfg.d_model; ++u) h2[((size_t) c * ch.L2 + t) * cfg.d_model + u] += pe[(size_t) t * cfg.d_model + u];
                }
                std::vector<float> hs((size_t) ch.total * cfg.d_model);
                for (int c = 0; c < ch.nchunks; ++c)
                    for (int t = 0; t < ch.after[c]; ++t)
                        for (int u = 0; u < cfg.d_model; ++u) hs[(size_t) (ch.cu[c] + t) * cfg.d_model + u] = h2[((size_t) c * ch.L2 + t) * cfg.d_model + u];
                st.put("tower_in", hs, {ch.total, cfg.d_model});
                const int hd = cfg.d_model / cfg.heads_a;
                std::vector<float> y(hs.size()), q(hs.size()), kk(hs.size()), vv(hs.size()), att(hs.size()), ffn((size_t) ch.total * cfg.ffn_a), outp(hs.size());
                for (int l = 0; l < cfg.n_layers; ++l) {
                    const std::string p = "a.blk." + std::to_string(l) + ".";
                    cpu::layer_norm(hs.data(), y.data(), ch.total, cfg.d_model, G.f(p + "ln1.weight").data(), G.f(p + "ln1.bias").data(), cfg.ln_eps);
                    cpu::linear(y.data(), ch.total, cfg.d_model, cfg.d_model, G.f(p + "attn_q.weight").data(), G.f(p + "attn_q.bias").data(), q.data());
                    cpu::linear(y.data(), ch.total, cfg.d_model, cfg.d_model, G.f(p + "attn_k.weight").data(), nullptr, kk.data());
                    cpu::linear(y.data(), ch.total, cfg.d_model, cfg.d_model, G.f(p + "attn_v.weight").data(), G.f(p + "attn_v.bias").data(), vv.data());

                    for (int c = 0; c < ch.nchunks; ++c) {
                        const int a = ch.after[c], lo = ch.cu[c];
#pragma omp parallel for schedule(static)
                        for (int i = 0; i < a; ++i)
                            for (int hh2 = 0; hh2 < cfg.heads_a; ++hh2) {
                                static thread_local std::vector<float> sc;
                                sc.resize(a);
                                float* row = sc.data();
                                const float* qi = q.data() + (size_t) (lo + i) * cfg.d_model + hh2 * hd;
                                for (int j = 0; j < a; ++j) {
                                    const float* kj = kk.data() + (size_t) (lo + j) * cfg.d_model + hh2 * hd;
                                    float acc = 0.0f;
                                    for (int d = 0; d < hd; ++d) acc += qi[d] * kj[d];
                                    row[j] = acc / std::sqrt((float) hd);
                                }
                                cpu::softmax_row(row, a);
                                for (int d = 0; d < hd; ++d) {
                                    float acc = 0.0f;
                                    for (int j = 0; j < a; ++j) acc += row[j] * vv[(size_t) (lo + j) * cfg.d_model + hh2 * hd + d];
                                    att[(size_t) (lo + i) * cfg.d_model + hh2 * hd + d] = acc;
                                }
                            }
                    }
                    cpu::linear(att.data(), ch.total, cfg.d_model, cfg.d_model, G.f(p + "attn_out.weight").data(), G.f(p + "attn_out.bias").data(), outp.data());
                    cpu::add_inplace(hs, outp);
                    cpu::layer_norm(hs.data(), y.data(), ch.total, cfg.d_model, G.f(p + "ln2.weight").data(), G.f(p + "ln2.bias").data(), cfg.ln_eps);
                    cpu::linear(y.data(), ch.total, cfg.d_model, cfg.ffn_a, G.f(p + "ffn_up.weight").data(), G.f(p + "ffn_up.bias").data(), ffn.data());
                    cpu::gelu_inplace(ffn);
                    cpu::linear(ffn.data(), ch.total, cfg.ffn_a, cfg.d_model, G.f(p + "ffn_down.weight").data(), G.f(p + "ffn_down.bias").data(), outp.data());
                    cpu::add_inplace(hs, outp);
                    G.release_layer(p);
                    st.put("aut_layer" + [&] { char buf[16]; std::sprintf(buf, "%02d", l); return std::string(buf); }(), hs, {ch.total, cfg.d_model});
                }
                std::vector<float> hp((size_t) ch.n_pool * cfg.d_model);
                for (int i = 0; i < ch.n_pool; ++i)
                    for (int u = 0; u < cfg.d_model; ++u)
                        hp[(size_t) i * cfg.d_model + u] = (hs[(size_t) (2 * i) * cfg.d_model + u] + hs[(size_t) (2 * i + 1) * cfg.d_model + u]) * 0.5f;
                cpu::layer_norm(hp.data(), y.data(), ch.n_pool, cfg.d_model, G.f("a.post_ln.weight").data(), G.f("a.post_ln.bias").data(), cfg.ln_eps);
                y.resize(hp.size());
                st.put("ln_post", y, {ch.n_pool, cfg.d_model});
                std::vector<float> feats((size_t) ch.n_pool * cfg.proj_out);
                cpu::linear(y.data(), ch.n_pool, cfg.d_model, cfg.proj_out, G.f("mm.a.fc.weight").data(), G.f("mm.a.fc.bias").data(), feats.data());
                st.put("tower_features", feats, {ch.n_pool, cfg.proj_out});
                // ---- Thinker layers around the audio slot ----
                const int P = (int) cfg.pre_ids.size(), S = (int) cfg.suf_ids.size(), T = ch.n_pool, L = P + T + S;
                std::vector<float> x((size_t) L * cfg.h);
                {
                    const std::vector<float>& rows = G.f("o4.template_embd");
                    for (int i = 0; i < P; ++i)
                        for (int c2 = 0; c2 < cfg.h; ++c2) x[(size_t) i * cfg.h + c2] = rows[(size_t) i * cfg.h + c2];
                    for (int i = 0; i < S; ++i)
                        for (int c2 = 0; c2 < cfg.h; ++c2)
                            x[(size_t) (P + T + i) * cfg.h + c2] = rows[(size_t) (P + i) * cfg.h + c2];
                }
                for (int i = 0; i < T; ++i) for (int c2 = 0; c2 < cfg.h; ++c2) x[(size_t) (P + i) * cfg.h + c2] = feats[(size_t) i * cfg.h + c2];
                const int thd = cfg.h / cfg.n_q;
                std::vector<double> inv(thd / 2);
                for (int i = 0; i < thd / 2; ++i) inv[i] = 1.0 / std::pow(cfg.rope_theta, (double) (2 * i) / thd);
                std::vector<float> cs((size_t) L * thd), sn((size_t) L * thd);
                for (int r = 0; r < L; ++r)
                    for (int i = 0; i < thd / 2; ++i) {
                        const double a = (double) r * inv[i];
                        cs[(size_t) r * thd + i] = cs[(size_t) r * thd + i + thd / 2] = (float) std::cos(a);
                        sn[(size_t) r * thd + i] = sn[(size_t) r * thd + i + thd / 2] = (float) std::sin(a);
                    }
                y.resize(x.size());
                const int groups = cfg.n_q / cfg.n_kv;
                std::vector<float> hbuf(x), tq((size_t) L * cfg.n_q * thd), tk((size_t) L * cfg.n_kv * thd), tv((size_t) L * cfg.n_kv * thd), tatt(x.size()), tg((size_t) L * cfg.ffn_t), tu((size_t) L * cfg.ffn_t), to(x.size());
                for (int l = 0; l < cfg.n_txt; ++l) {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    cpu::rms_norm(hbuf.data(), y.data(), L, cfg.h, G.f(p + "attn_norm.weight").data(), cfg.rms_eps);
                    cpu::linear(y.data(), L, cfg.h, cfg.n_q * thd, G.f(p + "attn_q.weight").data(), G.f(p + "attn_q.bias").data(), tq.data());
                    cpu::linear(y.data(), L, cfg.h, cfg.n_kv * thd, G.f(p + "attn_k.weight").data(), G.f(p + "attn_k.bias").data(), tk.data());
                    cpu::linear(y.data(), L, cfg.h, cfg.n_kv * thd, G.f(p + "attn_v.weight").data(), G.f(p + "attn_v.bias").data(), tv.data());
                    for (int r = 0; r < L; ++r) {
                        for (int hh2 = 0; hh2 < cfg.n_q; ++hh2) {
                            float* qr = tq.data() + ((size_t) r * cfg.n_q + hh2) * thd;
                            for (int i = 0; i < thd / 2; ++i) {
                                const float a = qr[i], b = qr[i + thd / 2];
                                qr[i] = a * cs[(size_t) r * thd + i] - b * sn[(size_t) r * thd + i];
                                qr[i + thd / 2] = b * cs[(size_t) r * thd + i + thd / 2] + a * sn[(size_t) r * thd + i + thd / 2];
                            }
                        }
                        for (int hh2 = 0; hh2 < cfg.n_kv; ++hh2) {
                            float* kr = tk.data() + ((size_t) r * cfg.n_kv + hh2) * thd;
                            for (int i = 0; i < thd / 2; ++i) {
                                const float a = kr[i], b = kr[i + thd / 2];
                                kr[i] = a * cs[(size_t) r * thd + i] - b * sn[(size_t) r * thd + i];
                                kr[i + thd / 2] = b * cs[(size_t) r * thd + i + thd / 2] + a * sn[(size_t) r * thd + i + thd / 2];
                            }
                        }
                    }
#pragma omp parallel for schedule(static)
                    for (int i = 0; i < L; ++i)
                        for (int hh2 = 0; hh2 < cfg.n_q; ++hh2) {
                            static thread_local std::vector<float> sc2;
                            sc2.resize(i+1);
                            float* row = sc2.data();
                            const float* qi = tq.data() + ((size_t) i * cfg.n_q + hh2) * thd;
                            const int kh = hh2 / groups;
                            for (int j = 0; j <= i; ++j) {
                                const float* kj = tk.data() + ((size_t) j * cfg.n_kv + kh) * thd;
                                float acc = 0.0f;
                                for (int d = 0; d < thd; ++d) acc += qi[d] * kj[d];
                                row[j] = acc / std::sqrt((float) thd);
                            }
                            cpu::softmax_row(row, i + 1);
                            for (int d = 0; d < thd; ++d) {
                                float acc = 0.0f;
                                for (int j = 0; j <= i; ++j) acc += row[j] * tv[((size_t) j * cfg.n_kv + kh) * thd + d];
                                tatt[(size_t) i * cfg.h + hh2 * thd + d] = acc;
                            }
                        }
                    cpu::linear(tatt.data(), L, cfg.h, cfg.h, G.f(p + "attn_output.weight").data(), nullptr, to.data());
                    cpu::add_inplace(hbuf, to);
                    cpu::rms_norm(hbuf.data(), y.data(), L, cfg.h, G.f(p + "ffn_norm.weight").data(), cfg.rms_eps);
                    cpu::linear(y.data(), L, cfg.h, cfg.ffn_t, G.f(p + "ffn_gate.weight").data(), nullptr, tg.data());
                    cpu::linear(y.data(), L, cfg.h, cfg.ffn_t, G.f(p + "ffn_up.weight").data(), nullptr, tu.data());
#pragma omp parallel for schedule(static)
                    for (size_t i = 0; i < tg.size(); ++i) tg[i] = tg[i] / (1.0f + std::exp(-tg[i])) * tu[i];
                    cpu::linear(tg.data(), L, cfg.ffn_t, cfg.h, G.f(p + "ffn_down.weight").data(), nullptr, to.data());
                    cpu::add_inplace(hbuf, to);
                    G.release_layer(p);
                    st.put("txt_layer" + std::to_string(l), hbuf, {L, cfg.h});
                }
                std::vector<float> tfeat((size_t) T * cfg.h);
                for (int i = 0; i < T; ++i) for (int c2 = 0; c2 < cfg.h; ++c2) tfeat[(size_t) i * cfg.h + c2] = hbuf[(size_t) (P + i) * cfg.h + c2];
                st.put("text_features", tfeat, {T, cfg.h});
                // ---- bridge ----
                const int W = cfg.bridge_width;
                std::vector<float> z((size_t) T * W);
                {
                    const std::vector<float>& Wb = G.f("o4.W_base");                 // [h, W] : x @ W_base
                    const auto& bias = G.f("o4.b_base");
#pragma omp parallel for
                    for (int r=0;r<T;r++) {
                        float* dst=z.data()+size_t(r)*W;
                        std::copy(bias.begin(),bias.end(),dst);
                        for(int i=0;i<cfg.h;i++){
                            float v=tfeat[size_t(r)*cfg.h+i];
                            const float* w=Wb.data()+size_t(i)*W;
#pragma omp simd
                            for(int o=0;o<W;o++) dst[o]+=v*w[o];
                        }
                    }
                    const std::vector<float>& aA = G.f("o4.a");
                    const std::vector<float>& bB = G.f("o4.b");
                    if (!aA.empty() && !bB.empty()) {
                        const int ra = (int) G.shape("o4.a")[1];
                        std::vector<float> xa((size_t) T * ra);
#pragma omp parallel for schedule(static)
                        for (int r = 0; r < T; ++r)
                            for (int o = 0; o < ra; ++o) { float acc = 0.0f; for (int i2 = 0; i2 < cfg.h; ++i2) acc += tfeat[(size_t) r * cfg.h + i2] * aA[(size_t) i2 * ra + o]; xa[(size_t) r * ra + o] = acc; }
#pragma omp parallel for schedule(static)
                        for (int r = 0; r < T; ++r)
                            for (int o = 0; o < W; ++o) { float acc = 0.0f; for (int i2 = 0; i2 < ra; ++i2) acc += xa[(size_t) r * ra + i2] * bB[(size_t) i2 * W + o]; z[(size_t) r * W + o] += acc; }
                    }
                    const std::vector<float>& dw = G.f("o4.dw_w"), &dwb = G.f("o4.dw_b"), &gt = G.f("o4.dw_gate");
                    std::vector<float> zold = z;
#pragma omp parallel for schedule(static)
                    for (int t = 0; t < T; ++t)
                        for (int c2 = 0; c2 < W; ++c2) {
                            float acc = dwb[c2];
                            for (int kk2 = 0; kk2 < 3; ++kk2) {
                                const int src = t + kk2 - 1;
                                if (src >= 0 && src < T) acc += dw[(size_t) c2 * 3 + kk2] * zold[(size_t) src * W + c2];
                            }
                            z[(size_t) t * W + c2] += acc * std::tanh(gt[c2]);
                        }
                }
                st.put("bridge_z", z, {T, W});
                const int nleft = (int) cfg.left_ids.size();
                const std::vector<float>& soft = G.f("o4.soft");
                std::vector<float> rws((size_t) (nleft + T + (cfg.n_soft - nleft)) * W);
                for (int i = 0; i < nleft; ++i) for (int c2 = 0; c2 < W; ++c2) rws[(size_t) i * W + c2] = soft[(size_t) i * W + c2];
                for (int t = 0; t < T; ++t) for (int c2 = 0; c2 < W; ++c2) rws[(size_t) (nleft + t) * W + c2] = z[(size_t) t * W + c2];
                for (int i = nleft; i < cfg.n_soft; ++i) for (int c2 = 0; c2 < W; ++c2) rws[(size_t) (nleft + T + (i - nleft)) * W + c2] = soft[(size_t) i * W + c2];
                rows = std::move(rws);
                st.put("sve3_rows", rows, {(int64_t) (nleft + T + (cfg.n_soft - nleft)), W});
            }
            const auto t2 = std::chrono::steady_clock::now();
            const int n_rows = (int) rows.size() / cfg.bridge_width;
            for(float v: rows) if(!std::isfinite(v)) throw std::runtime_error("nonfinite output");
            if (!write_sve3(job.second, rows, n_rows, cfg)) { std::fprintf(stderr, "cannot write %s\n", job.second.c_str()); return 4; }
            if (!dump.empty()) { std::string derr; dump_stages(dump, st, derr); if (!derr.empty()) std::fprintf(stderr, "%s\n", derr.c_str()); }
            const double mel_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double net_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            if (json_out)
                std::printf("{\"samples\":%d,\"feature_lens\":%d,\"audio_tokens\":%d,\"sve3_rows\":%d,\"width\":%d,"
                            "\"inject_layer\":%d,\"backend\":\"%s\",\"mel_ms\":%.1f,\"net_ms\":%.1f}\n",
                            (int) pcm.size(), flen, ch.n_pool, n_rows, cfg.bridge_width, cfg.inject_layer,
                            gpu_backend ? "gpu" : "cpu", mel_ms, net_ms);
            else
                std::printf("[audio] %s: %zu samples (%.2f s) -> feature_lens=%d -> %d audio tokens -> SVE3 %d x %d at layer %d (%s: mel %.0f ms, nets %.0f ms)\n",
                            job.first.c_str(), pcm.size(), pcm.size() / 16000.0, flen, ch.n_pool, n_rows, cfg.bridge_width, cfg.inject_layer,
                            gpu_backend ? "gpu" : "cpu", mel_ms, net_ms);
            std::fflush(stdout);
        } while (serve);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}



