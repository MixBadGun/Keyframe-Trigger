#pragma once

namespace kt {
// Host-managed worker threads share the AE render budget with MFR. Each job
// owns a disjoint set of rows. Calls for consecutive draws remain ordered.
struct Band {
    PF_InData* in;
    const PF_EffectWorld* src;
    PF_EffectWorld* dst;
    PF_Rect rect;
    int sx, sy, depth, repeats;
    float opacity;
    bool behind;
};

// AE worlds hold straight (unmatted) colors, alpha first. Opacity therefore
// scales alpha only, and the colors are weighted by alpha while blending.
// Stacking the same pixel n times only raises its coverage: 1-(1-a)^n.
static bool overStraight(const Band& b, float sa, float da, const float* s, float* d) {
    sa *= b.opacity;
    if (!(sa > 0)) return false;
    if (b.repeats > 1 && sa < 1) {
        float through = 1-sa;
        if (b.repeats <= 4) for (int i=1; i<b.repeats; ++i) through *= 1-sa;
        else through = std::pow(through,float(b.repeats));
        sa = 1-through;
    }
    // Weights of the clone and of the existing output in the result.
    const float ws = b.behind ? sa*(1-da) : sa;
    const float wd = b.behind ? da : da*(1-sa);
    const float alpha = ws+wd;
    if (!(alpha > 0) || ws == 0) return false;
    for (int k=1; k<4; ++k) d[k] = (s[k]*ws + d[k]*wd)/alpha;
    d[0] = alpha;
    return true;
}

template<class T, unsigned max>
static void integerPixel(const Band& b, const unsigned char* src, unsigned char* dst) {
    T s[4], d[4];
    std::memcpy(s, src, sizeof(s));
    if (!s[0]) return;
    std::memcpy(d, dst, sizeof(d));
    float fs[4], fd[4];
    for (int k=0; k<4; ++k) { fs[k] = float(s[k]); fd[k] = float(d[k]); }
    if (!overStraight(b, fs[0]/max, fd[0]/max, fs, fd)) return;
    d[0] = T((std::min)(float(max), fd[0]*max+.5f));
    for (int k=1; k<4; ++k) d[k] = T((std::min)(float(max), fd[k]+.5f));
    std::memcpy(dst,d,sizeof(d));
}

static void floatPixel(const Band& b, const unsigned char* src, unsigned char* dst) {
    float s[4], d[4];
    std::memcpy(s,src,sizeof(s));
    std::memcpy(d,dst,sizeof(d));
    if (overStraight(b, s[0], d[0], s, d)) std::memcpy(dst,d,sizeof(d));
}

static PF_Err blendRows(void* ptr, A_long thread, A_long part, A_long parts) {
    const auto& b = *static_cast<const Band*>(ptr);
    const auto bytes = PixelBytes(b.depth);
    const A_long height = b.rect.bottom-b.rect.top;
    const auto begin = A_long(std::int64_t(height)*part/parts);
    const auto end = A_long(std::int64_t(height)*(part+1)/parts);
    for (int y=begin; y<end; ++y) {
        if (!thread && (y-begin)%8 == 0) {
            const auto err = PF_ABORT(b.in);
            if (err) return err;
        }
        const auto* src = reinterpret_cast<const unsigned char*>(b.src->data) +
            size_t(b.sy+y)*b.src->rowbytes + b.sx*bytes;
        auto* dst = reinterpret_cast<unsigned char*>(b.dst->data) +
            size_t(b.rect.top+y)*b.dst->rowbytes + b.rect.left*bytes;
        for (int x=b.rect.left; x<b.rect.right; ++x,src+=bytes,dst+=bytes) {
            if (b.depth == 8) integerPixel<unsigned char,255>(b,src,dst);
            else if (b.depth == 16) integerPixel<unsigned short,32768>(b,src,dst);
            else floatPixel(b,src,dst);
        }
    }
    return PF_Err_NONE;
}

static bool parallel(PF_InData* in, PF_EffectWorld* src, PF_EffectWorld* dst,
                     const PF_Rect& r, const PF_FloatMatrix& m, int depth,
                     const Draw& draw, bool behind, PF_Err& err) {
    const auto rows = r.bottom-r.top;
    const double work = double(rows)*(r.right-r.left)*draw.repeats;
    if (!in->utils->iterate_generic || rows < 8 || work < 65536 ||
        src->data == dst->data || src->rowbytes <= 0 || dst->rowbytes <= 0 ||
        in->quality != PF_Quality_HI || (depth!=8 && depth!=16 && depth!=32)) return false;
    const double sx = r.left-m.mat[2][0], sy = r.top-m.mat[2][1];
    if (sx<0 || sy<0 || sx+r.right-r.left>src->width || sy+rows>src->height ||
        PixelBytes(depth)*src->width > size_t(src->rowbytes) ||
        PixelBytes(depth)*dst->width > size_t(dst->rowbytes)) return false;
    Band job{in,src,dst,r,int(sx),int(sy),depth,draw.repeats,draw.opacity,behind};
    const A_long slices = (std::min)(A_long(64),A_long((rows+3)/4));
    err = in->utils->iterate_generic(slices,&job,blendRows);
    return true;
}
}
