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

template<class T, unsigned max>
static void integerPixel(const Band& b, const unsigned char* src, unsigned char* dst) {
    T s[4], d[4];
    std::memcpy(s, src, sizeof(s));
    std::memcpy(d, dst, sizeof(d));
    const auto a = unsigned(std::lround(b.opacity*max));
    for (auto& c : s) c = T((unsigned(c)*a+max/2)/max);
    if (!(s[0] || s[1] || s[2] || s[3])) return;
    for (int i=0; i<b.repeats; ++i) {
        const auto* front = b.behind ? d : s;
        const auto* back = b.behind ? s : d;
        const unsigned inv = max-(std::min)(max,unsigned(front[0]));
        for (int k=0; k<4; ++k)
            d[k] = T((std::min)(max,unsigned(front[k])+(unsigned(back[k])*inv+max/2)/max));
        if (!inv) break;
    }
    std::memcpy(dst,d,sizeof(d));
}

static void floatPixel(const Band& b, const unsigned char* src, unsigned char* dst) {
    float s[4], d[4];
    std::memcpy(s,src,sizeof(s));
    std::memcpy(d,dst,sizeof(d));
    for (float& c:s) c *= b.opacity;
    if (!(s[0] || s[1] || s[2] || s[3])) return;
    for (int i=0; i<b.repeats; ++i) {
        const auto* front = b.behind ? d : s;
        const auto* back = b.behind ? s : d;
        const float inv = 1.f-front[0];
        for (int k=0; k<4; ++k) d[k] = front[k]+back[k]*inv;
        if (inv == 0) break;
    }
    std::memcpy(dst,d,sizeof(d));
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
