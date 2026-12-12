#pragma once

namespace kt {
struct Point { double x,y; };
struct Layout {
    int mode = 1, slots = 1;
    double dx = 0, dy = 0, radius = 0, phase = 0, growth = 0;
    double xScale = 1, yScale = 1;
    std::vector<Point> path;

    Point position(std::int64_t index, double anchorX, double anchorY) const {
        const int col = int(index % slots);
        const auto row = index / slots;
        if (mode == 2) return {col * dx*xScale, double(row)*dy*yScale};
        if (mode == 3 || mode == 4) {
            const double angle = (phase/180.0 + 2.0*col/slots)*PF_PI;
            const double r = radius + (mode == 4 ? double(index)*growth/slots : 0);
            return {r*std::cos(angle)*xScale, r*std::sin(angle)*yScale};
        }
        if (mode == 5 && !path.empty())
            return {path[col].x*xScale-anchorX, path[col].y*yScale-anchorY};
        return {};
    }
};

// Use AE's actual Bezier arc lengths, not the vertex indices or a straight
// line through the vertices. Open paths include both endpoints; closed ones
// omit the duplicate terminal point.
static PF_Err ReadPath(PF_InData* in, AEGP_SuiteHandler& suites, PF_PathID id, Layout& layout) {
    if (id == PF_PathID_NONE) return PF_Err_NONE;
    auto query = suites.PathQuerySuite1();
    auto data = suites.PathDataSuite1();
    const auto ref = in->effect_ref;
    PF_PathOutlinePtr path = nullptr;
    PF_Err err = query->PF_CheckoutPath(ref,id,in->current_time,in->time_step,in->time_scale,&path);
    if (err) return err;
    if (!path) return query->PF_CheckinPath(ref,id,false,path);
    PF_Boolean open = false;
    A_long n = 0;
    struct Segment { PF_PathSegPrepPtr prep; double length; };
    std::vector<Segment> segments;
    err = data->PF_PathIsOpen(ref,path,&open);
    if (!err) err = data->PF_PathNumSegments(ref,path,&n);
    if (!err && n > 0) {
        try {
            segments.resize(n);
            layout.path.reserve(layout.slots);
        } catch (const std::bad_alloc&) {
            query->PF_CheckinPath(ref,id,false,path);
            return PF_Err_OUT_OF_MEMORY;
        }
        double total = 0;
        for (A_long j=0; !err && j<n; ++j) {
            auto& seg = segments[j];
            err = data->PF_PathPrepareSegLength(ref,path,j,32,&seg.prep);
            if (!err) err = data->PF_PathGetSegLength(ref,path,j,&seg.prep,&seg.length);
            total += seg.length;
        }
        int j = 0;
        double start = 0;
        const int steps = (open && layout.slots > 1) ? layout.slots-1 : layout.slots;
        for (int i=0; !err && total>0 && i<layout.slots; ++i) {
            const double dist = total*i/steps;
            while (j+1<n && (segments[j].length<=0 || dist>start+segments[j].length))
                start += segments[j++].length;
            Point pt{};
            const double local = (std::max)(0.,(std::min)(dist-start,segments[j].length));
            err = data->PF_PathEvalSegLength(ref,path,&segments[j].prep,j,local,&pt.x,&pt.y);
            if (!err) layout.path.push_back(pt);
        }
        for (int i=0; i<n; ++i) if (segments[i].prep) {
            PF_Err cleanup = data->PF_PathCleanupSegLength(ref,path,i,&segments[i].prep);
            if (!err) err = cleanup;
        }
    }
    const auto checkin = query->PF_CheckinPath(ref,id,false,path);
    return err ? err : checkin;
}

static PF_Err ReadLayout(PF_InData* in, AEGP_SuiteHandler& suites, Samples& s, Layout& l) {
    const auto t = in->current_time;
    l.xScale = double(in->downsample_x.num)/in->downsample_x.den;
    l.yScale = double(in->downsample_y.num)/in->downsample_y.den;
    l.mode = s.menu(KT_LAYOUT,t);
    if (l.mode == 1) return s.err;
    l.slots = (std::max)(1,(std::min)(1024,int(s.slider(KT_SLOTS,t))));
    if (l.mode == 2) {
        l.dx = s.slider(KT_SPACING_X,t);
        l.dy = s.slider(KT_SPACING_Y,t);
    } else if (l.mode == 3 || l.mode == 4) {
        l.radius = s.slider(KT_RADIUS,t);
        l.phase = s.slider(KT_PHASE,t);
        if (l.mode == 4) l.growth = s.slider(KT_GROWTH,t);
    } else if (l.mode == 5) {
        const auto id = s.mask(t);
        if (!s.err) return ReadPath(in,suites,id,l);
    }
    return s.err;
}

// A counter-based generator keeps each property independent of traversal
// order, tile, frame, and eviction by the on-screen cap.
static std::uint32_t mix(std::uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
struct Variation {
    std::uint32_t key;
    double unit(unsigned channel) const {
        return mix(key + channel*0x9e3779b9u) / 4294967296.0;
    }
    double offset(unsigned channel) const { return unit(channel)*2 - 1; }
};

struct Birth {
    double opacity = 1, fadeIn = 0, fadeOut = 0, life = 0, clip = 1;
    double x = 0, y = 0, rotation = 0, scale = 0, rate = 0;
    int play = 1, pool = 1;
    std::uint32_t seed = 0;
    void envelope(Samples& s, A_long t) {
        opacity = s.slider(KT_ALPHA,t)/100;
        fadeIn = s.slider(KT_FADE_IN,t);
        fadeOut = s.slider(KT_FADE_OUT,t);
        life = s.slider(KT_LIFE,t);
    }
    void read(Samples& s, A_long t) {
        envelope(s,t);
        play = s.menu(KT_PLAY,t);
        if (play != 1) clip = s.slider(KT_CLIP,t);
        pool = s.menu(KT_POOL,t);
        seed = static_cast<std::uint32_t>(s.slider(KT_SEED,t));
        x = s.slider(KT_JITTER_X,t);
        y = s.slider(KT_JITTER_Y,t);
        rotation = s.slider(KT_JITTER_ANGLE,t);
        scale = s.slider(KT_JITTER_SCALE,t)/100;
        rate = s.slider(KT_JITTER_RATE,t)/100;
    }
    bool varies() const { return x || y || rotation || scale || rate || pool==2 || pool==3; }
    double alpha(double age, double maximum) const {
        const double stop = life>0 ? (std::min)(life,maximum) : maximum;
        if (age < 0 || age > stop) return 0;
        const double up = fadeIn>0 ? (std::min)(1.,age/fadeIn) : 1;
        const double down = fadeOut>0 ? (std::min)(1.,(stop-age)/fadeOut) : 1;
        return opacity*up*down;
    }
};
static double wrap(double value, double interval) {
    const double rem = std::fmod(value,interval);
    return rem < 0 ? rem+interval : rem;
}

// start is always a source tick. The clip length is explicit so nested
// compositions, time-remapped layers and stills share the same boundaries.
static double sourceTick(const Birth& b, double start, double elapsed, double speed,
                         double timeScale, double step) {
    const double delta = elapsed*speed;
    if (b.play == 1) return start+delta;
    step = (std::max)(1.,std::abs(step));
    const double span = (std::max)(1.,std::round(b.clip*timeScale/step))*step;
    const double last = span-step;
    if (b.play == 2) return start+wrap(delta,span);
    if (b.play == 3) return std::abs(delta)>last ? -1 : start+last-std::abs(delta);
    if (b.play == 4) return start+(last>0 ? last-std::abs(wrap(delta,2*last)-last) : 0);
    return start+(std::max)(0.,(std::min)(last,delta));
}
}
