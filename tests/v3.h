// Regression cases for the v3 controls, history reuse and AE row workers.
#pragma once
#include <atomic>

void cacheTests() {
    host = Host{};
    in = PF_InData{&host};
    in.token = 301;
    in.current_time = 19999;
    host.keys.resize(10000);
    for (int i=0; i<10000; ++i) host.keys[i] = i*2;
    host.copies = 100;
    host.flip = true;
    host.offset = 1;
    host.pingpong = true;
    auto cold = plan();
    const int reads = host.reads;
    auto reset = [] { host.reads = host.checkins = host.timeCalls = 0; };
    reset();
    ++in.current_time;
    auto warm = plan();
    assert(warm.status.indexHits == 9999 && host.reads == 19 && host.timeCalls == 2);
    printf("Prefix reuse: %d -> %d parameters; %zu cached triggers\n", reads, host.reads, warm.status.indexHits);
    assert(warm.draws.size() == cold.draws.size());
    assert(warm.draws[0].matrix.mat[0][0] == 1 && warm.sources[0].time == 2);
    auto checkCold = [] {
        const auto current = plan();
        assert(current.status.indexHits == 0);
        in.token = 0;
        const auto fresh = plan();
        in.token = 301;
        assert(fresh.draws.size() == current.draws.size());
        for (size_t i=0; i<fresh.draws.size(); ++i)
            assert(!std::memcmp(&fresh.draws[i].matrix,&current.draws[i].matrix,sizeof(PF_FloatMatrix)));
        return current.draws[0].matrix.mat[0][0];
    };
    host.copiesAt[10] = 101; ++host.generation; // expression edit
    assert(checkCold() == -1);
    host.keys[5] = 11; ++host.generation; // same-value trigger moved
    assert(checkCold() == 1);
    host.keys[5] = 10; ++host.generation; // undo
    assert(checkCold() == -1);
    host.invalid = true;
    assert(checkCold() == -1);
    host.invalid = false;
    in.token = 302;
    assert(!plan().status.indexHits);
    kt::retire(301); kt::retire(302);

    // Deliberately overlap fills with different endpoints on one instance.
    std::array<std::thread,4> threads;
    for (int n=0; n<4; ++n) threads[n] = std::thread([n] {
        Host h;
        for (int j=1; j<=1200; ++j) h.keys.push_back(j);
        h.offset=1; h.copies=3; h.limit=1;
        AEGP_SuiteHandler api;
        api.callbacks = &h;
        PF_InData data{&h}; data.token=303; data.current_time=1000+n*50;
        for (int j=0; j<8; ++j) {
            LayerPack p{};
            assert(!CalcLayerPack(&data,api,p));
            assert(p.draws.size()==1);
            assert(p.draws[0].matrix.mat[2][0] == ((data.current_time+1)*3-1)%10);
            ++data.current_time;
        }
    });
    for (auto& t : threads) t.join();
    kt::retire(303);
    in = PF_InData{&host};
}

void features() {
    host = Host{};
    host.copies = 4; host.sequence = 1;
    host.settings = {{KT_ALPHA,35}, {KT_JITTER_RATE,50}, {KT_LAYOUT,3}};
    auto original = plan();
    assert(original.draws[0].opacity == 1 && original.draws[0].repeats == 4);
    host.extended = true;
    host.settings = {{KT_ALPHA,80}, {KT_FADE_IN,2}, {KT_LIFE,2}, {KT_FADE_OUT,.5}, {KT_STAGGER,.2}};
    auto p = plan();
    assert(p.draws.size()==4 && std::abs(p.draws[0].opacity-.4)<1e-6);
    assert(std::abs(p.draws[3].opacity-.16)<1e-6 && p.sources.back().time==12);
    in.current_time = 60;
    p = plan();
    assert(p.draws.size()==3 && std::abs(p.draws[0].opacity-.288)<1e-6);
    in.current_time = 30;
    host.limit=1; host.settings={{KT_STAGGER,1}};
    in.current_time=2;
    assert(plan().sources[0].time==2); // Future clones cannot evict the first.
    in.current_time=30;
    assert(plan().sources[0].time==0);
    host.limit=100;
    host.settings = {{KT_ALPHA,50}};
    Request req{{{0,0,64,64}},8};
    host.solid = true;
    renderStack(req,false);
    assert(host.draws.size()==4 && host.lastOpacity==128);

    host.settings = {{KT_CLIP,1}, {KT_PLAY,2}};
    assert(plan().sources.front().time==0);
    host.settings[KT_PLAY]=3; in.current_time=3;
    assert(plan().sources.front().time==26);
    in.current_time=30;
    assert(plan().draws.empty());
    host.settings[KT_PLAY]=4;
    assert(plan().sources.front().time==28);
    host.settings[KT_PLAY]=5;
    assert(plan().sources.front().time==29);
    host.settings[KT_PLAY]=4; host.settings[KT_CLIP]=.01;
    assert(plan().sources.front().time==0);

    host.settings = {{KT_POOL,2}};
    host.second = true; host.layers = {KT_LAYER_4,KT_LAYER_6};
    p = plan();
    assert(p.sources.size()==4 && p.sources[0].layer==0 && p.sources[1].layer==28 &&
        p.sources[2].layer==KT_LAYER_4 && p.sources[3].layer==KT_LAYER_6);
    host.settings[KT_POOL]=4;
    assert(plan().sources.front().layer==28); // Controller value is 2.
    host.world.width=128;
    host.world.height=96;
    PF_OutData out{};
    PF_ParamDef mainInput{};
    mainInput.u.ld.extent_hint={0,0,64,64};
    PF_ParamDef* params[]={&mainInput};
    assert(!FrameSetup(&in,&out,params,nullptr));
    assert(out.width==128 && out.height==96);
    in.frame_data=out.frame_data;
    assert(!FrameSetdown(&in,&out));
    in.frame_data=nullptr;
    host.settings = {{KT_POOL,3},{KT_SEED,42},{KT_JITTER_X,100},{KT_JITTER_Y,80},
                     {KT_JITTER_ANGLE,80},{KT_JITTER_SCALE,50},{KT_JITTER_RATE,65}};
    auto a=plan(); auto b=plan();
    assert(a.sources.size()>1 && a.draws.size()==4);
    for (size_t i=0; i<a.draws.size(); ++i) {
        assert(!std::memcmp(&a.draws[i].matrix,&b.draws[i].matrix,sizeof(PF_FloatMatrix)));
        assert(a.sources[a.draws[i].source].time==b.sources[b.draws[i].source].time);
        assert(a.sources[a.draws[i].source].layer==b.sources[b.draws[i].source].layer);
    }
    host.limit=1; p=plan();
    assert(!std::memcmp(&p.draws[0].matrix,&a.draws[3].matrix,sizeof(PF_FloatMatrix)));
    host.settings[KT_SEED]=44;
    assert(plan().draws[0].matrix.mat[2][0]!=p.draws[0].matrix.mat[2][0]);

    host.limit=100;
    host.settings={{KT_LAYOUT,2},{KT_SLOTS,2},{KT_SPACING_X,20},{KT_SPACING_Y,40}};
    p=plan();
    assert(p.draws[3].matrix.mat[2][0]==20 && p.draws[3].matrix.mat[2][1]==40);
    host.settings={{KT_LAYOUT,3},{KT_SLOTS,4},{KT_RADIUS,60}};
    assert(std::abs(plan().draws[1].matrix.mat[2][1]-60)<1e-6);
    host.settings[KT_LAYOUT]=4; host.settings[KT_GROWTH]=80;
    assert(std::abs(plan().draws[1].matrix.mat[2][1]-80)<1e-6);
    host.settings={{KT_LAYOUT,5},{KT_MASK,1},{KT_SLOTS,3}};
    p=plan();
    assert(p.draws[1].matrix.mat[2][0]==40 && p.draws[1].matrix.mat[2][1]==10);
    assert(p.draws[2].matrix.mat[2][1]==60 && !host.segments && !host.paths);
    puts("PASS: extension defaults, envelope, time modes, pool, deterministic variation and layouts");
}

int workers(int count, void* job, Worker callback) {
    std::atomic<int> err{0};
    std::thread threads[4];
    for (int n=0; n<4; ++n) threads[n]=std::thread([&,n] {
        for (int i=n; i<count && !err; i+=4) {
            const int result=callback(job,n,i,count);
            if (result) err=result;
        }
    });
    for (auto& t:threads) t.join();
    return err;
}

template<class T> void parallelPixels(int depth,T maximum) {
    host=Host{};
    in=PF_InData{&host};
    in.token=400; in.quality=PF_Quality_HI;
    host.extended=true; host.settings[KT_ALPHA]=50;
    host.copies=2; host.sequence=1;
    host.iterate_generic=workers;
    constexpr int w=256,h=192,pitch=w*4+8;
    host.content=host.maxBounds={0,0,w,h};
    // Straight alpha: half opacity twice gives 75% coverage of the full color.
    std::vector<T> src(pitch*h,maximum), dst(pitch*h,T(0));
    host.world={src.data(),w,h,int(pitch*sizeof(T)),0,0};
    host.output={dst.data(),w,h,int(pitch*sizeof(T)),0,0};
    renderStack({{{0,0,w,h}},depth},false);
    assert(host.draws.empty());
    for (int y=0; y<h; ++y) {
        for (int i=0;i<w*4;++i)
            assert(std::abs(double(dst[y*pitch+i])-(i%4 ? 1. : .75)*maximum) <= (depth==32 ? 1e-6 : 1.));
        for (int i=w*4; i<pitch; ++i) assert(dst[y*pitch+i]==T(0));
    }
    PF_ParamDef controls[SKELETON_NUM_PARAMS]{};
    PF_ParamDef* params[SKELETON_NUM_PARAMS]{};
    for (int j=0;j<SKELETON_NUM_PARAMS;++j) params[j]=&controls[j];
    assert(!Readouts(&in,params));
    assert(host.ui[KT_ROUTE].find("CPU MT")==0 && host.ui[KT_ACTIVE]=="2 / 1");
    PF_OutData out{};
    in.sequence_data=host.host_new_handle(sizeof(InstanceId));
    assert(!ReleaseSequence(&in,&out) && !host.handles);
    in=PF_InData{&host};
}

void v3() {
    cacheTests();
    features();
    parallelPixels<unsigned char>(8,255);
    parallelPixels<unsigned short>(16,32768);
    parallelPixels<float>(32,1.f);
    puts("PASS: concurrent prefix cache, row workers and render diagnostics");
}
