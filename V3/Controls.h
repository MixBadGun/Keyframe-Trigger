#pragma once
#include "Log.h"

// Labels and menu strings have static storage; AE can retain menu pointers.
// Windows AE reads them in the system ANSI code page, so the UTF-8 literal is
// converted once per string and kept in `app` for AE to reference.
struct KTText { const char* en; const char* zh; const char* ja; const char* ko; char app[100]; bool converted; };
static char* label(KTText& t) {
    if (!t.converted) {
        const char* src = t.en;
#if defined(KTRIGGER_TRACE_LOG) && !defined(_WIN32)
        if (!KTAsciiMode())
#endif
        if (!std::strcmp(lang_tagZ, "zh_CN")) src = t.zh;
        else if (!std::strcmp(lang_tagZ, "ja_JP")) src = t.ja;
        else if (!std::strcmp(lang_tagZ, "ko_KR")) src = t.ko;
        KT_AppString(src, t.app, sizeof(t.app));
        t.converted = true;
    }
    return t.app;
}

// Some SDK revisions rename the buffer but keep the same parameter ABI.
template<class T> static auto controlName(T& p, int) -> decltype(&p.name[0]) { return p.name; }
template<class T> static auto controlName(T& p, long) -> decltype(&p.name_do_not_use_directly[0]) {
    return p.name_do_not_use_directly;
}

static PF_Err AddControls(PF_InData* in_data) {
    PF_ParamDef def{};
    const auto fold = PF_ParamFlag_START_COLLAPSED;
    const auto button = PF_ParamFlag_SUPERVISE | PF_ParamFlag_CANNOT_TIME_VARY;
    KT_LOG("AddControls: begin");
#define TXT(en,zh,ja,ko) ([]() -> char* { static KTText t{en,zh,ja,ko}; return label(t); }())
#define NUMBER(id, title, lo, hi, initial, precision) \
    do { KT_LOG("AddControls: float id=%d", (int)(id)); \
         PF_ADD_FLOAT_SLIDERX(title, lo, hi, lo, hi, initial, precision, 0, 0, id); } while(0)
#define DECIMAL(id, title, lo, hi, initial) NUMBER(id, title, lo, hi, initial, PF_Precision_HUNDREDTHS)
#define END_GROUP(id) do { KT_LOG("AddControls: end group id=%d", (int)(id)); \
                           AEFX_CLR_STRUCT(def); PF_END_TOPIC(id); } while(0)

    KT_LOG("AddControls: checkbox id=%d", (int)KT_ENABLE);
    PF_ADD_CHECKBOXX(TXT("Enable clone extensions","启用克隆扩展","拡張を有効化","확장 활성화"), false, PF_ParamFlag_SUPERVISE, KT_ENABLE);
    KT_LOG("AddControls: topic id=%d", (int)KT_LIFE_GROUP);
    PF_ADD_TOPICX(TXT("Lifetime and playback","生命周期与播放","寿命と再生","수명 및 재생"), fold, KT_LIFE_GROUP);
    DECIMAL(KT_ALPHA, TXT("Opacity (%)","不透明度 (%)","不透明度 (%)","불투명도 (%)"), 0, 100, 100);
    DECIMAL(KT_FADE_IN, TXT("Fade in (s)","淡入 (秒)","フェードイン (秒)","페이드 인 (초)"), 0, 60, 0);
    DECIMAL(KT_FADE_OUT, TXT("Fade out (s)","淡出 (秒)","フェードアウト (秒)","페이드 아웃 (초)"), 0, 60, 0);
    DECIMAL(KT_LIFE, TXT("Lifetime (s, 0 = max)","寿命 (秒，0 为上限)","寿命 (秒、0 は上限)","수명 (초, 0 = 최대)"), 0, 3600, 0);
    DECIMAL(KT_STAGGER, TXT("Delay per copy (s)","逐个延迟 (秒)","順次遅延 (秒)","개별 지연 (초)"), 0, 60, 0);
    KT_LOG("AddControls: popup id=%d", (int)KT_PLAY);
    PF_ADD_POPUPX(TXT("Playback","播放方式","再生方式","재생 방식"),5,1,
        TXT("Original|Loop|Reverse|Ping-pong|Hold last","原始|循环|倒放|乒乓|末帧保持",
            "元の動作|ループ|逆再生|往復|最終フレーム保持","기본|반복|역재생|왕복|마지막 프레임 유지"),PF_ParamFlag_SUPERVISE,KT_PLAY);
    DECIMAL(KT_CLIP, TXT("Clip length (s)","片段长度 (秒)","区間の長さ (秒)","클립 길이 (초)"), .01, 3600, 1);
    END_GROUP(KT_LIFE_END);

    KT_LOG("AddControls: topic id=%d", (int)KT_RAND_GROUP);
    PF_ADD_TOPICX(TXT("Seeded variation","固定种子随机","ランダム変化","시드 랜덤"), fold, KT_RAND_GROUP);
    NUMBER(KT_SEED, TXT("Seed","随机种子","シード","시드"), 0, 999999, 1, PF_Precision_INTEGER);
    DECIMAL(KT_JITTER_X, TXT("X spread (px)","水平随机 (px)","X 変動 (px)","X 변동 (px)"),0,4096,0);
    DECIMAL(KT_JITTER_Y, TXT("Y spread (px)","垂直随机 (px)","Y 変動 (px)","Y 변동 (px)"),0,4096,0);
    DECIMAL(KT_JITTER_ANGLE, TXT("Rotation spread (deg)","旋转随机 (度)","回転変動 (度)","회전 변동 (도)"),0,360,0);
    DECIMAL(KT_JITTER_SCALE, TXT("Scale spread (%)","缩放随机 (%)","拡大率変動 (%)","크기 변동 (%)"),0,100,0);
    DECIMAL(KT_JITTER_RATE, TXT("Speed spread (%)","速率随机 (%)","速度変動 (%)","속도 변동 (%)"),0,100,0);
    END_GROUP(KT_RAND_END);

    KT_LOG("AddControls: topic id=%d", (int)KT_POOL_GROUP);
    PF_ADD_TOPICX(TXT("Source pool","素材池","素材プール","소스 풀"), fold, KT_POOL_GROUP);
    KT_LOG("AddControls: popup id=%d", (int)KT_POOL);
    PF_ADD_POPUPX(TXT("Selection","素材选择","選択","선택"),4,1,
        TXT("Original|Sequential|Random|Controller (1-based)","原始|按顺序|随机|控制器 (从 1 开始)",
            "元の動作|順番|ランダム|制御値 (1 から)","기본|순서|랜덤|컨트롤러 (1부터)"),PF_ParamFlag_SUPERVISE,KT_POOL);
    KT_LOG("AddControls: layer id=%d", (int)KT_LAYER_3);
    AEFX_CLR_STRUCT(def); PF_ADD_LAYER(TXT("Source 3","素材 3","素材 3","소스 3"),PF_LayerDefault_NONE,KT_LAYER_3);
    KT_LOG("AddControls: layer id=%d", (int)KT_LAYER_4);
    AEFX_CLR_STRUCT(def); PF_ADD_LAYER(TXT("Source 4","素材 4","素材 4","소스 4"),PF_LayerDefault_NONE,KT_LAYER_4);
    KT_LOG("AddControls: layer id=%d", (int)KT_LAYER_5);
    AEFX_CLR_STRUCT(def); PF_ADD_LAYER(TXT("Source 5","素材 5","素材 5","소스 5"),PF_LayerDefault_NONE,KT_LAYER_5);
    KT_LOG("AddControls: layer id=%d", (int)KT_LAYER_6);
    AEFX_CLR_STRUCT(def); PF_ADD_LAYER(TXT("Source 6","素材 6","素材 6","소스 6"),PF_LayerDefault_NONE,KT_LAYER_6);
    END_GROUP(KT_POOL_END);

    KT_LOG("AddControls: topic id=%d", (int)KT_LAYOUT_GROUP);
    PF_ADD_TOPICX(TXT("Arrangement","排列","配置","배치"), fold, KT_LAYOUT_GROUP);
    KT_LOG("AddControls: popup id=%d", (int)KT_LAYOUT);
    PF_ADD_POPUPX(TXT("Layout","排列模式","配置モード","배치 모드"),5,1,
        TXT("Original|Grid|Circle|Spiral|Mask path","原始|网格|圆形|螺旋|蒙版路径",
            "元の動作|グリッド|円|らせん|マスクパス","기본|격자|원|나선|마스크 경로"),PF_ParamFlag_SUPERVISE,KT_LAYOUT);
    NUMBER(KT_SLOTS,TXT("Columns / points","列数 / 点数","列数 / 点数","열 / 점 수"),1,1024,8,PF_Precision_INTEGER);
    DECIMAL(KT_SPACING_X,TXT("Column spacing (px)","列间距 (px)","列間隔 (px)","열 간격 (px)"),-4096,4096,120);
    DECIMAL(KT_SPACING_Y,TXT("Row spacing (px)","行间距 (px)","行間隔 (px)","행 간격 (px)"),-4096,4096,120);
    DECIMAL(KT_RADIUS,TXT("Radius (px)","半径 (px)","半径 (px)","반지름 (px)"),0,8192,250);
    DECIMAL(KT_PHASE,TXT("Start angle (deg)","起始角度 (度)","開始角度 (度)","시작 각도 (도)"),-360,360,0);
    DECIMAL(KT_GROWTH,TXT("Growth per turn (px)","每圈增量 (px)","一周の増加量 (px)","회전당 증가 (px)"),-4096,4096,100);
    KT_LOG("AddControls: path id=%d", (int)KT_MASK);
    AEFX_CLR_STRUCT(def);
    def.param_type = PF_Param_PATH;
    std::snprintf(controlName(def,0),32,"%s",TXT("Mask path","蒙版路径","マスクパス","마스크 경로"));
    def.uu.id = KT_MASK;
    const PF_Err err = PF_ADD_PARAM(in_data,-1,&def);
    KT_LOG("AddControls: path id=%d err=%d", (int)KT_MASK, (int)err);
    if (err) return err;
    END_GROUP(KT_LAYOUT_END);

#ifdef KTRIGGER_CUDA
    // One package carries both renderers. The choice is per effect instance and
    // is saved with the project; CPU stays the default for existing projects.
    KT_LOG("AddControls: popup id=%d", (int)KT_RENDERER);
    PF_ADD_POPUPX(TXT("Renderer","渲染方式","レンダラー選択","렌더 방식"),2,1,
        TXT("CPU|GPU (CUDA)","CPU|GPU (CUDA)","CPU|GPU (CUDA)","CPU|GPU (CUDA)"),
        PF_ParamFlag_SUPERVISE | PF_ParamFlag_CANNOT_TIME_VARY,KT_RENDERER);
#endif
#ifdef KTRIGGER_DIAGNOSTICS
    KT_LOG("AddControls: topic id=%d", (int)KT_STATUS_GROUP);
    PF_ADD_TOPICX(TXT("Render diagnostics","渲染诊断","描画診断","렌더 진단"), fold, KT_STATUS_GROUP);
    KT_LOG("AddControls: button id=%d", (int)KT_ROUTE);
    PF_ADD_BUTTON("-",TXT("Renderer","渲染器","レンダラー","렌더러"),PF_PUI_DISABLED,button,KT_ROUTE);
    KT_LOG("AddControls: button id=%d", (int)KT_REASON);
    PF_ADD_BUTTON("-",TXT("Status","状态","状態","상태"),PF_PUI_DISABLED,button,KT_REASON);
    KT_LOG("AddControls: button id=%d", (int)KT_ACTIVE);
    PF_ADD_BUTTON("-",TXT("Active / sources","活动 / 源帧","有効 / 素材","활성 / 소스"),PF_PUI_DISABLED,button,KT_ACTIVE);
    KT_LOG("AddControls: button id=%d", (int)KT_REUSE);
    PF_ADD_BUTTON("-",TXT("Index / GPU hits","索引 / GPU 命中","索引 / GPU","인덱스 / GPU"),PF_PUI_DISABLED,button,KT_REUSE);
    KT_LOG("AddControls: button id=%d", (int)KT_REFRESH);
    PF_ADD_BUTTON(" ",TXT("Refresh stats","刷新统计","情報を更新","통계 갱신"),0,button,KT_REFRESH);
    END_GROUP(KT_STATUS_END);
#endif
#undef END_GROUP
#undef DECIMAL
#undef NUMBER
#undef TXT
    KT_LOG("AddControls: done");
    return PF_Err_NONE;
}
