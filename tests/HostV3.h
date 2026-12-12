#pragma once
#include <thread>
#include <array>
#include <cstdint>
using A_Boolean = bool;
using A_u_char = unsigned char;
using A_u_short = unsigned short;
using InstanceId = std::uint64_t;
using PF_PathID = unsigned;
using PF_PathOutlinePtr = void*;
using PF_PathSegPrepPtr = void*;
struct PF_State { unsigned value; };
struct PF_UserChangedParamExtra { int param_index; };
constexpr int PF_InFlag_PROJECT_IS_RENDER_ONLY = 1, PF_OutFlag_REFRESH_UI = 1;
constexpr int PF_ParamIndex_CHECK_ALL = -2, PF_ParamIndex_CHECK_ALL_EXCEPT_LAYER_PARAMS = -3;
constexpr int PF_Quality_HI = 1, PF_PathID_NONE = 0;
using Worker = int(*)(void*,int,int,int);
using Iterate = int(*)(int,void*,Worker);

struct TestSuites {
    unsigned generation = 1;
    bool invalid = false;
    int paths = 0, segments = 0;
    std::map<int,std::string> ui;
    int PF_GetCurrentState(int,int,void*,void*,PF_State* out) {
        out->value = generation;
        return invalid ? 1 : 0;
    }
    int PF_AreStatesIdentical(int,const PF_State* a,const PF_State* b,bool* same) {
        *same = a->value == b->value;
        return 0;
    }
    template<class Param>
    int PF_UpdateParamUI(int,int i,Param* p) { ui[i] = p->name; return 0; }
    int PF_CheckoutPath(int,unsigned,int,int,unsigned,void** p) { *p=this; ++paths; return 0; }
    int PF_CheckinPath(int,unsigned,bool,void*) { --paths; return 0; }
    int PF_PathIsOpen(int,void*,unsigned char* open) { *open = true; return 0; }
    int PF_PathNumSegments(int,void*,int* n) { *n = 2; return 0; }
    int PF_PathPrepareSegLength(int,void*,int,int,void** p) { *p=this; ++segments; return 0; }
    int PF_PathGetSegLength(int,void*,int j,void**,double* n) { *n=j?60:40; return 0; }
    int PF_PathEvalSegLength(int,void*,void**,int j,double d,double* x,double* y) {
        *x = j?40:d; *y = j?d:0; return 0;
    }
    int PF_PathCleanupSegLength(int,void*,int,void** p) { *p=nullptr; --segments; return 0; }
};
