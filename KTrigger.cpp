/*******************************************************************/
/*                                                                 */
/*                      ADOBE CONFIDENTIAL                         */
/*                   _ _ _ _ _ _ _ _ _ _ _ _ _                     */
/*                                                                 */
/* Copyright 2007-2023 Adobe Inc.                                  */
/* All Rights Reserved.                                            */
/*                                                                 */
/* NOTICE:  All information contained herein is, and remains the   */
/* property of Adobe Inc. and its suppliers, if                    */
/* any.  The intellectual and technical concepts contained         */
/* herein are proprietary to Adobe Inc. and its                    */
/* suppliers and may be covered by U.S. and Foreign Patents,       */
/* patents in process, and are protected by trade secret or        */
/* copyright law.  Dissemination of this information or            */
/* reproduction of this material is strictly forbidden unless      */
/* prior written permission is obtained from Adobe Inc.            */
/* Incorporated.                                                   */
/*                                                                 */
/*******************************************************************/

#include "KTrigger.h"
#include "V3/Log.h"
#include <Smart_Utils.h>
#include "SPBasic.h"
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include "KTrigger_Func.cpp"

#undef STR
#define	STR(_foo)	GetStringPtr(_foo, lang_tagZ)

static A_char lang_tagZ[PF_APP_LANG_TAG_SIZE];

const char *KT_CurrentLanguage() { return lang_tagZ; }

#include "V3/Controls.h"
#include "V3/Sequence.h"

static PF_Err 
About (	
	PF_InData		*in_data,
	PF_OutData		*out_data,
	PF_ParamDef		*params[],
	PF_LayerDef		*output )
{
	AEGP_SuiteHandler suites(in_data->pica_basicP);
	
	suites.ANSICallbacksSuite1()->sprintf(	out_data->return_msg,
											"%s v%d.%d.%d\r%s",
											STR(StrID_Name), 
											PLUGIN_MAJOR_VERSION,
											PLUGIN_MINOR_VERSION,
											PLUGIN_BUG_VERSION,
											STR(StrID_Description));
	return PF_Err_NONE;
}

static PF_Err 
GlobalSetup (	
	PF_InData		*in_data,
	PF_OutData		*out_data,
	PF_ParamDef		*params[],
	PF_LayerDef		*output)
{
	AEGP_SuiteHandler	suites(in_data->pica_basicP);

	KT_LOG("GlobalSetup: enter");
	suites.AppSuite6()->PF_AppGetLanguage(lang_tagZ);
	KT_LOG("GlobalSetup: language='%s'", lang_tagZ);

	out_data->my_version = PF_VERSION(	PLUGIN_MAJOR_VERSION, 
										PLUGIN_MINOR_VERSION,
										PLUGIN_BUG_VERSION, 
										PLUGIN_STAGE_VERSION, 
										PLUGIN_BUILD_VERSION);

	out_data->out_flags |=	PF_OutFlag_SEND_UPDATE_PARAMS_UI | PF_OutFlag_NON_PARAM_VARY |
							PF_OutFlag_WIDE_TIME_INPUT |
							PF_OutFlag_DEEP_COLOR_AWARE |
							PF_OutFlag_I_EXPAND_BUFFER;

	out_data->out_flags2 |= PF_OutFlag2_PARAM_GROUP_START_COLLAPSED_FLAG | PF_OutFlag2_SUPPORTS_THREADED_RENDERING |
							PF_OutFlag2_SUPPORTS_SMART_RENDER |
							PF_OutFlag2_FLOAT_COLOR_AWARE;
#ifdef KTRIGGER_CUDA
	out_data->out_flags2 |= PF_OutFlag2_SUPPORTS_GPU_RENDER_F32;
#endif
	KT_LOG("GlobalSetup: done flags=0x%lx flags2=0x%lx", (unsigned long)out_data->out_flags, (unsigned long)out_data->out_flags2);
	return PF_Err_NONE;
}

static PF_Err 
ParamsSetup (	
	PF_InData		*in_data,
	PF_OutData		*out_data,
	PF_ParamDef		*params[],
	PF_LayerDef		*output )
{
	PF_Err		err		= PF_Err_NONE;
	PF_ParamDef	def;	

	KT_LOG("ParamsSetup: begin out_num_params=%ld in_num_params=%ld", (long)out_data->num_params, (long)in_data->num_params);
	{
		const char* gainName = STR(StrID_Gain_Param_Name);
		const unsigned char* b = reinterpret_cast<const unsigned char*>(gainName);
		KT_LOG("ParamsSetup: gain_name len=%zu hex=%02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X",
			std::strlen(gainName), b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11]);
	}
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(	STR(StrID_Gain_Param_Name), 
							SKELETON_GAIN_MIN,
							SKELETON_GAIN_MAX,
							-10,
							10,
							SKELETON_GAIN_DFLT,
							PF_Precision_HUNDREDTHS,
							0,
							0,
							GAIN_DISK_ID);

	AEFX_CLR_STRUCT(def);

	// 新增的数量
	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Count_Param_Name),
		0,
		10000,
		0,
		100,
		1,
		PF_Precision_INTEGER,
		0,
		0,
		COUNT_DISK_ID);
	AEFX_CLR_STRUCT(def);

	// 同时可存在的最大数量
	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Max_Count_Param_Name),
		0,
		1000000000,
		0,
		100,
		100,
		PF_Precision_INTEGER,
		0,
		0,
		MAX_COUNT_DISK_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Start_Time_Param_Name),
		0,
		1000000,
		0,
		100,
		0,
		PF_Precision_HUNDREDTHS,
		0,
		0,
		START_TIME_DISK_ID);

	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Playrate_Param_Name),
		-100,
		100,
		0,
		2,
		1,
		PF_Precision_HUNDREDTHS,
		0,
		0,
		PLAYRATE_DISK_ID);

	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_CHECKBOXX(STR(StrID_Is_Control_Param_Name),
		false,
		0,
		IS_CONTROL_DISK_ID);

	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_CHECKBOXX(STR(StrID_Is_Frozen_Name),
		false,
		0,
		IS_FROZEN_DISK_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_POINT(STR(StrID_Anchor_Param_Name),
		50,
		50,
		0,
		ANCHOR_DISK_ID
	);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Scale_Size_Name),
		0,
		1000,
		0,
		400,
		100,
		PF_Precision_HUNDREDTHS,
		PF_ValueDisplayFlag_PERCENT,
		0,
		SCALE_SIZE_DISK_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_CHECKBOXX(STR(StrID_Is_Flip_Param_Name),
		false,
		0,
		IS_FLIP_DISK_ID);

	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Offset_Count_Param_Name),
		0,
		10000,
		0,
		10,
		1,
		PF_Precision_INTEGER,
		0,
		0,
		OFFSET_COUNT_DISK_ID);
	AEFX_CLR_STRUCT(def);
	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_TOPIC(STR(StrID_Return_Group_Name), RETURN_GROUP_DISK_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_CHECKBOXX(STR(StrID_Return_Param_Name),
		false,
		0,
		RETURN_DISK_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_CHECKBOXX(STR(StrID_Return2_Param_Name),
		false,
		0,
		RETURN2_DISK_ID);
	AEFX_CLR_STRUCT(def);
	KT_LOG("ParamsSetup: end topic at line %d", __LINE__);
	PF_END_TOPIC(RETURN_GROUP_END_DISK_ID);
	AEFX_CLR_STRUCT(def);
	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_TOPIC(STR(StrID_Offset_Group_Name), OFFSET_GROUP_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_POINT(STR(StrID_Offset_Param_Name),
		0,
		0,
		0,
		OFFSET_DISK_ID
	);

	AEFX_CLR_STRUCT(def);
	KT_LOG("ParamsSetup: end topic at line %d", __LINE__);
	PF_END_TOPIC(OFFSET_GROUP_END_ID);
	AEFX_CLR_STRUCT(def);
	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_TOPIC(STR(StrID_Rotate_Group_Name), ROTATE_GROUP_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_ANGLE(STR(StrID_Rotate_Param_Name),
		0,
		ROTATE_DISK_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Rotate_Scale_Param_Name),
		0,
		1000,
		0,
		400,
		100,
		PF_Precision_HUNDREDTHS,
		PF_ValueDisplayFlag_PERCENT,
		0,
		ROTATE_SCALE_DISK_ID);
	AEFX_CLR_STRUCT(def);
	KT_LOG("ParamsSetup: end topic at line %d", __LINE__);
	PF_END_TOPIC(ROTATE_GROUP_END_ID);

	// 累计单个缩放
	AEFX_CLR_STRUCT(def);
	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_TOPIC(STR(StrID_Single_Scale_Group_Name), SINGLE_SCALE_GROUP_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Single_Scale_Param_Name),
		0,
		1000,
		0,
		400,
		100,
		PF_Precision_HUNDREDTHS,
		PF_ValueDisplayFlag_PERCENT,
		0,
		SINGLE_SCALE_DISK_ID);
	AEFX_CLR_STRUCT(def);
	KT_LOG("ParamsSetup: end topic at line %d", __LINE__);
	PF_END_TOPIC(SINGLE_SCALE_GROUP_END_ID);

	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Max_Dur_Name),
		0,
		100000,
		0,
		10,
		3,
		PF_Precision_HUNDREDTHS,
		0,
		0,
		MAX_DUR_DISK_ID);

	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_POPUP(STR(StrID_Xfer_Mode_Name),
	21,
	1,
	STR(StrID_Xfer_Mode_Choices),
	XFER_MODE_DISK_ID);

	AEFX_CLR_STRUCT(def);
	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_LAYER(STR(StrID_Second_Layer_Name),
		PF_LayerDefault_NONE,
		SECOND_LAYER_DISK_ID);
	AEFX_CLR_STRUCT(def);

	KT_LOG("ParamsSetup: add at line %d", __LINE__);
	PF_ADD_FLOAT_SLIDERX(STR(StrID_Random_Name),
		0,
		100,
		0,
		100,
		0,
		PF_Precision_HUNDREDTHS,
		0,
		0,
		RANDOM_DISK_ID);

	KT_LOG("ParamsSetup: base params done err=%d", (int)err);
	ERR(AddControls(in_data));
	out_data->num_params = SKELETON_NUM_PARAMS;
	KT_LOG("ParamsSetup: done err=%d num_params=%d", (int)err, (int)SKELETON_NUM_PARAMS);

	return err;
}

typedef struct {
	A_u_long	index;
	A_u_long	mode;
} XferTable;

XferTable XferModes[21] = {
	0,	PF_Xfer_IN_FRONT,
	1,	PF_Xfer_BEHIND,
	2,	0,
	3,	PF_Xfer_DISSOLVE,
	4,	PF_Xfer_ADD,
	5,	PF_Xfer_MULTIPLY,
	6,	PF_Xfer_SCREEN,
	7,	PF_Xfer_OVERLAY,
	8,	PF_Xfer_SOFT_LIGHT,
	9,	PF_Xfer_HARD_LIGHT,
	10,	PF_Xfer_DARKEN,
	11,	PF_Xfer_LIGHTEN,
	12,	PF_Xfer_DIFFERENCE,
	13,	PF_Xfer_HUE,
	14,	PF_Xfer_SATURATION,
	15,	PF_Xfer_COLOR,
	16,	PF_Xfer_LUMINOSITY,
	17,	PF_Xfer_ALPHA_ADD,
	18,	PF_Xfer_EXCLUSION,
	19,	PF_Xfer_SUBTRACT,
	20,	PF_Xfer_DIVIDE,
};


int GetXferMode(int strNum)
{
	return strNum >= 1 && strNum <= 21 ? XferModes[strNum - 1].mode : PF_Xfer_IN_FRONT;
}

// Each source is checked out once per SmartFX render. Draw order is independent
// of source order: even non-adjacent clones can use the same pixels.
struct Source {
	A_long layer, time;
	size_t lastDraw;
	PF_Rect request, bounds, result;
	bool solid;
};

struct Draw {
	size_t source;
	A_long repeats;
	PF_FloatMatrix matrix;
	float opacity;
};

#ifdef KTRIGGER_CUDA
#include "GPU/Batch.h"
namespace ktcuda {
	struct Prepared {
		Op op;
		size_t drawIndex, step, last; // step: position in GPU order; last: final step of its source
		int slot;
		bool flush;
	};
}
#endif

#include "V3/Runtime.h"

struct LayerPack {
	InstanceId id = 0;
	kt::Status status;
	std::shared_ptr<kt::Runtime> runtime;
#ifdef KTRIGGER_CUDA
	std::vector<ktcuda::Prepared> gpu;
	ktcuda::Blend gpuBlend = ktcuda::Blend::Unsupported;
	PF_State inputStamp{};
	bool cacheable = false;
#endif
	A_long xfer;
	std::vector<Source> sources;
	std::vector<Draw> draws;
	bool opaqueCopy = false;
};

static void Publish(const LayerPack& plan, const char* route, const char* reason, size_t hits = 0) {
	if (!plan.runtime) return;
	auto result = plan.status;
	result.backend = route;
	result.reason = reason;
	result.gpuHits = hits;
	std::lock_guard<std::mutex> guard(plan.runtime->lock);
	plan.runtime->last = result;
}

struct Trigger {
	A_long index, time;
	std::int64_t newer;
	A_long copies, begin, end;
	double stagger;
};

// Copy the value before checkin. Failed checkouts never have a matching checkin.
class Samples {
	PF_InData* in;
	template<class F>
	void read(A_long index, A_long time, F copy)
	{
		if (err) return;
		PF_ParamDef p{};
		err = PF_CHECKOUT_PARAM(in, index, time, in->time_step, in->time_scale, &p);
		if (err) return;
		copy(p);
		err = PF_CHECKIN_PARAM(in, &p);
	}
public:
	PF_Err err = PF_Err_NONE;
	explicit Samples(PF_InData* data) : in(data) {}

	PF_FpLong slider(A_long index, A_long time)
	{
		PF_FpLong value = 0;
		read(index, time, [&](const PF_ParamDef& p) { value = p.u.fs_d.value; });
		return value;
	}

	bool flag(A_long index)
	{
		bool value = false;
		read(index, in->current_time, [&](const PF_ParamDef& p) { value = p.u.bd.value != 0; });
		return value;
	}

	void point(A_long index, A_long time, PF_FpLong& x, PF_FpLong& y)
	{
		read(index, time, [&](const PF_ParamDef& p) {
			x = FIX_2_FLOAT(p.u.td.x_value);
			y = FIX_2_FLOAT(p.u.td.y_value);
		});
	}

	A_long menu(A_long index, A_long time)
	{
		A_long mode = 0;
		read(index, time, [&](const PF_ParamDef& p) { mode = p.u.pd.value; });
		return mode;
	}

	Transform transform(A_long time)
	{
		Transform tr{};
		tr.scale = slider(SCALE_SIZE_DISK, time) / 100;
		tr.singleScale = slider(SINGLE_SCALE_DISK, time) / 100;
		read(ROTATE_DISK, time, [&](const PF_ParamDef& p) { tr.angle = FIX_2_FLOAT(p.u.ad.value); });
		point(OFFSET_DISK, time, tr.dx, tr.dy);
		return tr;
	}

	PF_PathID mask(A_long time)
	{
		PF_PathID id = PF_PathID_NONE;
		read(KT_MASK, time, [&](const PF_ParamDef& p) { id = p.u.path_d.path_id; });
		return id;
	}

	bool hasLayer(A_long layer, A_long time, PF_Rect& bounds)
	{
		bool present = false;
		read(layer, time, [&](const PF_ParamDef& p) {
			present = p.u.ld.data != nullptr;
			bounds = {0,0,p.u.ld.width,p.u.ld.height};
		});
		return present;
	}
};

#include "V3/History.h"
#include "V3/Features.h"

static PF_Err CalcLayerPack(PF_InData* in, AEGP_SuiteHandler& suites, LayerPack& plan,
	PF_PreRenderExtra* smart = nullptr)
{
	const A_long now = in->current_time;
	plan.id = SequenceId(in);
	plan.runtime = kt::runtime(plan.id);
	plan.status.time = in->time_step ? A_long(std::int64_t(now)/in->time_step) : now;
	plan.status.reason = "CPU build";
	auto* keys = suites.ParamUtilsSuite3();
	// Ask the host for the latest trigger, including an exact hit at now. The
	// trigger can have zero copies and still select the secondary layer for older keys.
	A_long latest = -1, tick = 0;
	A_u_long scale = 0;
	PF_Boolean found = false;
	PF_Err err = keys->PF_FindKeyframeTime(in->effect_ref, SKELETON_GAIN, now, in->time_scale,
		PF_TimeDir_LESS_THAN_OR_EQUAL, &found, &latest, &tick, &scale);
	if (err || !found) return err;

	if (!scale || !in->time_scale) return PF_Err_BAD_CALLBACK_PARAM;
	const auto keyTime = [&]() -> std::int64_t {
		return scale == in->time_scale ? tick :
			std::llround(static_cast<double>(tick) * in->time_scale / scale);
	};
	// Before the first trigger no parameters are needed. After the last
	// live trigger only duration can change whether there is work to do.
	const auto latestTime = keyTime();
	if (now - latestTime > in->total_time) return PF_Err_NONE;
	Samples sample(in);
	const PF_FpLong duration = sample.slider(SKELETON_MAX_DUR, now);
	if (sample.err || static_cast<double>(now - latestTime) / in->time_scale > duration)
		return sample.err;
	const bool flip = sample.flag(IS_FLIP_DISK);
	const bool frozen = sample.flag(IS_FROZEN_DISK);
	const bool control = sample.flag(IS_CONTROL_DISK);
	const bool reverse = sample.flag(RETURN_DISK);
	const bool skipEnds = sample.flag(RETURN2_DISK);
	const A_long sequence = static_cast<A_long>(sample.slider(OFFSET_COUNT_DISK, now));
	const PF_FpLong rotateScale = sample.slider(ROTATE_SCALE_DISK, now) / 100;
	// The previous comparison kept ceil(limit) clones for fractional limits.
	const auto limit = static_cast<std::int64_t>(std::ceil(sample.slider(MAX_COUNT_DISK, now)));
	PF_FpLong anchorX = 0, anchorY = 0;
	sample.point(ANCHOR_DISK, now, anchorX, anchorY);
	plan.xfer = sample.menu(XFER_MODE_DISK, now);
	if (sample.err || limit <= 0) return sample.err;

	// Record ranges backwards from the tail. Only flip and sequence position need
	// the absolute index; otherwise no keys before the visible tail matter.
	Transform tr{};
	bool haveTransform = false;
	const bool extended = sample.flag(KT_ENABLE);
	if (sample.err) return sample.err;
	kt::Layout layout;
	if (extended) {
		err = kt::ReadLayout(in,suites,sample,layout);
		if (err) return err;
	}
	bool needsHistory = flip || (!control && sequence != 1) || extended;
	std::vector<Trigger> triggers;
	std::int64_t total = 0, bornCount = 0;
	bool indexed = false;
	for (A_long i = latest; i >= 0; --i) {
		if (i != latest) {
			if ((latest - i) % 256 == 0 && (err = PF_ABORT(in))) return err;
			err = keys->PF_KeyIndexToTime(in->effect_ref, SKELETON_GAIN, i, &tick, &scale);
			if (err) return err;
		}
		if (!scale || !in->time_scale) return PF_Err_BAD_CALLBACK_PARAM;
		const auto time = i == latest ? latestTime : keyTime();
		const auto age = now - time;
		if (age > in->total_time || time < (std::numeric_limits<A_long>::min)()) break;
		const bool active = static_cast<double>(age) / in->time_scale <= duration;
		// If no batch survived the time window, no sequence index can be visible.
		if (!active && (triggers.empty() || !needsHistory)) break;
		if (!indexed && needsHistory && (bornCount >= limit || !active) && i >= 63 && plan.runtime) {
			indexed = true;
			bool used = false;
			err = AddHistory(in,suites,sample,plan,i+1,total,used);
			if (err) return err;
			if (used) break;
		}
		const A_long key = static_cast<A_long>(time);
		const A_long copies = static_cast<A_long>(sample.slider(COUNT_DISK, key));
		if (sample.err) return sample.err;
		if (copies <= 0) continue;
		if (active && bornCount < limit) {
			// Without frozen transforms, a neutral offset/angle/scale at this
			// output time makes even a very long sequence independent of history.
			if (needsHistory && !extended && !flip && !frozen && !haveTransform) {
				tr = sample.transform(now);
				if (sample.err) return sample.err;
				haveTransform = true;
				needsHistory = tr.usesState();
			}
			// Future staggered copies keep their stable ordinal, but cannot
			// evict clones that have already appeared from the on-screen cap.
			const double stagger = extended ? sample.slider(KT_STAGGER,key)*in->time_scale : 0;
			if (sample.err) return sample.err;
			A_long born = copies;
			if (stagger > 0) {
				A_long lo = 0, hi = copies;
				while (lo < hi) {
					const auto mid = lo+(hi-lo)/2;
					if (std::round(mid*stagger) <= age) lo = mid+1;
					else hi = mid;
				}
				born = lo;
			}
			const auto keep = static_cast<A_long>((std::min)(limit-bornCount,std::int64_t(born)));
			triggers.push_back({i,key,total,copies,born-keep,born,stagger});
			bornCount += born;
		}
		total += copies;
		if (bornCount >= limit && !needsHistory) break;
	}

	std::map<std::pair<A_long, A_long>, size_t> sources;
	struct LayerInfo { bool present; PF_Rect bounds; };
	std::map<std::pair<A_long, A_long>, LayerInfo> available;
	A_long probeId = 2;
	auto exists = [&](A_long layer, A_long t) {
		const auto item = available.emplace(std::make_pair(layer,t),LayerInfo{});
		if (item.second) {
			if (smart) {
				PF_RenderRequest req = smart->input->output_request;
				req.rect = {};
				PF_CheckoutResult result{};
				err = smart->cb->checkout_layer(in->effect_ref,layer,probeId,&req,t,
					in->time_step,in->time_scale,&result);
				probeId += 2;
				item.first->second.present = result.ref_width>0 && result.ref_height>0;
			} else {
				item.first->second.present = sample.hasLayer(layer,t,item.first->second.bounds);
				err = sample.err;
			}
		}
		return item.first->second.present;
	};
	for (auto it = triggers.rbegin(); it != triggers.rend(); ++it) {
		const Trigger& key = *it;
		const double start = std::trunc(sample.slider(START_TIME_DISK,key.time)*in->time_scale);
		const double rate = sample.slider(PLAYRATE_DISK,key.time);
		kt::Birth birth;
		if (extended) birth.read(sample,key.time);
		if (sample.err) return sample.err;
		double value = 0;
		if (control || birth.pool == 4) {
			PF_ParamDef p{};
			err = keys->PF_CheckoutKeyframe(in->effect_ref,SKELETON_GAIN,key.index,nullptr,nullptr,&p);
			if (err) return err;
			value = p.u.fs_d.value;
			err = keys->PF_CheckinKeyframe(in->effect_ref,&p);
			if (err) return err;
		}
		if (frozen || !haveTransform) {
			tr = sample.transform(frozen ? key.time : now);
			if (sample.err) return sample.err;
			haveTransform = true;
		}

		// Compact the explicitly assigned sources, keeping the input at slot 1.
		A_long pool[6] = {SKELETON_INPUT};
		int count = 1;
		if (birth.pool != 1) {
			for (A_long layer : {SECOND_LAYER_DISK, KT_LAYER_3, KT_LAYER_4, KT_LAYER_5, KT_LAYER_6}) {
				if (exists(layer,key.time)) pool[count++] = layer;
				if (err) return err;
			}
		}
		const bool constant = !flip && (control || sequence == 1 || !tr.usesState()) &&
			!birth.varies() && key.stagger == 0 && layout.mode == 1;
		const A_long repeats = constant ? (key.end-key.begin) : 1;
		const auto first = total - key.newer - key.copies;
		const double since = double(now)-key.time;
		size_t previous = plan.sources.size();
		A_long previousTime = -1, previousLayer = -1;
		for (auto i = first+key.begin; i < first+key.end; i += repeats) {
			if ((i & 255) == 255 && (err = PF_ABORT(in))) return err;
			const auto local = i-first;
			const double delay = std::round(key.stagger*double(local));
			const double elapsed = since-delay;
			if (delay>0) {
				birth.envelope(sample,static_cast<A_long>(key.time+delay));
				if (sample.err) return sample.err;
			}
			const double alpha = birth.alpha(elapsed/in->time_scale,duration-delay/in->time_scale);
			if (alpha <= 0) continue;
			const kt::Variation random{extended ? kt::mix(kt::mix(birth.seed + std::uint32_t(key.time)*0x9e3779b9u) ^
				kt::mix(std::uint32_t(local)+1u)) : 0u};
			const double speed = birth.rate ? rate*(1+random.offset(1)*birth.rate) : rate;
			const double pull = kt::sourceTick(birth,start,elapsed,speed,in->time_scale,in->time_step);
			if (!(pull >= 0 && pull <= (std::numeric_limits<A_long>::max)())) continue;
			const A_long time = static_cast<A_long>(pull);
			A_long layer = SKELETON_INPUT;
			if (birth.pool == 2) layer = pool[i%count];
			else if (birth.pool == 3) layer = pool[int(random.unit(2)*count)];
			else if (birth.pool == 4) layer = pool[int(kt::wrap(std::floor(value)-1,count))];
			else if (key.index != latest) {
				if (previousTime == time) layer = previousLayer;
				else if (exists(SECOND_LAYER_DISK,time)) layer = SECOND_LAYER_DISK;
				if (err) return err;
			}
			const double state = control ? value : SequenceState(i,sequence,reverse,skipEnds);
			auto varied = tr;
			if (birth.scale) varied.scale *= 1 + random.offset(3)*birth.scale;
			const double angle = birth.rotation ? random.offset(4)*birth.rotation : 0;
			auto m = CloneMatrix(varied,state,flip && i%2,rotateScale,anchorX,anchorY,angle);
			if (extended) {
				const auto point = layout.position(i,anchorX,anchorY);
				m.mat[2][0] += point.x + birth.x*layout.xScale*random.offset(5);
				m.mat[2][1] += point.y + birth.y*layout.yScale*random.offset(6);
			}
			PF_Rect region{};
			if (!SourceRegion(m, smart ? smart->input->output_request.rect : PF_Rect{},region)) continue;
			if (layer != previousLayer || time != previousTime) {
				const auto id = std::make_pair(layer,time);
				auto foundSource = sources.find(id);
				if (foundSource == sources.end()) {
					foundSource = sources.emplace(id,plan.sources.size()).first;
					PF_Rect bounds{};
					if (!smart && layer != SKELETON_INPUT) {
						if (!available.count(id)) exists(layer,time);
						if (err) return err;
						bounds = available.at(id).bounds;
					}
					plan.sources.push_back({layer,time,0,{},bounds,{},false});
				}
				previous = foundSource->second;
				previousLayer = layer;
				previousTime = time;
			}
			auto& src = plan.sources[previous];
			UnionLRect(&region,&src.request);
			plan.draws.push_back({previous,repeats,m,float(alpha)});
			plan.status.active += repeats;
		}
	}
	plan.status.sources = plan.sources.size();
	return PF_Err_NONE;
}

static PF_Err FrameSetup(PF_InData* in_data, PF_OutData* out_data,
	PF_ParamDef* params[], PF_LayerDef*)
{
	AEGP_SuiteHandler suites(in_data->pica_basicP);
	std::unique_ptr<LayerPack> plan(new LayerPack{});
	PF_Err err = CalcLayerPack(in_data, suites, *plan);
	if (err) return err;

	const PF_Rect input = {0, 0,
		static_cast<A_long>(std::ceil(double(in_data->width) * in_data->downsample_x.num / in_data->downsample_x.den)),
		static_cast<A_long>(std::ceil(double(in_data->height) * in_data->downsample_y.num / in_data->downsample_y.den))};
	PF_Rect area = params[SKELETON_INPUT]->u.ld.extent_hint;
	for (const auto& draw : plan->draws) {
		const auto& source = plan->sources[draw.source];
		PF_Rect bounds = MapRect(HasArea(source.bounds) ? source.bounds : input, draw.matrix);
		UnionLRect(&bounds, &area);
	}
	out_data->origin.h = area.left < 0 ? -area.left : 0;
	out_data->origin.v = area.top < 0 ? -area.top : 0;
	out_data->width = area.right + out_data->origin.h;
	out_data->height = area.bottom + out_data->origin.v;

	// Store only a pointer in the movable host handle, never a live std::vector.
	auto* handles = suites.HandleSuite1();
	PF_Handle handle = handles->host_new_handle(sizeof(LayerPack*));
	if (!handle) return PF_Err_OUT_OF_MEMORY;
	auto** slot = static_cast<LayerPack**>(handles->host_lock_handle(handle));
	if (!slot) {
		handles->host_dispose_handle(handle);
		return PF_Err_OUT_OF_MEMORY;
	}
	*slot = plan.release();
	handles->host_unlock_handle(handle);
	out_data->frame_data = handle;
	return PF_Err_NONE;
}

static PF_Err FrameSetdown(PF_InData* in_data, PF_OutData* out_data)
{
	// AE locks frame_data for the frame selectors.
	if (in_data->frame_data) {
		AEGP_SuiteHandler suites(in_data->pica_basicP);
		if (*in_data->frame_data) delete *reinterpret_cast<LayerPack**>(*in_data->frame_data);
		suites.HandleSuite1()->host_dispose_handle(in_data->frame_data);
		out_data->frame_data = nullptr;
	}
	return PF_Err_NONE;
}

static size_t PixelBytes(A_long depth)
{
	return depth == 32 ? sizeof(PF_PixelFloat) : depth == 16 ? sizeof(PF_Pixel16) : sizeof(PF_Pixel);
}

static PF_Err ClearOutput(PF_EffectWorld* output, A_long depth)
{
	if (!output || !output->data) return PF_Err_BAD_CALLBACK_PARAM;
	const size_t bytes = PixelBytes(depth);
	auto* row = reinterpret_cast<unsigned char*>(output->data);
	for (A_long y = 0; y < output->height; ++y) {
		std::memset(row, 0, output->width * bytes);
		row += output->rowbytes;
	}
	return PF_Err_NONE;
}

#include "V3/Parallel.h"

static PF_Err Composite(PF_InData* in, PF_EffectWorld* src, PF_EffectWorld* dst,
	const Draw& draw, A_long mode, const Source* smartSource, A_long depth, bool& threaded)
{
	if (!src || !src->data) return PF_Err_NONE;
	PF_FloatMatrix matrix = draw.matrix;
	PF_Rect input = {0, 0, src->width, src->height};
	const auto transfer = GetXferMode(mode);
	const bool direct = smartSource && in->field == PF_Field_FRAME &&
		(transfer == PF_Xfer_IN_FRONT || transfer == PF_Xfer_BEHIND) && PixelTranslation(matrix);
	if (smartSource) {
		// The host may return a large backing buffer for a small non-empty
		// result. Without resampling, only those source pixels can contribute.
		if (direct) {
			const PF_Rect& r = smartSource->result;
			input = ClipRect(input, {r.left - src->origin_x, r.top - src->origin_y,
				r.right - src->origin_x, r.bottom - src->origin_y});
		}
		// World coordinates are local to their respective tiles, not to max_result_rect.
		for (int axis = 0; axis < 2; ++axis) {
			matrix.mat[2][axis] += src->origin_x * matrix.mat[0][axis] + src->origin_y * matrix.mat[1][axis];
		}
		matrix.mat[2][0] -= dst->origin_x;
		matrix.mat[2][1] -= dst->origin_y;
	} else {
		matrix.mat[2][0] += in->output_origin_x;
		matrix.mat[2][1] += in->output_origin_y;
	}

	PF_Rect rect = ClipRect(MapRect(input, matrix, direct ? 0 : 1),
		{0, 0, dst->width, dst->height});
	if (!HasArea(rect)) return PF_Err_NONE;
	PF_Err workerError = PF_Err_NONE;
	if (direct && kt::parallel(in,src,dst,rect,matrix,depth,draw,transfer==PF_Xfer_BEHIND,workerError)) {
		threaded = true;
		return workerError;
	}
	PF_CompositeMode blend{};
	blend.xfer = transfer;
	blend.opacity = static_cast<A_u_char>(std::lround(draw.opacity*255));
	blend.opacitySu = static_cast<A_u_short>(std::lround(draw.opacity*PF_MAX_CHAN16));
	for (A_long i = 0; i < draw.repeats; ++i) {
		if (i && i % 8 == 0) {
			const PF_Err cancel = PF_ABORT(in);
			if (cancel) return cancel;
		}
		const PF_Err err = in->utils->transform_world(in->effect_ref, in->quality, PF_MF_Alpha_PREMUL, in->field,
			src, &blend, nullptr, &matrix, 1, true, &rect, dst);
		if (err) return err;
	}
	return PF_Err_NONE;
}

static PF_Err Render(PF_InData* in_data, PF_OutData*, PF_ParamDef*[], PF_LayerDef* output)
{
	if (!in_data->frame_data || !*in_data->frame_data) return PF_Err_BAD_CALLBACK_PARAM;
	const auto* plan = *reinterpret_cast<LayerPack**>(*in_data->frame_data);
	if (!plan || !output) return PF_Err_BAD_CALLBACK_PARAM;
	const A_long depth = PF_WORLD_IS_DEEP(output) ? 16 : 8;
	bool threaded = false;
	PF_Err err = ClearOutput(output, depth);
	// Keep only one historical frame live on the legacy path.
	for (size_t i = 0; !err && i < plan->draws.size();) {
		const size_t index = plan->draws[i].source;
		const auto& src = plan->sources[index];
		PF_ParamDef p{};
		err = PF_CHECKOUT_PARAM(in_data, src.layer, src.time, in_data->time_step, in_data->time_scale, &p);
		if (err) break;
		do {
			if (i % 8 == 0 && (err = PF_ABORT(in_data))) break;
			err = Composite(in_data, &p.u.ld, output, plan->draws[i++], plan->xfer, nullptr, depth, threaded);
		} while (!err && i < plan->draws.size() && plan->draws[i].source == index);
		const PF_Err release = PF_CHECKIN_PARAM(in_data, &p);
		if (!err) err = release;
	}
	if (!err) Publish(*plan,"CPU","Legacy render");
	return err;
}

static void DeletePlan(void* data)
{
	delete static_cast<LayerPack*>(data);
}

static A_long CheckoutId(size_t source)
{
	return 2 * static_cast<A_long>(source) + 1; // Even IDs are metadata probes.
}

#ifdef KTRIGGER_CUDA
#include "GPU/SmartRender.h"
#endif

static PF_Err PreRender(PF_InData* in_data, PF_OutData*, PF_PreRenderExtra* extra)
{
	AEGP_SuiteHandler suites(in_data->pica_basicP);
	std::unique_ptr<LayerPack> plan(new LayerPack{});
	PF_Err err = CalcLayerPack(in_data, suites, *plan, extra);
	if (err) return err;

	PF_RenderRequest req = extra->input->output_request;
	req.preserve_rgb_of_zero_alpha = true;
	req.field = PF_Field_FRAME;
	// RGB-only requests still need alpha to composite correctly.
	if (req.channel_mask != PF_ChannelMask_ALPHA) req.channel_mask = PF_ChannelMask_ARGB;
	for (size_t i = 0; i < plan->sources.size(); ++i) {
		auto& src = plan->sources[i];
		req.rect = src.request;
		PF_CheckoutResult result{};
		err = extra->cb->checkout_layer(in_data->effect_ref, src.layer, CheckoutId(i),
			&req, src.time, in_data->time_step, in_data->time_scale, &result);
		if (err) return err;
		src.bounds = result.max_result_rect;
		src.result = result.result_rect;
		src.solid = result.solid != 0;
	}

	// max_result_rect must stay invariant across different requests for this frame.
	const auto transfer = GetXferMode(plan->xfer);
	const bool behind = transfer == PF_Xfer_BEHIND;
	const bool canCover = (behind || transfer == PF_Xfer_IN_FRONT) &&
		in_data->field == PF_Field_FRAME && extra->input->output_request.field == PF_Field_FRAME;
	PF_Rect area{}, visible{}, covered{};
	size_t kept = 0;
	for (const auto& draw : plan->draws) {
		auto& src = plan->sources[draw.source];
		PF_Rect bounds = MapRect(src.bounds, draw.matrix);
		UnionLRect(&bounds, &area);
		// A shared input request can be much larger than any one draw. Keep
		// interpolation neighbors, but skip pixels outside this output tile.
		const PF_Rect tile = ClipRect(bounds, extra->input->output_request.rect);
		if (!HasArea(tile) || !HasArea(src.result)) continue;
		// Only the returned result_rect is guaranteed opaque, never the
		// entire max_result_rect. Resampling can create translucent edges.
		const bool aligned = canCover && PixelTranslation(draw.matrix);
		const bool opaque = aligned && src.solid && draw.opacity == 1.f;
		PF_Rect hit = ClipRect(tile, MapRect(src.result, draw.matrix, aligned ? 0 : 1));
		if (!HasArea(hit)) continue;
		if (behind) {
			// Earlier opaque pixels hide later draws in Behind mode. Never
			// union disjoint opaque rectangles: the gap may be transparent.
			if (ContainsRect(covered, hit)) continue;
			if (opaque && (!HasArea(covered) || ContainsRect(hit, covered))) covered = hit;
		} else if (opaque && ContainsRect(hit, visible)) {
			kept = 0;
		}
		UnionLRect(&hit, &visible);
		src.lastDraw = kept;
		plan->draws[kept] = draw;
		if (opaque) plan->draws[kept].repeats = 1;
		++kept;
		plan->opaqueCopy = opaque && kept == 1;
	}
	plan->draws.resize(kept);
	extra->output->max_result_rect = area;
	extra->output->result_rect = visible;
	extra->output->solid = plan->opaqueCopy;
#ifdef KTRIGGER_CUDA
	// Decline unsupported requests here, while AE can still supply CPU worlds.
	extra->output->flags &= ~PF_RenderOutputFlag_GPU_RENDER_POSSIBLE;
	Samples choice(in_data);
	const bool wantGpu = choice.menu(KT_RENDERER, in_data->current_time) == 2;
	if (choice.err) return choice.err;
	if (!wantGpu) {
		plan->status.reason = "CPU selected";
	} else try {
		if (ktcuda::prepare(in_data, extra, *plan))
			extra->output->flags |= PF_RenderOutputFlag_GPU_RENDER_POSSIBLE;
	} catch (const std::bad_alloc&) {
		plan->status.reason = "GPU plan allocation";
	}
#endif
	extra->output->delete_pre_render_data_func = DeletePlan;
	if (plan->draws.empty() && HasArea(extra->input->output_request.rect) && plan->sources.empty()) Publish(*plan,"Idle","No active clones");
	extra->output->pre_render_data = plan.release();
	return PF_Err_NONE;
}

// A single opaque normal draw on the pixel grid can initialize the whole
// output directly. AE may return worlds larger than the request: check both
// the actual buffer and the guaranteed opaque region before skipping the fill.
static bool CopyOpaqueTile(const PF_EffectWorld* src, PF_EffectWorld* dst,
	const PF_FloatMatrix& m, const PF_Rect& opaque, A_long depth)
{
	if (!src || !dst || !src->data || !dst->data || src->data == dst->data) return false;
	const double x = dst->origin_x - m.mat[2][0], y = dst->origin_y - m.mat[2][1];
	if (x < opaque.left || x + dst->width > opaque.right ||
		y < opaque.top || y + dst->height > opaque.bottom) return false;
	const double sx = x - src->origin_x, sy = y - src->origin_y;
	if (sx < 0 || sy < 0 || sx + dst->width > src->width || sy + dst->height > src->height) return false;

	const size_t bytes = PixelBytes(depth);
	const size_t span = dst->width * bytes;
	if (src->rowbytes <= 0 || dst->rowbytes <= 0 ||
		(static_cast<size_t>(sx) + dst->width) * bytes > static_cast<size_t>(src->rowbytes) ||
		span > static_cast<size_t>(dst->rowbytes)) return false;
	const auto* from = reinterpret_cast<const unsigned char*>(src->data) +
		static_cast<size_t>(sy) * src->rowbytes + static_cast<size_t>(sx) * bytes;
	auto* to = reinterpret_cast<unsigned char*>(dst->data);
	for (size_t row = 0; row < static_cast<size_t>(dst->height); ++row) {
		std::memcpy(to + row * dst->rowbytes, from + row * src->rowbytes, span);
	}
	return true;
}

static PF_Err SmartRender(PF_InData* in_data, PF_SmartRenderExtra* extra)
{
	const auto* plan = static_cast<const LayerPack*>(extra->input->pre_render_data);
	if (!plan) return PF_Err_BAD_CALLBACK_PARAM;
	if (plan->draws.empty()) return PF_Err_NONE; // Empty result_rect.

	struct Pixels {
		PF_EffectWorld* world;
		bool checkedOut;
	};
	bool threaded = false;
	std::vector<Pixels> pixels(plan->sources.size());
	PF_EffectWorld* output = nullptr;
	PF_Err err = PF_Err_NONE;
	const auto ref = in_data->effect_ref;
	for (size_t i = 0; !err && i < plan->draws.size(); ++i) {
		if (i % 8 == 0 && (err = PF_ABORT(in_data))) break;
		const Draw& draw = plan->draws[i];
		auto& p = pixels[draw.source];
		if (!p.checkedOut) {
			err = extra->cb->checkout_layer_pixels(ref, CheckoutId(draw.source), &p.world);
			if (err) break;
			p.checkedOut = true;
		}
		// AE requires at least one input checkout before checkout_output.
		bool copied = false;
		if (!output) {
			err = extra->cb->checkout_output(ref, &output);
			if (err) break;
			copied = plan->opaqueCopy && extra->input->output_request.channel_mask == PF_ChannelMask_ARGB &&
				CopyOpaqueTile(p.world, output, draw.matrix, plan->sources[draw.source].result, extra->input->bitdepth);
			if (!copied) err = ClearOutput(output, extra->input->bitdepth);
			if (err) break;
		}
		if (!copied) err = Composite(in_data, p.world, output, draw, plan->xfer, &plan->sources[draw.source], extra->input->bitdepth, threaded);
		if (i == plan->sources[draw.source].lastDraw) {
			const PF_Err release = extra->cb->checkin_layer_pixels(ref, CheckoutId(draw.source));
			p.checkedOut = false;
			if (!err) err = release;
		}
	}
	if (err) {
		for (size_t i = 0; i < pixels.size(); ++i) {
			if (pixels[i].checkedOut) extra->cb->checkin_layer_pixels(ref, CheckoutId(i));
		}
	}
	if (!err) Publish(*plan,threaded ? "CPU MT" : "CPU",plan->status.reason);
	return err;
}

#include "V3/Diagnostics.h"

extern "C" DllExport
PF_Err PluginDataEntryFunction2(
	PF_PluginDataPtr inPtr,
	PF_PluginDataCB2 inPluginDataCallBackPtr,
	SPBasicSuite* inSPBasicSuitePtr,
	const char* inHostName,
	const char* inHostVersion)
{
	PF_Err result = PF_Err_INVALID_CALLBACK;

	result = PF_REGISTER_EFFECT_EXT2(
		inPtr,
		inPluginDataCallBackPtr,
		PLUGIN_ID, // Name
		PLUGIN_ID, // Match Name
		"Otomad Useful Plug-ins", // Category
		AE_RESERVED_INFO, // Reserved Info
		"EffectMain",	// Entry point
		"https://otm.ink/");	// support URL

	return result;
}

PF_Err
EffectMain(
	PF_Cmd			cmd,
	PF_InData		*in_data,
	PF_OutData		*out_data,
	PF_ParamDef		*params[],
	PF_LayerDef		*output,
	void			*extra)
{
	PF_Err		err = PF_Err_NONE;
	KT_LOG("EffectMain: cmd=%d", (int)cmd);
	
	try {
		switch (cmd) {
			case PF_Cmd_ABOUT:

				err = About(in_data,
							out_data,
							params,
							output);
				break;
				
			case PF_Cmd_GLOBAL_SETUP:

				err = GlobalSetup(	in_data,
									out_data,
									params,
									output);
				break;
				
			case PF_Cmd_PARAMS_SETUP:

				err = ParamsSetup(	in_data,
									out_data,
									params,
									output);
				break;

			case PF_Cmd_SEQUENCE_SETUP:
			case PF_Cmd_SEQUENCE_RESETUP:
				err = SetupSequence(in_data, out_data);
				break;
			case PF_Cmd_SEQUENCE_SETDOWN:
				err = ReleaseSequence(in_data, out_data);
				break;
			case PF_Cmd_GLOBAL_SETDOWN:
				kt::retire(0);
				break;
			case PF_Cmd_UPDATE_PARAMS_UI:
#ifdef KTRIGGER_DIAGNOSTICS
				err = Readouts(in_data, params);
#else
				err = SyncControls(in_data, params);
#endif
				break;
			case PF_Cmd_USER_CHANGED_PARAM:
				if (extra && static_cast<PF_UserChangedParamExtra*>(extra)->param_index >= KT_ENABLE) {
#ifdef KTRIGGER_DIAGNOSTICS
					err = Readouts(in_data, params);
#else
					err = SyncControls(in_data, params);
#endif
					out_data->out_flags |= PF_OutFlag_REFRESH_UI;
				}
				break;
			case PF_Cmd_FRAME_SETUP:

				err = FrameSetup(	in_data,
									out_data,
									params,
									output
								);
				break;

			case PF_Cmd_FRAME_SETDOWN:
				err = FrameSetdown(in_data, out_data);
				break;

			case PF_Cmd_RENDER:

				err = Render(	in_data,
								out_data,
								params,
								output);
				break;

#ifdef KTRIGGER_CUDA
			case PF_Cmd_GPU_DEVICE_SETUP:
				err = ktcuda::setup(in_data, out_data, static_cast<PF_GPUDeviceSetupExtra*>(extra));
				break;
			case PF_Cmd_GPU_DEVICE_SETDOWN:
				err = ktcuda::setdown(in_data, static_cast<PF_GPUDeviceSetdownExtra*>(extra));
				break;
			case PF_Cmd_SMART_RENDER_GPU:
				err = ktcuda::render(in_data, static_cast<PF_SmartRenderExtra*>(extra));
				break;
#endif
			case PF_Cmd_SMART_PRE_RENDER:
				err = PreRender(in_data, out_data, (PF_PreRenderExtra*)extra);
				break;
			case PF_Cmd_SMART_RENDER:
				err = SmartRender(in_data, static_cast<PF_SmartRenderExtra*>(extra));
				break;

		}
	}
	catch (const std::bad_alloc&) {
		err = PF_Err_OUT_OF_MEMORY;
	}
	catch(PF_Err &thrown_err){
		err = thrown_err;
		KT_LOG("EffectMain: caught PF_Err %d", (int)err);
	}
	if (err || cmd == PF_Cmd_GLOBAL_SETUP || cmd == PF_Cmd_PARAMS_SETUP ||
		cmd == PF_Cmd_SEQUENCE_SETUP || cmd == PF_Cmd_SEQUENCE_RESETUP ||
		cmd == PF_Cmd_UPDATE_PARAMS_UI || cmd == PF_Cmd_USER_CHANGED_PARAM) {
		KT_LOG("EffectMain: cmd=%d -> err=%d", (int)cmd, (int)err);
	}
	return err;
}