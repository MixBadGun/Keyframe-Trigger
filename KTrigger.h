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

/*
	Skeleton.h
*/

#pragma once

#ifndef SKELETON_H
#define SKELETON_H

typedef unsigned char		u_char;
typedef unsigned short		u_short;
typedef unsigned short		u_int16;
typedef unsigned long		u_long;
typedef short int			int16;
#define PF_TABLE_BITS	12
#define PF_TABLE_SZ_16	4096

#define PF_DEEP_COLOR_AWARE 1	// make sure we get 16bpc pixels; 
								// AE_Effect.h checks for this.

#include "AEConfig.h"

#ifdef AE_OS_WIN
	typedef unsigned short PixelType;
	#include <Windows.h>
#endif

#include "entry.h"
#include "AE_Effect.h"
#include "AE_EffectCB.h"
#include "AE_Macros.h"
#include "Param_Utils.h"
#include "AE_EffectCBSuites.h"
#include "String_Utils.h"
#include "AE_GeneralPlug.h"
#include "AEFX_ChannelDepthTpl.h"
#include "AEGP_SuiteHandler.h"
#include "AE_EffectGPUSuites.h"

#include "KTrigger_Strings.h"
#include <vector>

#define PLUGIN_ID "Keyframe Trigger"

// The readout panel is a development aid; Release builds omit its controls.
#if defined(_DEBUG) || defined(DEBUG)
#define KTRIGGER_DIAGNOSTICS 1
#endif

// Writes initialization steps to KTrigger.log in Debug builds.
#if defined(_DEBUG) || defined(DEBUG)
#ifndef KTRIGGER_TRACE_LOG
#define KTRIGGER_TRACE_LOG 1
#endif
#endif

/* Versioning information */

#define	PLUGIN_MAJOR_VERSION	3
#define	PLUGIN_MINOR_VERSION	0
#define	PLUGIN_BUG_VERSION		0
#define	PLUGIN_STAGE_VERSION	PF_Stage_RELEASE
#define	PLUGIN_BUILD_VERSION	1

/* RESOURCE_VERSION =
MAJOR_VERSION * 524288 +
MINOR_VERSION * 32768 +
BUG_VERSION * 2048
STAGE_VERSION * 512
BUILD_VERSION */

/* Parameter defaults */

#define	SKELETON_GAIN_MIN		-10000
#define	SKELETON_GAIN_MAX		10000
#define	SKELETON_GAIN_DFLT		0

enum {
	SKELETON_INPUT = 0,
	SKELETON_GAIN,
	COUNT_DISK,
	MAX_COUNT_DISK,
	START_TIME_DISK,
	PLAYRATE_DISK,
	IS_CONTROL_DISK,
	IS_FROZEN_DISK,
	ANCHOR_DISK,
	SCALE_SIZE_DISK,
	IS_FLIP_DISK,
	// SWITCH_DISK,
	OFFSET_COUNT_DISK,
	RETURN_GROUP_DISK,
	RETURN_DISK,
	RETURN2_DISK,
	RETURN_GROUP_END_DISK,
	OFFSET_GROUP,
	OFFSET_DISK,
	OFFSET_GROUP_END,
	ROTATE_GROUP,
	ROTATE_DISK,
	ROTATE_SCALE_DISK,
	ROTATE_GROUP_END,
	SINGLE_SCALE_GROUP,
	SINGLE_SCALE_DISK,
	SINGLE_SCALE_GROUP_END,
	SKELETON_MAX_DUR,
	XFER_MODE_DISK,
	SECOND_LAYER_DISK,
	RANDOM_DISK,
	// Parameter indices 0..29 are the 2.5.x layout. New controls are append-only;
	// their explicit numbers are also their project stream IDs.
	KT_ENABLE = 30,
	KT_LIFE_GROUP = 31,
	KT_ALPHA = 32,
	KT_FADE_IN = 33,
	KT_FADE_OUT = 34,
	KT_LIFE = 35,
	KT_STAGGER = 36,
	KT_PLAY = 37,
	KT_CLIP = 38,
	KT_LIFE_END = 39,
	KT_RAND_GROUP = 40,
	KT_SEED = 41,
	KT_JITTER_X = 42,
	KT_JITTER_Y = 43,
	KT_JITTER_ANGLE = 44,
	KT_JITTER_SCALE = 45,
	KT_JITTER_RATE = 46,
	KT_RAND_END = 47,
	KT_POOL_GROUP = 48,
	KT_POOL = 49,
	KT_LAYER_3 = 50,
	KT_LAYER_4 = 51,
	KT_LAYER_5 = 52,
	KT_LAYER_6 = 53,
	KT_POOL_END = 54,
	KT_LAYOUT_GROUP = 55,
	KT_LAYOUT = 56,
	KT_SLOTS = 57,
	KT_SPACING_X = 58,
	KT_SPACING_Y = 59,
	KT_RADIUS = 60,
	KT_PHASE = 61,
	KT_GROWTH = 62,
	KT_MASK = 63,
	KT_LAYOUT_END = 64,
#ifdef KTRIGGER_CUDA
	KT_RENDERER,	// 1 = CPU, 2 = GPU (CUDA) with automatic CPU fallback
#endif
#ifdef KTRIGGER_DIAGNOSTICS
	KT_STATUS_GROUP,
	KT_ROUTE,
	KT_REASON,
	KT_ACTIVE,
	KT_REUSE,
	KT_REFRESH,
	KT_STATUS_END,
#endif
	SKELETON_NUM_PARAMS
};

enum {
	GAIN_DISK_ID = 1,
	COUNT_DISK_ID,
	MAX_COUNT_DISK_ID,
	START_TIME_DISK_ID,
	PLAYRATE_DISK_ID,
	IS_CONTROL_DISK_ID,
	IS_FROZEN_DISK_ID,
	ANCHOR_DISK_ID,
	SCALE_SIZE_DISK_ID,
	IS_FLIP_DISK_ID,
	// SWITCH_DISK_ID,
	OFFSET_COUNT_DISK_ID,
	RETURN_GROUP_DISK_ID,
	RETURN_DISK_ID,
	RETURN2_DISK_ID,
	RETURN_GROUP_END_DISK_ID,
	OFFSET_GROUP_ID,
	OFFSET_DISK_ID,
	OFFSET_GROUP_END_ID,
	ROTATE_GROUP_ID,
	ROTATE_DISK_ID,
	ROTATE_SCALE_DISK_ID,
	ROTATE_GROUP_END_ID,
	SINGLE_SCALE_GROUP_ID,
	SINGLE_SCALE_DISK_ID,
	SINGLE_SCALE_GROUP_END_ID,
	MAX_DUR_DISK_ID,
	XFER_MODE_DISK_ID,
	SECOND_LAYER_DISK_ID,
	RANDOM_DISK_ID
};

extern "C" {

	DllExport
	PF_Err
	EffectMain(
		PF_Cmd			cmd,
		PF_InData		*in_data,
		PF_OutData		*out_data,
		PF_ParamDef		*params[],
		PF_LayerDef		*output,
		void			*extra);

}

#endif // SKELETON_H