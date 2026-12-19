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

#pragma once

#include <string.h>
#include "KTrigger.h"

typedef enum {
	StrID_NONE, 
	StrID_Name,
	StrID_Description,
	StrID_Gain_Param_Name,
	StrID_Count_Param_Name,
	StrID_Max_Count_Param_Name,
	StrID_Start_Time_Param_Name,
	StrID_Playrate_Param_Name,
	StrID_Is_Control_Param_Name,
	StrID_Is_Frozen_Name,
	StrID_Anchor_Param_Name,
	StrID_Scale_Size_Name,
	StrID_Is_Flip_Param_Name,
	StrID_Switch_Param_Name,
	StrID_Switch_Popup_Choices,
	StrID_Return_Group_Name,
	StrID_Return_Param_Name,
	StrID_Return2_Param_Name,
	StrID_Offset_Group_Name,
	StrID_Offset_Param_Name,
	StrID_Offset_Count_Param_Name,
	StrID_Rotate_Group_Name,
	StrID_Rotate_Param_Name,
	StrID_Rotate_Scale_Param_Name,
	StrID_Single_Scale_Group_Name,
	StrID_Single_Scale_Param_Name,
	StrID_Max_Dur_Name,
	StrID_Xfer_Mode_Name,
	StrID_Xfer_Mode_Choices,
	StrID_Second_Layer_Name,
	StrID_Random_Name,
	StrID_NUMTYPES
} StrIDType;

char	*GetStringPtr(int strNum, A_char* lang_tagZ);

const char *KT_CurrentLanguage();

// Windows AE reads 8-bit plug-in strings (param names, popup items, topics) in
// the system ANSI code page while our sources are UTF-8, so convert into a
// caller-owned buffer that stays alive for as long as AE keeps the string.
char	*KT_AppString(const char* utf8Z, char* dstZ, size_t dstSize);