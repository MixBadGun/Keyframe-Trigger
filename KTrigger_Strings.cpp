/*	
*   本土化区域				Localization
*	可在这里补充本地化语言	 You can add your local language here
*/

#include "KTrigger_Strings.h"
#include "V3/Log.h"
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#ifdef AE_OS_MAC
#include <CoreFoundation/CoreFoundation.h>
#endif

typedef struct {
	A_u_long	index;
	A_char		str[380];
} TableString;

char* KT_AppString(const char* utf8Z, char* dstZ, size_t dstSize)
{
	if (!dstZ || !dstSize) return dstZ;
	dstZ[0] = '\0';
	if (!utf8Z) return dstZ;

#if defined(AE_OS_WIN)
	const int wide_len = ::MultiByteToWideChar(CP_UTF8, 0, utf8Z, -1, nullptr, 0);
	if (wide_len > 0) {
		std::wstring wide(static_cast<size_t>(wide_len), L'\0');
		if (::MultiByteToWideChar(CP_UTF8, 0, utf8Z, -1, &wide[0], wide_len) > 0) {
			const int ansi_len = ::WideCharToMultiByte(CP_ACP, 0, wide.c_str(), -1, nullptr, 0, nullptr, nullptr);
			if (ansi_len > 1) {
				std::string ansi(static_cast<size_t>(ansi_len), '\0');
				if (::WideCharToMultiByte(CP_ACP, 0, wide.c_str(), -1, &ansi[0], ansi_len, nullptr, nullptr) > 0) {
					const size_t len = ansi.size() - 1;
					const size_t copy = len < dstSize - 1 ? len : dstSize - 1;
					std::memcpy(dstZ, ansi.c_str(), copy);
					dstZ[copy] = '\0';
					return dstZ;
				}
			}
		}
	}
#endif

#ifdef AE_OS_MAC
	// AE on macOS converts plug-in strings through the legacy encoding rather
	// than UTF-8. Convert into the system encoding, or the language's legacy
	// encoding when the system encoding cannot represent the text.
	{
		CFStringRef text = CFStringCreateWithCString(kCFAllocatorDefault, utf8Z, kCFStringEncodingUTF8);
		if (text) {
			const char* lang = KT_CurrentLanguage();
			CFStringEncoding candidates[2] = { CFStringGetSystemEncoding(), kCFStringEncodingInvalidId };
			if (lang && !std::strncmp(lang, "zh_CN", 5)) candidates[0] = kCFStringEncodingGB_18030_2000;
			else if (lang && !std::strncmp(lang, "zh_TW", 5)) candidates[0] = kCFStringEncodingBig5;
			else if (lang && !std::strncmp(lang, "ja_JP", 5)) candidates[0] = kCFStringEncodingShiftJIS;
			else if (lang && !std::strncmp(lang, "ko_KR", 5)) candidates[0] = kCFStringEncodingEUC_KR;
			const CFIndex length = CFStringGetLength(text);
			const CFRange all = CFRangeMake(0, length);
			for (int i = 0; i < 2; ++i) {
				const CFStringEncoding encoding = candidates[i];
				if (encoding == kCFStringEncodingInvalidId || encoding == kCFStringEncodingUTF8) continue;
				UInt8 buffer[1024];
				CFIndex used = 0;
				const CFIndex converted = CFStringGetBytes(text, all, encoding, 0, false, buffer, sizeof(buffer), &used);
				if (converted != length || used <= 0 || static_cast<size_t>(used) >= dstSize) continue;
				std::memcpy(dstZ, buffer, static_cast<size_t>(used));
				dstZ[used] = '\0';
				static bool logged = false;
				if (!logged) {
					logged = true;
					KT_LOG("KT_AppString: mac encoding=0x%X bytes=%ld", (unsigned)encoding, (long)used);
				}
				CFRelease(text);
				return dstZ;
			}
			CFRelease(text);
		}
	}
#endif

	// Fallback: pass UTF-8 unchanged (used on Windows when conversion fails).
	const size_t len = std::strlen(utf8Z);
	const size_t copy = len < dstSize - 1 ? len : dstSize - 1;
	std::memcpy(dstZ, utf8Z, copy);
	dstZ[copy] = '\0';
	return dstZ;
}

// 简体中文 zh_CN
TableString		zh_strs[StrID_NUMTYPES] = {
	StrID_NONE,						"",
	StrID_Name,						PLUGIN_ID,
	StrID_Description,				"通过关键帧触发以克隆图层的效果, Made by 坏枪.\n\n项目开源在 https://github.com/MixBadGun/Keyframe-Trigger",
	StrID_Gain_Param_Name,			"控制器",
	StrID_Count_Param_Name,			"数量",
	StrID_Max_Count_Param_Name,		"同屏最大数量",
	StrID_Start_Time_Param_Name,	"起始时间",
	StrID_Playrate_Param_Name,		"播放速率",
	StrID_Is_Control_Param_Name,	"控制器影响偏移",
	StrID_Is_Frozen_Name,			"生成后冻结状态",
	StrID_Anchor_Param_Name,		"锚点",
	StrID_Scale_Size_Name,			"缩放大小",
	StrID_Is_Flip_Param_Name,		"水平翻转",
	StrID_Switch_Param_Name,		"偏移模式",
	StrID_Switch_Popup_Choices,		"位置|"
									"旋转",
	StrID_Return_Group_Name,		"序列属性",
	StrID_Return_Param_Name,		"折返来回",
	StrID_Return2_Param_Name,		"（折返）遇首尾不重复",
	StrID_Offset_Group_Name,		"位置属性",
	StrID_Offset_Param_Name,		"位置偏移",
	StrID_Offset_Count_Param_Name,	"序列数量",
	StrID_Rotate_Group_Name,		"旋转属性",
	StrID_Rotate_Param_Name,		"旋转角度",
	StrID_Rotate_Scale_Param_Name,	"旋转缩放",
	StrID_Single_Scale_Group_Name,	"累积缩放属性",
	StrID_Single_Scale_Param_Name,	"累积缩放",
	StrID_Max_Dur_Name,				"最大持续时间 (秒)",
	StrID_Xfer_Mode_Name,			"混合模式",
	StrID_Xfer_Mode_Choices,		"向前覆盖|"
									"向后覆盖|"
									"(-|"
									"溶解|"
									"相加|"
									"相乘|"
									"屏幕|"
									"叠加|"
									"柔光|"
									"强光|"
									"变暗|"
									"变亮|"
									"差异|"
									"色相|"
									"饱和度|"
									"颜色|"
									"发光度|"
									"Alpha 添加|"
									"排除|"
									"相减|"
									"相除",
	StrID_Second_Layer_Name,		"第二图层",
	StrID_Random_Name,				"用来刷新渲染的笨笨滑条",
};

// English en_US
TableString		en_strs[StrID_NUMTYPES] = {
	StrID_NONE,						"",
	StrID_Name,						PLUGIN_ID,
	StrID_Description,				"Clone layers triggered by keyframes, Made by BadGun.\n\nOpen source at https://github.com/MixBadGun/Keyframe-Trigger",
	StrID_Gain_Param_Name,			"Controller",
	StrID_Count_Param_Name,			"Count",
	StrID_Max_Count_Param_Name,		"Max Count On Screen",
	StrID_Start_Time_Param_Name,	"Start Time",
	StrID_Playrate_Param_Name,		"Play Rate",
	StrID_Is_Control_Param_Name,	"Controller Affects Offset",
	StrID_Is_Frozen_Name,			"Freeze State After Generation",
	StrID_Anchor_Param_Name,		"Anchor Point",
	StrID_Scale_Size_Name,			"Scale Size",
	StrID_Is_Flip_Param_Name,		"Flip Horizontal",
	StrID_Switch_Param_Name,		"Offset Mode",
	StrID_Switch_Popup_Choices,		"Position|"
									"Rotation",
	StrID_Return_Group_Name,		"Sequence Properties",
	StrID_Return_Param_Name,		"Ping Pong",
	StrID_Return2_Param_Name,		"(Ping Pong) No Repeat at Ends",
	StrID_Offset_Group_Name,		"Position Properties",
	StrID_Offset_Param_Name,		"Position Offset",
	StrID_Offset_Count_Param_Name,	"Sequence Count",
	StrID_Rotate_Group_Name,		"Rotation Properties",
	StrID_Rotate_Param_Name,		"Rotation Angle",
	StrID_Rotate_Scale_Param_Name,	"Rotation Scale",
	StrID_Single_Scale_Group_Name,	"Cumulative Scale Properties",
	StrID_Single_Scale_Param_Name,	"Cumulative Scale",
	StrID_Max_Dur_Name,				"Max Duration (seconds)",
	StrID_Xfer_Mode_Name,			"Blend Mode",
	StrID_Xfer_Mode_Choices,		"Foreground Over|"
									"Background Over|"
									"(-|"
									"Dissolve|"
									"Add|"
									"Multiply|"
									"Screen|"
									"Overlay|"
									"Soft Light|"
									"Hard Light|"
									"Darken|"
									"Lighten|"
									"Difference|"
									"Hue|"
									"Saturation|"
									"Color|"
									"Luminosity|"
									"Alpha Add|"
									"Exclusion|"
									"Subtract|"
									"Divide",
	StrID_Second_Layer_Name,		"Second Layer",
	StrID_Random_Name,				"Dummy Slider for Refresh Rendering",
};


// 한국어 ko_KR
TableString		ko_strs[StrID_NUMTYPES] = {
	StrID_NONE,						"",
	StrID_Name,						PLUGIN_ID,
	StrID_Description,				"키프레임으로 트리거하여 레이어를 복제하는 효과입니다. Made by BadGun.\n\n오픈 소스 프로젝트: https://github.com/MixBadGun/Keyframe-Trigger",
	StrID_Gain_Param_Name,			"컨트롤러",
	StrID_Count_Param_Name,			"개수",
	StrID_Max_Count_Param_Name,		"화면 내 최대 개수",
	StrID_Start_Time_Param_Name,	"시작 시간",
	StrID_Playrate_Param_Name,		"재생 속도",
	StrID_Is_Control_Param_Name,	"컨트롤러가 오프셋에 영향",
	StrID_Is_Frozen_Name,			"생성 후 상태 고정",
	StrID_Anchor_Param_Name,		"기준점",
	StrID_Scale_Size_Name,			"크기 조절",
	StrID_Is_Flip_Param_Name,		"가로 뒤집기",
	StrID_Switch_Param_Name,		"오프셋 모드",
	StrID_Switch_Popup_Choices,		"위치|"
									"회전",
	StrID_Return_Group_Name,		"시퀀스 속성",
	StrID_Return_Param_Name,		"왕복 재생",
	StrID_Return2_Param_Name,		"(왕복 재생) 양 끝 프레임 반복 안 함",
	StrID_Offset_Group_Name,		"위치 속성",
	StrID_Offset_Param_Name,		"위치 오프셋",
	StrID_Offset_Count_Param_Name,	"시퀀스 개수",
	StrID_Rotate_Group_Name,		"회전 속성",
	StrID_Rotate_Param_Name,		"회전 각도",
	StrID_Rotate_Scale_Param_Name,	"회전 배율",
	StrID_Single_Scale_Group_Name,	"누적 배율 속성",
	StrID_Single_Scale_Param_Name,	"누적 배율",
	StrID_Max_Dur_Name,				"최대 지속 시간 (초)",
	StrID_Xfer_Mode_Name,			"혼합 모드",
	StrID_Xfer_Mode_Choices,		"전경 위에|"
									"배경 위에|"
									"(-|"
									"디졸브|"
									"더하기|"
									"곱하기|"
									"스크린|"
									"오버레이|"
									"소프트 라이트|"
									"하드 라이트|"
									"어둡게|"
									"밝게|"
									"차이|"
									"색조|"
									"채도|"
									"색상|"
									"광도|"
									"알파 추가|"
									"제외|"
									"빼기|"
									"나누기",
	StrID_Second_Layer_Name,		"두 번째 레이어",
	StrID_Random_Name,				"렌더링 새로 고침용 더미 슬라이더",
};

// 日本語 ja_JP
TableString		ja_strs[StrID_NUMTYPES] = {
	StrID_NONE,						"",
	StrID_Name,						PLUGIN_ID,
	StrID_Description,				"キーフレームをトリガーにレイヤーを複製するエフェクトです。Made by BadGun.\n\nオープンソースプロジェクト: https://github.com/MixBadGun/Keyframe-Trigger",
	StrID_Gain_Param_Name,			"コントローラー",
	StrID_Count_Param_Name,			"数",
	StrID_Max_Count_Param_Name,		"同時表示の最大数",
	StrID_Start_Time_Param_Name,	"開始時間",
	StrID_Playrate_Param_Name,		"再生速度",
	StrID_Is_Control_Param_Name,	"コントローラーでオフセットを制御",
	StrID_Is_Frozen_Name,			"生成後に状態を固定",
	StrID_Anchor_Param_Name,		"アンカーポイント",
	StrID_Scale_Size_Name,			"スケール",
	StrID_Is_Flip_Param_Name,		"水平方向に反転",
	StrID_Switch_Param_Name,		"オフセットモード",
	StrID_Switch_Popup_Choices,		"位置|"
									"回転",
	StrID_Return_Group_Name,		"シーケンス設定",
	StrID_Return_Param_Name,		"ピンポン再生",
	StrID_Return2_Param_Name,		"(ピンポン再生) 両端のフレームを重複しない",
	StrID_Offset_Group_Name,		"位置設定",
	StrID_Offset_Param_Name,		"位置オフセット",
	StrID_Offset_Count_Param_Name,	"シーケンス数",
	StrID_Rotate_Group_Name,		"回転設定",
	StrID_Rotate_Param_Name,		"回転角度",
	StrID_Rotate_Scale_Param_Name,	"回転スケール",
	StrID_Single_Scale_Group_Name,	"累積スケール設定",
	StrID_Single_Scale_Param_Name,	"累積スケール",
	StrID_Max_Dur_Name,				"最大継続時間 (秒)",
	StrID_Xfer_Mode_Name,			"描画モード",
	StrID_Xfer_Mode_Choices,		"前面オーバー|"
									"背面オーバー|"
									"(-|"
									"ディゾルブ|"
									"加算|"
									"乗算|"
									"スクリーン|"
									"オーバーレイ|"
									"ソフトライト|"
									"ハードライト|"
									"比較（暗）|"
									"比較（明）|"
									"差|"
									"色相|"
									"彩度|"
									"カラー|"
									"輝度|"
									"アルファ追加|"
									"除外|"
									"減算|"
									"除算",
	StrID_Second_Layer_Name,		"2番目のレイヤー",
	StrID_Random_Name,				"レンダリング更新用ダミースライダー",
};


// 使用 hash map 提高语言查找效率
static const std::unordered_map<std::string, TableString*> langMap = {
    {"zh_CN", zh_strs},
    {"en_US", en_strs},
    {"ko_KR", ko_strs},
    {"ja_JP", ja_strs}
};

static void ConvertTableToAppEncoding(TableString* table)
{
	for (int i = 0; i < StrID_NUMTYPES; ++i) {
		char converted[sizeof(table[i].str)] = {};
		KT_AppString(table[i].str, converted, sizeof(converted));
		std::memcpy(table[i].str, converted, sizeof(table[i].str));
	}
}

static void EnsureAppEncoding()
{
	static std::once_flag converted;
	std::call_once(converted, [] {
		ConvertTableToAppEncoding(zh_strs);
		ConvertTableToAppEncoding(en_strs);
		ConvertTableToAppEncoding(ko_strs);
		ConvertTableToAppEncoding(ja_strs);
	});
}

char	*GetStringPtr(int strNum, A_char* lang_tagZ = nullptr)
{
	EnsureAppEncoding();
#if defined(KTRIGGER_TRACE_LOG) && !defined(_WIN32)
	if (KTAsciiMode()) return en_strs[strNum].str;
#endif
	if (lang_tagZ) {
		auto it = langMap.find(lang_tagZ);
		if (it != langMap.end()) {
			return it->second[strNum].str;
		}
	}
	return en_strs[strNum].str;
}
